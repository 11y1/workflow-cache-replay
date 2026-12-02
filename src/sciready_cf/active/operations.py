"""Complete-job reuse/rerun experiments for FD001 RUL and retrospective AT load.

No private targets or intervention names enter the policy. Array scans, model
training and certificate replay are charged once per complete result package.
"""
from copy import deepcopy
import hashlib
from itertools import product
import io
import json
from pathlib import Path
import random
import statistics
import time
import uuid
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .io import contained, read, write
from .model import Action, Model
from .planner import Planner, greedy

ROLES = ("metadata", "source", "bundle", "lineage", "features", "prediction")
CALIBRATION_SCHEMA = "active-job-calibration-v5"
DEFAULT_BOUNDS = (1420070400, 1514764800, 1546300800, 1577836800)


def npz_write(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream: np.savez(stream, **arrays)


def load_npz(path):
    with np.load(path, allow_pickle=False) as arrays: return {k: arrays[k] for k in arrays.files}


def raw_job(root, source):
    if source == "H03":
        train = np.loadtxt(root / "data/raw/H03/FD001/train_FD001.txt")
        test = np.loadtxt(root / "data/raw/H03/FD001/test_FD001.txt")
        target = np.loadtxt(root / "data/raw/H03/FD001/RUL_FD001.txt")
        return {"train": train, "test": test}, target
    column = "AT_load_actual_entsoe_transparency"
    path = root / "data/raw/H04/time_series_60min_singleindex.csv"
    table = pd.read_csv(path, usecols=["utc_timestamp", column])
    table["utc_timestamp"] = pd.to_datetime(table["utc_timestamp"], utc=True)
    table = table.set_index("utc_timestamp").sort_index()
    table = table.reindex(pd.date_range("2015-01-01", "2019-12-31T23:00", freq="h", tz="UTC"))
    raw = {"time": table.index.as_unit("s").astype("int64").to_numpy(), "value": table[column].to_numpy(float)}
    _, test_index = load_indices(raw)
    return raw, raw["value"][test_index + 1]


def load_indices(raw):
    value, epoch = raw["value"], raw["time"]
    valid = np.isfinite(np.lib.stride_tricks.sliding_window_view(value, 25)).all(axis=1)
    origin = np.arange(23, len(value) - 1)[valid]
    train_start, train_end, test_start, test_end = raw.get("partition_bounds", DEFAULT_BOUNDS)
    train = origin[(epoch[origin] >= train_start + 25 * 3600) & (epoch[origin + 1] < train_end)]
    test = origin[(epoch[origin] >= test_start + 25 * 3600) & (epoch[origin + 1] < test_end)]
    if not len(train) or not len(test): raise ValueError("empty_load_job_partition")
    return train, test


def lineage(raw, source, window):
    if source == "H03":
        train = raw["train"]
        terminal = {e: train[train[:, 0] == e, 1].max() for e in np.unique(train[:, 0])}
        y = np.asarray([min(80, terminal[e] - c) for e, c in train[:, :2]])
        return y, np.arange(len(train)), np.maximum(1, train[:, 1] - window + 1), train[:, 1]
    index, _ = load_indices(raw)
    return raw["value"][index + 1], index, raw["time"][index] - (window - 1) * 3600, raw["time"][index]


def reference_lineage(raw, source, window):
    if source == "H03":
        frame = pd.DataFrame(raw["train"])
        endpoints = frame.groupby(0)[1].transform("max")
        return ((endpoints - frame[1]).clip(upper=80).to_numpy(), frame.index.to_numpy(),
                (frame[1] - window + 1).clip(lower=1).to_numpy(), frame[1].to_numpy())
    values = pd.Series(raw["value"])
    support = pd.concat([values.shift(i) for i in range(24)] + [values.shift(-1)], axis=1)
    times = pd.to_datetime(raw["time"], unit="s", utc=True)
    valid = support.notna().all(axis=1).to_numpy()
    train_start, train_end, _, _ = raw.get("partition_bounds", DEFAULT_BOUNDS)
    valid = valid & (times >= pd.Timestamp(int(train_start), unit="s", tz="UTC") + pd.Timedelta(hours=25))
    valid = valid & (times + pd.Timedelta(hours=1) < pd.Timestamp(int(train_end), unit="s", tz="UTC"))
    index = np.flatnonzero(valid)
    return values.shift(-1).to_numpy()[index], index, raw["time"][index] - (window - 1) * 3600, raw["time"][index]


def features(raw, source, window, *, test=False, independent=False):
    if source == "H03":
        matrix = raw["test" if test else "train"]
        blocks, last = [], []
        offset = 0
        for entity in np.unique(matrix[:, 0]):
            values = matrix[matrix[:, 0] == entity, 2:]
            if independent:
                means = np.asarray([values[max(0, i-window+1):i+1].mean(axis=0) for i in range(len(values))])
                scales = np.asarray([values[max(0, i-window+1):i+1].std(axis=0) for i in range(len(values))])
            else:
                # Translation before rolling variance avoids cancellation for
                # sensor levels around 2,400 with fluctuations around 0.001.
                anchor = values[0]
                rolling = pd.DataFrame(values - anchor).rolling(window, min_periods=1)
                means = rolling.mean().to_numpy() + anchor
                scales = rolling.std(ddof=0).fillna(0).to_numpy()
            blocks.append(np.column_stack((values, means, scales)))
            offset += len(values); last.append(offset - 1)
        result = np.concatenate(blocks)
        return result[last] if test else result
    train_index, test_index = load_indices(raw)
    index = test_index if test else train_index
    values = raw["value"]
    if independent:
        lag = np.column_stack([pd.Series(values).shift(i).to_numpy()[index] for i in range(window)])
    else:
        lag = np.lib.stride_tricks.sliding_window_view(values, window)[index-window+1, ::-1]
    dates = pd.to_datetime(raw["time"][index], unit="s", utc=True)
    return np.column_stack((lag, dates.hour, dates.dayofweek))


def fit_predict(x, y, test):
    """Fixed ridge recipe, O(nd^2+d^3) time and O(nd+d^2) memory."""
    with threadpool_limits(limits=1):
        center, deviation, offset = x.mean(axis=0), x.std(axis=0), float(y.mean())
        active = deviation > 1e-6  # fixed variance threshold 1e-12, before fitting
        scale = np.where(active, deviation, 1.0)
        z = (x - center) / scale
        z[:, ~active] = 0.0
        gram = z.T @ z
        gram.flat[::len(gram)+1] += 10.0
        coefficient = np.linalg.solve(gram, z.T @ (y - offset))
        pred = (test - center) / scale @ coefficient + offset
    model = {"center": center.tolist(), "scale": scale.tolist(), "coefficient": coefficient.tolist(), "offset": offset, "alpha": 10.0, "variance_threshold": 1e-12}
    return model, pred


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def ridge_consistent(bundle, model, *, independent=False):
    """Check the fixed ridge optimum, without retraining or trusting a receipt.

    The independent path forms the normal equations; the ordinary path computes
    the gradient from row residuals. A positive ridge penalty makes the optimum
    unique. The scaled residual tolerance is fixed before formal evaluation.
    """
    try:
        if model["alpha"] != 10.0 or model["variance_threshold"] != 1e-12: return False
        order = np.argsort(bundle["row_index"])
        x, y = np.asarray(bundle["X"])[order], np.asarray(bundle["y"])[order]
        coefficient = np.asarray(model["coefficient"], dtype=float)
        if x.ndim != 2 or y.shape != (len(x),) or coefficient.shape != (x.shape[1],): return False
        center = np.asarray(model["center"], dtype=float)
        scale = np.asarray(model["scale"], dtype=float)
        offset = float(model["offset"])
        if center.shape != coefficient.shape or scale.shape != coefficient.shape: return False
        if not all(np.isfinite(v).all() for v in (x, y, coefficient, center, scale)) or not np.isfinite(offset): return False
        if independent:
            expected_center = np.sum(x, axis=0) / len(x)
            centered = x - expected_center
            deviation = np.sqrt(np.einsum("ij,ij->j", centered, centered) / len(x))
            expected_offset = float(np.sum(y) / len(y))
        else:
            expected_center, deviation, expected_offset = x.mean(axis=0), x.std(axis=0), float(y.mean())
        active = deviation > 1e-6
        expected_scale = np.where(active, deviation, 1.0)
        # fit_predict explicitly zeros inactive design columns, so their ridge
        # coefficients are structurally zero. A global residual tolerance can
        # otherwise hide a nonzero inactive coefficient when active targets are
        # large; the unmasked prediction matrix would make that coefficient act.
        if np.any(coefficient[~active] != 0.0): return False
        if not (np.allclose(center, expected_center, atol=1e-10, rtol=1e-12)
                and np.allclose(scale, expected_scale, atol=1e-10, rtol=1e-12)
                and np.isclose(offset, expected_offset, atol=1e-10, rtol=1e-12)): return False
        with threadpool_limits(limits=1), np.errstate(over="ignore", invalid="ignore"):
            z = (x - expected_center) / expected_scale
            z[:, ~active] = 0.0
            target = y - expected_offset
            rhs = z.T @ target
            if independent:
                gram = z.T @ z
                gram.flat[::len(gram)+1] += 10.0
                residual = gram @ coefficient - rhs
                bound = np.linalg.norm(gram, ord=np.inf) * np.linalg.norm(coefficient, ord=np.inf)
            else:
                residual = z.T @ (z @ coefficient - target) + 10.0 * coefficient
                # Upper bound for ||Z'Z + alpha I||_inf, without a second Gram.
                bound = (np.linalg.norm(z, ord=1) * np.linalg.norm(z, ord=np.inf) + 10.0) * np.linalg.norm(coefficient, ord=np.inf)
            tolerance = 1e-8 + 1e-10 * (bound + np.linalg.norm(rhs, ord=np.inf))
            return bool(np.isfinite(residual).all() and np.isfinite(tolerance)
                        and np.linalg.norm(residual, ord=np.inf) <= tolerance)
    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError):
        return False


def prepare_calibration(root):
    """Materialize independent, predeclared fit-only timing jobs; no test labels."""
    base = root / "data/active/jobs"
    exposure = read(root / "configs/source-exposure.json")["prior_entity_partition"]
    jobs = []
    for source in ("H03", "H04"):
        folder = "calibration-fit-v5/" + source
        if source == "H03":
            entities = sorted(int(k.rsplit("/", 1)[-1]) for k, split in exposure[source].items() if split == "fit")
            if not entities: raise ValueError("no_fit_calibration_entities")
            training = np.loadtxt(root / "data/raw/H03/FD001/train_FD001.txt")
            training = training[np.isin(training[:, 0], entities)]
            # A prediction package over prefixes from the same fit-only source
            # measures the recipe, without opening FD001 evaluation targets.
            prediction_input = np.concatenate([rows[:max(1, len(rows) * 3 // 4)] for e in entities
                                               for rows in [training[training[:, 0] == e]]])
            raw = {"train": training, "test": prediction_input}
            provenance = {"partition": "fit", "entities": [f"FD001/train/{e}" for e in entities],
                          "selection": "all predeclared fit training engines, without size truncation",
                          "source_file": "data/raw/H03/FD001/train_FD001.txt", "evaluation_targets_read": False}
            window = 20
        else:
            if exposure[source].get("BE") != "fit": raise ValueError("BE_not_fit_calibration_entity")
            column = "BE_load_actual_entsoe_transparency"
            pieces = []
            with pd.read_csv(root / "data/raw/H04/time_series_60min_singleindex.csv", usecols=["utc_timestamp", column], chunksize=24*31) as chunks:
                for piece in chunks:
                    piece["utc_timestamp"] = pd.to_datetime(piece["utc_timestamp"], utc=True)
                    pieces.append(piece[piece["utc_timestamp"] < pd.Timestamp("2019-01-01T00:00Z")])
                    if piece["utc_timestamp"].max() >= pd.Timestamp("2019-01-01T00:00Z"): break
            table = pd.concat(pieces, ignore_index=True)
            table = table.set_index("utc_timestamp").sort_index()
            # The fixed BE fit region supplies a full-size training period and
            # prediction year; no AT 2019 evaluation observations are loaded.
            times = pd.date_range("2015-01-01", "2018-12-31T23:00", freq="h", tz="UTC")
            table = table.reindex(times)
            bounds = np.asarray([pd.Timestamp(t, tz="UTC").timestamp() for t in
                                 ("2015-01-01", "2018-01-01", "2018-01-01", "2019-01-01")], dtype=np.int64)
            raw = {"time": times.as_unit("s").astype("int64").to_numpy(), "value": table[column].to_numpy(float),
                   "partition_bounds": bounds}
            provenance = {"partition": "fit", "entities": ["BE"], "source_column": column,
                          "selection": "fixed BE fit region; full training period and one pre-2019 prediction year",
                          "training_period": ["2015-01-01", "2018-01-01"],
                          "prediction_period": ["2018-01-01", "2019-01-01"], "evaluation_targets_read": False}
            window = 24
        x, test = features(raw, source, window), features(raw, source, window, test=True)
        y, index, start, end = lineage(raw, source, window)
        model, prediction = fit_predict(x, y, test)
        jid = uuid.uuid5(uuid.NAMESPACE_URL, "active-fit-calibration-v5:" + source).hex
        files = {"source": folder + "/source.npz", "bundle": folder + "/training.npz", "model": folder + "/model.json",
                 "prediction": folder + "/prediction.npz", "metadata": folder + "/run.json"}
        npz_write(base / files["source"], **raw)
        npz_write(base / files["bundle"], X=x, y=y, row_index=index, dependency_start=start, dependency_end=end)
        write(base / files["model"], model)
        npz_write(base / files["prediction"], prediction=prediction)
        write(base / files["metadata"], {"run": jid, "window": window, "predictor": "ridge-alpha10", "source": source,
                                      "files": {k: v for k, v in files.items() if k != "metadata"},
                                      "model_sha256": digest(base / files["model"]), "prediction_sha256": digest(base / files["prediction"])})
        jobs.append({"id": jid, "source": source, "window": window, "files": files, "provenance": provenance,
                     "dimensions": {"training_rows": len(y), "features": x.shape[1], "prediction_rows": len(prediction)}})
    write(base / "calibration-fit-v5/jobs.json", jobs)
    return jobs


def prepare(root):
    base = root / "data/active/jobs"
    jobs, private = [], []
    for source in ("H03", "H04"):
        raw, targets = raw_job(root, source)
        source_path = f"sources/{source}.npz"
        npz_write(base / source_path, **raw)
        window = 20 if source == "H03" else 24
        x, test = features(raw, source, window), features(raw, source, window, test=True)
        y, index, start, end = lineage(raw, source, window)
        for variant in ("default_valid", "alternative_valid", "numeric_violation", "identity_violation"):
            jid = uuid.uuid5(uuid.NAMESPACE_URL, "active-job-v1:" + source + variant).hex
            folder = f"packages/{jid}"
            candidate = {"X": x.copy(), "y": y.copy(), "row_index": index.copy(), "dependency_start": start.copy(), "dependency_end": end.copy()}
            if variant == "alternative_valid":
                order = np.random.default_rng(101).permutation(len(y))
                candidate = {k: v[order] for k, v in candidate.items()}
            elif variant == "numeric_violation": candidate["X"][0, 0] += max(1.0, abs(candidate["X"][0, 0]) * .1)
            elif variant == "identity_violation": candidate["y"][0] += 10
            # Restore row keys before fitting: legal storage permutations are exact.
            order = np.argsort(candidate["row_index"])
            model, prediction = fit_predict(candidate["X"][order], candidate["y"][order], test)
            files = {"source": source_path, "bundle": folder + "/training.npz", "model": folder + "/model.json", "prediction": folder + "/prediction.npz", "metadata": folder + "/run.json"}
            npz_write(base / files["bundle"], **candidate)
            write(base / files["model"], model)
            npz_write(base / files["prediction"], prediction=prediction)
            write(base / files["metadata"], {"run": jid, "window": window, "predictor": "ridge-alpha10", "source": source,
                                          "files": {k: v for k, v in files.items() if k != "metadata"},
                                          "model_sha256": digest(base / files["model"]), "prediction_sha256": digest(base / files["prediction"])})
            jobs.append({"id": jid, "source": source, "window": window, "files": files,
                         "recipe": "FD001 capped RUL ridge" if source == "H03" else "AT retrospective next-hour load ridge",
                         "unit": "whole_training_model_prediction_package", "variance_threshold": 1e-12})
            private.append({"job_id": jid, "variant": variant, "truth": variant.endswith("valid"), "targets": targets.tolist()})
        print({"prepared_job_source": source, "training_rows": len(y), "prediction_rows": len(targets)}, flush=True)
    write(base / "public/jobs.json", jobs)
    write(base / "private/labels.json", private)
    return {"jobs": len(jobs), "sources": 2, "variants_per_source": 4,
            "private_evaluation_targets_used_by_policy": False,
            "fallback_fit_scope": {"H03": "official FD001 training trajectories", "H04": "AT observations in 2015-2017"},
            "raw_target_visibility": {"H03": "evaluation RUL targets private", "H04": "hourly observations also present in public raw series"}}


class JobExecutor:
    def __init__(self, base, job, *, independent=False, shared=None):
        self.base, self.job, self.independent = base, job, independent
        self.cache = {} if shared is None else shared
        self.derived = {}
        self.bytes_read = 0
        self.done = set()
        self.observations = []

    def load(self, role):
        path = contained(self.base, self.job["files"][role])
        key = str(path)
        if key not in self.cache:
            raw = path.read_bytes()
            if path.suffix == ".npz":
                with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
                    self.cache[key] = {k: arrays[k] for k in arrays.files}
            else: self.cache[key] = json.loads(raw)
            self.cache[key + ":sha256"] = hashlib.sha256(raw).hexdigest()
            self.bytes_read += len(raw)
        return self.cache[key]

    def expected(self, *, test=False):
        key = "test" if test else "train"
        if key not in self.derived:
            self.derived[key] = features(self.load("source"), self.job["source"], self.job["window"], test=test, independent=self.independent)
        return self.derived[key]

    def perform(self, role):
        if role not in ROLES: raise ValueError("unknown_job_action")
        if role in self.done: raise ValueError("duplicate_job_action")
        needed = {"source", "bundle"} if role in ("lineage", "features", "prediction") else set()
        if role == "prediction": needed.add("metadata")
        if not needed <= self.done: raise ValueError("job_prerequisites")
        t, before = time.perf_counter(), self.bytes_read
        if role == "metadata":
            meta = self.load(role)
            outcome = all((meta["run"] == self.job["id"], meta["window"] == self.job["window"], meta["predictor"] == "ridge-alpha10",
                           meta["source"] == self.job["source"], meta["files"] == {k: v for k, v in self.job["files"].items() if k != "metadata"}))
        elif role in ("source", "bundle"):
            self.load(role); outcome = "loaded"
        elif role == "lineage":
            b = self.load("bundle")
            checker = reference_lineage if self.independent else lineage
            y, index, start, end = checker(self.load("source"), self.job["source"], self.job["window"])
            order = np.argsort(b["row_index"])
            outcome = (np.array_equal(b["row_index"][order], index) and np.array_equal(b["dependency_start"][order], start)
                       and np.array_equal(b["dependency_end"][order], end) and np.allclose(b["y"][order], y, atol=1e-8, rtol=1e-12))
        elif role == "features":
            b = self.load("bundle"); order = np.argsort(b["row_index"])
            expected = self.expected()
            outcome = b["X"].shape == expected.shape and np.allclose(b["X"][order], expected, atol=1e-5, rtol=1e-8)
        else:
            model, prediction, meta = self.load("model"), self.load("prediction")["prediction"], self.load("metadata")
            fitted = ridge_consistent(self.load("bundle"), model, independent=self.independent)
            # A self-consistent receipt alone cannot certify the fitted model.
            bound = True
            for name in ("model", "prediction"):
                path = contained(self.base, self.job["files"][name])
                bound &= self.cache[str(path) + ":sha256"] == meta[name + "_sha256"]
            outcome = False
            if fitted and bound:
                matrix = self.expected(test=True)
                with threadpool_limits(limits=1):
                    if self.independent:
                        expected = np.sum(((matrix - np.asarray(model["center"])) / np.asarray(model["scale"])) * np.asarray(model["coefficient"]), axis=1) + model["offset"]
                    else: expected = (matrix - model["center"]) / model["scale"] @ np.asarray(model["coefficient"]) + model["offset"]
                outcome = (prediction.shape == expected.shape and np.isfinite(prediction).all() and np.isfinite(expected).all()
                           and np.allclose(prediction, expected, atol=1e-7, rtol=1e-10))
        if outcome != "loaded": outcome = bool(outcome)
        self.done.add(role)
        self.observations.append({"action": role, "outcome": outcome, "wall_s": time.perf_counter() - t, "bytes_read": self.bytes_read - before})
        return outcome


def job_model(costs=None):
    costs = costs or {}
    worlds = tuple(product((False, True), repeat=4))
    actions = tuple(Action(role, role, "read" if i < 3 else "check",
                           ("metadata", "source", "bundle") if role == "prediction" else ("source", "bundle") if i >= 3 else (),
                           cost=costs.get(role, 1.0)) for i, role in enumerate(ROLES))
    responses = {"metadata": tuple(w[0] for w in worlds), "source": ("loaded",)*16, "bundle": ("loaded",)*16,
                 "lineage": tuple(w[1] for w in worlds), "features": tuple(w[2] for w in worlds), "prediction": tuple(w[3] for w in worlds)}
    return Model(worlds, tuple(all(w) for w in worlds), actions, responses)


def rerun(base, job, *, executor=None):
    # Only the public target recipe and original source enter the rerun.
    executor = executor if executor is not None else JobExecutor(base, job)
    before = executor.bytes_read
    raw = executor.load("source")
    x = executor.expected()
    test = executor.expected(test=True)
    y, _, _, _ = lineage(raw, job["source"], job["window"])
    model, pred = fit_predict(x, y, test)
    output = io.BytesIO(); np.savez(output, prediction=pred, coefficient=np.asarray(model["coefficient"]))
    return pred, executor.bytes_read - before


def verify_job(base, job, observations, decision):
    t = time.perf_counter()
    verifier = JobExecutor(base, job, independent=True)
    values = []
    try:
        for obs in observations:
            value = verifier.perform(obs["action"])
            if value != obs["outcome"]: return {"valid": False, "wall_s": time.perf_counter() - t, "bytes_read": verifier.bytes_read}
            if type(value) is bool: values.append(value)
        valid = (decision == "accept" and len(values) == 4 and all(values)) or (decision == "reject" and False in values)
    except (KeyError, TypeError, ValueError, IndexError, OSError, ArithmeticError):
        valid = False
    return {"valid": valid, "wall_s": time.perf_counter() - t, "bytes_read": verifier.bytes_read}


def calibrate(base, job, repetitions=3, cache_mode="cold"):
    costs = {role: [] for role in ROLES}
    reruns, certificates, reuse, planning = [], [], [], []
    for _ in range(repetitions):
        shared = {}
        if cache_mode == "warm":
            warm = JobExecutor(base, job, shared=shared)
            for role in ("source", "bundle", "metadata", "model", "prediction"): warm.load(role)
        executor = JobExecutor(base, job, shared=shared)
        for role in ROLES: executor.perform(role)
        for obs in executor.observations: costs[obs["action"]].append(obs["wall_s"])
        # Calibrate a root rerun under the same declared application-cache mode,
        # without using any expected features computed during this audit.
        rerun_executor = JobExecutor(base, job, shared=shared if cache_mode == "warm" else None)
        t = time.perf_counter(); rerun(base, job, executor=rerun_executor); reruns.append(time.perf_counter() - t)
        verification = verify_job(base, job, executor.observations, "accept")
        if not verification["valid"]: raise ValueError("calibration_job_not_valid")
        certificates.append(verification["wall_s"])
        t = time.perf_counter(); executor.load("prediction"); reuse.append(time.perf_counter() - t)
        m = job_model({role: statistics.median(v) for role, v in costs.items()})
        planner = Planner(m)
        planner.choose(m.initial, (), mode="economic", rerun=reruns[-1], reuse=reuse[-1], certificate=certificates[-1])
        planning.append(planner.seconds)
        planner.close()
    return {"costs": {r: statistics.median(v) for r, v in costs.items()}, "rerun": statistics.median(reruns),
            "reuse": statistics.median(reuse), "certificate": statistics.median(certificates), "future_plan": statistics.median(planning),
            "calibration_job": job["id"], "repetitions": repetitions}


def operate(base, job, method, calibration, *, shared=None, order=ROLES):
    t, cpu = time.perf_counter(), time.process_time()
    model = job_model(calibration["costs"])
    planner, state = Planner(model), model.initial
    executor = JobExecutor(base, job, shared=shared)
    reason, reused, verified = "always_rerun", False, None
    if method != "always_rerun":
        while model.verdict(state) == "defer":
            if method == "full_audit":
                plan_start = time.perf_counter()
                action = greedy(model, state, executor.done, method, order=order)
                planner.seconds += time.perf_counter() - plan_start
            else:
                action = planner.choose(state, executor.done, mode="economic", method=method, order=order,
                                        rerun=calibration["rerun"], reuse=calibration["reuse"],
                                        certificate=calibration["certificate"], future_plan=calibration["future_plan"])
            if action in (None, "rerun"): reason = "economic_rerun"; break
            outcome = executor.perform(action)
            state = model.observe(state, action, outcome)
        decision = model.verdict(state)
        terminal_rerun = (decision == "accept" and method != "full_audit"
                          and calibration["certificate"] + calibration["reuse"] >= calibration["rerun"])
        if terminal_rerun:
            reason = "economic_rerun_after_determination"
        elif decision in ("accept", "reject"):
            verified = verify_job(base, job, executor.observations, decision)
            if verified["valid"] and decision == "accept":
                prediction = executor.load("prediction")["prediction"]
                reused, reason = True, "certified_reuse"
            else: reason = "certified_reject" if verified["valid"] else "certificate_failure"
    if not reused: prediction, _ = rerun(base, job, executor=executor)
    planner.close()
    return {"job_id": job["id"], "method": method, "reused": reused, "reason": reason, "prediction": prediction,
            "wall_s": time.perf_counter() - t, "cpu_s": time.process_time() - cpu,
            "bytes_read": executor.bytes_read + (verified["bytes_read"] if verified else 0),
            "certificate": verified, "observations": executor.observations, "planning_s": planner.seconds,
            "fallback": planner.fallback}


def run(root, *, repeats=5, methods=("always_rerun", "full_audit", "static", "EC2", "CAV-Plan"), output=None):
    if repeats < 1: raise ValueError("positive_timing_repeats_required")
    if not methods or any(m not in ("always_rerun", "full_audit", "static", "EC2", "CAV-Plan") for m in methods):
        raise ValueError("unknown_operation_method")
    output = Path(output) if output is not None else root / "runs/active/operations.json"
    if output.exists(): raise FileExistsError(f"operation_report_already_exists:{output}")
    base = root / "data/active/jobs"
    jobs = read(base / "public/jobs.json")
    calibration_path = root / "runs/active/job-calibration.json"
    saved = read(calibration_path) if calibration_path.exists() else {}
    if saved.get("schema") == CALIBRATION_SCHEMA: calibration = saved["sources"]
    else:
        fit_jobs = prepare_calibration(root)
        calibration = {source: {cache: calibrate(base, next(j for j in fit_jobs if j["source"] == source), cache_mode=cache)
                                for cache in ("cold", "warm")} for source in ("H03", "H04")}
        saved = {"schema": CALIBRATION_SCHEMA, "sources": calibration, "fixtures": fit_jobs,
                 "rerun_estimator": "fit-only complete-job root cost by application-cache mode; unscaled and frozen; actual reruns reuse already scanned source/features",
                 "size_transfer_limitation": "fixture and evaluation package sizes differ; report observed estimator error descriptively without retuning on evaluation"}
        write(calibration_path, saved)
    # Private targets are opened only after fit-only costs have been frozen.
    labels = {r["job_id"]: r for r in read(base / "private/labels.json")}
    schedule = [(j, method, cache, repeat) for j in jobs for method in methods for cache in ("cold", "warm") for repeat in range(repeats)]
    random.Random(101).shuffle(schedule)
    results = []
    for job, method, cache, repeat in schedule:
        shared = {}
        if cache == "warm":
            warm = JobExecutor(base, job, shared=shared)
            for role in ("source", "bundle", "metadata", "model", "prediction"): warm.load(role)
        result = operate(base, job, method, calibration[job["source"]][cache], shared=shared)
        prediction = result.pop("prediction")
        truth = labels[job["id"]]
        result.update(cache=cache, repeat=repeat, source=job["source"], truth=truth["truth"],
                      unsafe_reuse=result["reused"] and not truth["truth"],
                      mae=float(np.mean(np.abs(prediction - np.asarray(truth["targets"])))),
                      os_page_cache="not_cleared; cold/warm refers to application parsed-file cache")
        results.append(result)
        if len(results) % 10 == 0: print({"job_timings": len(results), "total": len(schedule)}, flush=True)
    mixtures = []
    for source in ("H03", "H04"):
        for method in methods:
            for cache in ("cold", "warm"):
                valid = [r["wall_s"] for r in results if r["source"] == source and r["method"] == method and r["cache"] == cache and r["truth"]]
                invalid = [r["wall_s"] for r in results if r["source"] == source and r["method"] == method and r["cache"] == cache and not r["truth"]]
                for p in (0, .25, .5, .75, 1):
                    mixtures.append({"source": source, "method": method, "cache": cache, "valid_fraction": p,
                                     "expected_wall_s": p * statistics.mean(valid) + (1-p) * statistics.mean(invalid)})
    crossovers = []
    if "always_rerun" in methods:
        for source in ("H03", "H04"):
            for method in methods:
                if method == "always_rerun": continue
                for cache in ("cold", "warm"):
                    def mean_cost(m, truth):
                        return statistics.mean(r["wall_s"] for r in results if r["source"] == source and r["method"] == m and r["cache"] == cache and r["truth"] == truth)
                    d0 = mean_cost(method, False) - mean_cost("always_rerun", False)
                    d1 = mean_cost(method, True) - mean_cost("always_rerun", True)
                    p = -d0 / (d1 - d0) if abs(d1 - d0) > 1e-15 else None
                    crossovers.append({"source": source, "method": method, "cache": cache, "delta_cost_at_valid_0": d0,
                                       "delta_cost_at_valid_1": d1, "crossover_valid_fraction": p if p is not None and 0 <= p <= 1 else None})
    estimator_diagnostics = []
    for source in ("H03", "H04"):
        fixture = next(j for j in saved["fixtures"] if j["source"] == source)
        example = next(j for j in jobs if j["source"] == source)
        bundle = load_npz(contained(base, example["files"]["bundle"]))
        prediction = load_npz(contained(base, example["files"]["prediction"]))["prediction"]
        for cache in ("cold", "warm"):
            measured = [r["wall_s"] for r in results if r["source"] == source and r["cache"] == cache and r["method"] == "always_rerun"]
            estimate = calibration[source][cache]["rerun"]
            actual = statistics.mean(measured) if measured else None
            estimator_diagnostics.append({"source": source, "cache": cache, "fit_dimensions": fixture["dimensions"],
                                          "evaluation_dimensions": {"training_rows": len(bundle["y"]), "features": bundle["X"].shape[1], "prediction_rows": len(prediction)},
                                          "frozen_root_rerun_estimate_s": estimate, "measured_always_rerun_mean_s": actual,
                                          "estimate_minus_measured_s": estimate - actual if actual is not None else None,
                                          "retuned_on_evaluation": False})
    report = {"unit": "whole_job", "repeats": repeats, "results": results, "mixtures": mixtures, "crossovers": crossovers,
              "unsafe_reuses": sum(r["unsafe_reuse"] for r in results), "timing_repeats_are_not_independent_entities": True,
              "calibration": saved, "estimator_diagnostics": estimator_diagnostics,
              "cost_model_approximation": "The fit root-rerun cost is a frozen scalar at every planning state. Actual reruns share source and feature caches already acquired by that state. This is a cost-model approximation, not a claim of optimality for measured state-dependent runtime.",
              "certificate_scope": "metadata binding, raw-source training lineage/features, fixed ridge approximate optimum under declared numerical tolerances, and bound model prediction consistency",
              "model_fit_verification": {
                  "ridge_alpha": 10.0, "variance_threshold": 1e-12,
                  "inactive_coefficients": "exactly zero",
                  "center_scale_offset": {"atol": 1e-10, "rtol": 1e-12},
                  "normal_residual_rule": "infinity_norm(residual) <= 1e-8 + 1e-10 * (bound + infinity_norm(rhs))",
                  "independent_bound": "infinity_norm(Z.T @ Z + 10 I) * infinity_norm(coefficient)",
                  "public_bound": "(one_norm(Z) * infinity_norm(Z) + 10) * infinity_norm(coefficient)",
                  "interpretation": "scaled normal-equation backward-error check, not exact equality of active coefficients"}}
    write(output, report)
    return {"measurements": len(results), "unsafe_reuses": report["unsafe_reuses"]}
