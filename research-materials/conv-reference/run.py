"""Cost, correctness and full service time for two lowpass replay implementations."""
import argparse
from collections import defaultdict
import gzip
import io
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import subprocess
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from reference_builder import encoded, implementation, locations, sha

HERE = Path(__file__).resolve().parent
SEED = 20261126
CONTEXTS = ("cold", "warm_inputs")
ARMS = ("force_direct", "force_file", "plan_direct", "plan_file", "native")
ORDER = ("metadata", "configuration", "sources", "inputs", "outputs", "shape", "numeric")
THREAD_ENV = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    stream.flush()


def configure(package):
    global original, lowpass, trusted
    sys.path.insert(0, str(package / "convolution"))
    import targeted_controls as original
    from sciready_cf.active import lowpass
    import trusted_replay as trusted
    return original


def prepare(record, index, work, registry, builds):
    folder = work / "inputs" / f"{index:02}"
    request = record["request"]
    original.materialize_inputs(folder, request, archived_inputs=True)
    req_path = folder / "request.json"
    req_path.write_bytes(encoded(request))
    command = [sys.executable, "-B", str(HERE / "reference_builder.py"),
               "--request", str(req_path), "--sources", str(folder), "--registry", str(registry)]
    env = dict(os.environ, **{key: "1" for key in THREAD_ENV})
    started_epoch = time.time()
    started = time.perf_counter()
    result = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
    full_s = time.perf_counter() - started
    append(builds, dict(case_id=record["id"], partition=record["partition"], profile=record["profile"],
                        started_epoch=started_epoch, finished_epoch=time.time(),
                        process_wall_s=full_s, **json.loads(result.stdout)))
    result = {k: record[k] for k in ("id", "profile", "partition", "family", "entity", "variant", "request")}
    result.update(sources=str(folder), bundle=str(folder / "candidate"))
    case = original.case_of(result)
    lowpass.rerun(case, case.bundle, method="fft", precision="single")
    assertions = original.independent.inspect(result)
    if assertions["decision"] != "accept":
        raise ValueError(f"FFT candidate failed independent clauses: {assertions}")
    return result


def new_context(case, cache, *, track_reads=False):
    if track_reads:
        class PhysicalContext(lowpass.LowpassContext):
            def get(self, name, *, source=False):
                before = self.metrics["read_s"]
                raw = super().get(name, source=source)
                self.file_times[("source:" if source else "bundle:") + name] += self.metrics["read_s"] - before
                return raw
        context = PhysicalContext(case)
        context.file_times = defaultdict(float)
    else:
        context = lowpass.LowpassContext(case)
    if cache == "warm_inputs":
        for name in case.request["inputs"]:
            context.get(name, source=True)
        context.bytes_read = 0
        context.accesses.clear()
        context.metrics = {k: 0 for k in context.metrics}
        if track_reads:
            context.file_times.clear()
    return context


def native(record, output, cache, context):
    if cache == "cold":
        # Exact packaged producer/reopen/consume path for fresh or path-opening control.
        return original.native(record, output)
    # Same direct double kernel, output NPY, invocation and consumer as the original
    # producer. The preloaded comparator can exploit the identical resident bytes.
    case = original.case_of(record)
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    recipe_start = time.perf_counter()
    def source(name):
        return np.load(io.BytesIO(context.cache["source:" + name]), allow_pickle=False)
    signal = np.concatenate([source(name) for name in case.request["signal_files"]])
    window = source(case.request["window_file"])
    array = lowpass.native_filter(signal, window, "pointwise", "double")
    np.save(output / case.request["output"], array, allow_pickle=False)
    manifest = dict(method="pointwise", precision="double", parameters=case.request["parameters"],
                    inputs=case.request["inputs"], component="dlg_lowpass_components-v0.2-cpu-adaptation")
    (output / "invocation.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    recipe_s = time.perf_counter() - recipe_start
    consumed = lowpass.consume(original.case_of(record, output))
    return dict(wall_s=time.perf_counter() - started, recipe={"wall_s": recipe_s},
                materialized=consumed, output=output.relative_to(output.parent.parent).as_posix())


def file_verifier(registry, identity):
    def verifier(case, evidence, decision, **kwargs):
        return trusted.verify(case, evidence, decision, registry, identity, **kwargs)
    return verifier


def job(record, cache, arm, costs, registry, identity, output):
    case = original.case_of(record)
    context = new_context(case, cache)
    started_epoch = time.time()
    started = time.perf_counter()
    audit = None
    reused = False
    reference_error = None
    if arm not in ("native", "native_disk"):
        plan, deployment = arm.split("_")
        verifier = lowpass.verify if deployment == "direct" else file_verifier(registry, identity)
        if plan == "plan":
            calibration = costs[record["profile"] + "/" + cache][deployment]
            model = original.public_model(record, calibration)
            economic = original.economics(calibration)
            policy = "CAV-Plan"
        else:
            model = lowpass.make_model(case.request)
            economic, policy = None, "static"
        try:
            audit, context = original.ext.audit(
                case, policy, budget=8, order=ORDER, economic=economic, prepared_context=context,
                return_context=True, warm=cache == "warm_inputs", context_type=lowpass.LowpassContext,
                model_factory=lambda *args, **kw: model, certificate_verifier=verifier)
            reused = audit["decision"] == "accept" and audit["terminal"] != "rerun"
            if any(o["action"] == "inputs" and not o["outcome"] for o in audit["observations"]):
                raise ValueError("source identity failed; restore the requested inputs before recomputation")
        except trusted.ReferenceUnavailable as exc:
            reference_error = str(exc)
            if reference_error == "live_source_mismatch":
                raise ValueError("source identity failed before reference comparison") from exc
    executed = None
    if reused:
        consumed = lowpass.consume(case, context)
    else:
        executed = native(record, output, "cold" if arm == "native_disk" else cache, context)
        consumed = executed["materialized"]
    elapsed = time.perf_counter() - started
    return dict(case_id=record["id"], profile=record["profile"], context=cache, method=arm,
                wall_s=elapsed, started_epoch=started_epoch, finished_epoch=time.time(), reused=reused,
                audit=audit, native=executed, consume=consumed, reference_error=reference_error)


def fit_probe(record, cache, repeat, work, registry, identity, number):
    case = original.case_of(record)
    context = new_context(case, cache, track_reads=True)
    pending = dict(lowpass.SCHEMA)
    rng = random.Random(f"{SEED}/{repeat}/calibration-order")
    evidence = []
    while pending:
        action = rng.choice(sorted(a for a, pre in pending.items() if set(pre) <= context.done))
        evidence.append(context.perform(action))
        del pending[action]
    costs = {}
    kinds = ["direct", "file"]
    random.Random(f"{SEED}/{record['id']}/{cache}/{repeat}/verifiers").shuffle(kinds)
    for kind in kinds:
        checker = lowpass.verify if kind == "direct" else file_verifier(registry, identity)
        costs[kind] = checker(case, evidence, "accept")
        if not costs[kind]["valid"]:
            raise ValueError("fit certificate failed")
    consumption = lowpass.consume(case, context)
    run = native(record, work / "fit-native" / str(number), cache, context)
    return dict(case_id=record["id"], profile=record["profile"], context=cache, repeat=repeat,
                observations=evidence, certificates=costs, verifier_order=kinds,
                consume=consumption, native=run, file_read_s=dict(context.file_times))


def group_costs(rows, kind):
    actions, resources, physical, replay = (defaultdict(list) for _ in range(4))
    base = []
    for row in rows:
        for action in row["observations"]:
            name = action["action"]
            actions[name].append(max(0., action["wall_s"] - action["timings"]["read_s"]))
            resources[name].extend(action["files"])
        for name, seconds in row["file_read_s"].items():
            physical[name].append(seconds)
        cert = row["certificates"][kind]
        for action, seconds in cert["action_costs"].items():
            replay[action].append(seconds)
        base.append(max(0., cert["wall_s"] - sum(cert["action_costs"].values())))
    return dict(costs={k: max(1e-9, median(v)) for k, v in actions.items()},
                resources={k: sorted(set(v)) for k, v in resources.items()},
                resource_costs={k: median(v) for k, v in physical.items()},
                certificate_cost=dict(base=median(base), actions={k: median(v) for k, v in replay.items()}),
                rerun_s=median(row["native"]["wall_s"] for row in rows),
                reuse_s=median(row["consume"]["wall_s"] for row in rows))


def measure_fit(records, reps, work, registry, identity, evidence_dir):
    groups = defaultdict(list)
    blocks = [(r, c, rep) for r in records for c in CONTEXTS for rep in range(reps)]
    random.Random(f"{SEED}/fit").shuffle(blocks)
    started = time.perf_counter()
    with gzip.open(evidence_dir / "fit.jsonl.gz", "xt", encoding="utf-8") as stream:
        for i, (record, cache, repeat) in enumerate(blocks):
            row = fit_probe(record, cache, repeat, work, registry, identity, i)
            groups[record["profile"] + "/" + cache].append(row)
            append(stream, row)
    costs = {g: {k: group_costs(rows, k) for k in ("direct", "file")} for g, rows in groups.items()}
    write(evidence_dir / "cost-freeze.json", dict(seed=SEED, prior_valid=.5, fit_ids=[r["id"] for r in records],
          fit_blocks=len(blocks), default_future_plan_s=0., policies=costs,
          fit_elapsed_s=time.perf_counter()-started, frozen_epoch=time.time()))
    return costs


def measure_eval(records, reps, work, registry, identity, costs, evidence_dir):
    blocks = [(r, c, rep) for r in records for c in CONTEXTS for rep in range(reps)]
    random.Random(f"{SEED}/evaluation").shuffle(blocks)
    receipts = []
    number = 0
    with gzip.open(evidence_dir / "jobs.jsonl.gz", "xt", encoding="utf-8") as stream:
        for i, (record, cache, repeat) in enumerate(blocks):
            arms = list(ARMS)
            if cache == "warm_inputs":
                arms.append("native_disk")
            random.Random(f"{SEED}/{record['id']}/{cache}/{repeat}/arms").shuffle(arms)
            for position, arm in enumerate(arms):
                row = job(record, cache, arm, costs, registry, identity, work / "native" / str(number))
                row.update(block=i, repeat=repeat, position=position)
                if not row["reused"] and arm.startswith("force"):
                    raise ValueError("forced replay did not certify an independently admitted clean candidate")
                if row["reference_error"]:
                    raise ValueError("reference failed during evaluation")
                append(stream, row)
                receipts.append((record, row["native"], row["consume"]))
                number += 1
            if (i + 1) % 24 == 0:
                print(f"evaluation {i + 1}/{len(blocks)} blocks, {number} jobs", flush=True)
    # End-to-end independent checks are outside all online timers.
    arrays = {r["id"]: np.load(locations(registry, r["request"])[1] / "reference.npy", allow_pickle=False)
              for r in records}
    native_checked = 0
    for record, executed, consumed in receipts:
        values = arrays[record["id"]]
        expected = dict(length=len(values), rms=float(np.sqrt(np.mean(np.abs(values)**2))),
                        mean_real=float(np.mean(values.real)))
        observed = consumed["value"]
        if (observed["length"] != expected["length"] or
                any(abs(observed[k] - expected[k]) > 1e-5 * max(1., abs(expected[k])) for k in ("rms","mean_real"))):
            raise ValueError("consumer differs from independent direct reference")
        if executed:
            actual = np.load(work / executed["output"] / record["request"]["output"], allow_pickle=False)
            if not np.array_equal(actual, values):
                raise ValueError("native full array differs from independent reference")
            native_checked += 1
    return dict(jobs=number, checked_consumers=len(receipts), native_arrays_equal=native_checked,
                certified_reuses=number-native_checked, evaluation_inputs=len(records))


def run(package, out, smoke):
    configure(package)
    records = read(package / "convolution/mechanism-cases.json")["cases"]
    fit = [r for r in records if r["partition"] == "fit"]
    evaluate = [r for r in records if r["partition"] == "evaluate"]
    if len(fit) != 12 or len(evaluate) != 24:
        raise ValueError("unexpected frozen partitions")
    if smoke:
        # Two small development seeds exercise the whole driver without using evaluation timings.
        fit, evaluate = fit[:1], fit[1:2]
    reps = 1 if smoke else 3
    out.mkdir(parents=True, exist_ok=False)
    work, registry, evidence_dir = out / "work", out / "work/registry", out / "records"
    evidence_dir.mkdir()
    identity = implementation()
    with threadpool_limits(limits=1):
        write(evidence_dir / "environment.json", dict(seed=SEED, smoke=smoke, system=platform.platform(),
              processor=platform.processor(), python=sys.version, implementation=identity,
              scipy=__import__("scipy").__version__, threadpoolctl=__import__("threadpoolctl").__version__,
              numpy_threadpools=[{k:v for k,v in p.items() if k!="filepath"} for p in threadpool_info()],
              cases_sha256=sha((package / "convolution/mechanism-cases.json").read_bytes())))
        with gzip.open(evidence_dir / "builds.jsonl.gz", "xt", encoding="utf-8") as builds:
            fitted = [prepare(r, i, work, registry, builds) for i, r in enumerate(fit)]
            print("development references and candidates prepared", flush=True)
            costs = measure_fit(fitted, reps, work, registry, identity, evidence_dir)
            print("fit-only policy costs frozen", flush=True)
            evaluated = [prepare(r, i+len(fit), work, registry, builds) for i, r in enumerate(evaluate)]
            print("evaluation references and candidates prepared", flush=True)
        result = measure_eval(evaluated, reps, work, registry, identity, costs, evidence_dir)
        from controls import controls
        controls(evaluated, fitted, work, registry, identity, evidence_dir, job)
        write(evidence_dir / "validation.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--smoke", action="store_true", help="use only two small development seeds")
    args = parser.parse_args()
    run(args.package_root.resolve(), args.out.resolve(), args.smoke)
