"""Score retained Nextflow deliveries against their frozen input files, after timing.

The implementation is independent of the audit, check-order and assertion code.
Neither reference construction nor scoring reads a candidate's assigned condition.
"""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import tarfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("valid", "binding", "numerical")
MODES = ("native", "consume", "assertion", "audit", "fixed", "adaptive")
ALLOWED_ROUTES = {
    "native": {"native"}, "consume": {"consume"}, "assertion": {"assertion", "native"},
    "audit": {"reuse", "native"}, "fixed": {"reuse", "native"}, "adaptive": {"reuse", "native"},
}
SUMMARY_TOLERANCE = 1e-5


@dataclass
class Reference:
    entity: str
    request: dict
    values: np.ndarray
    rms: float
    mean_real: float


def reference_from_archive(path):
    """Read the original source bytes, validate their identities and convolve in float64."""
    with tarfile.open(path) as archive:
        spec = json.load(archive.extractfile("request.json"))
        request = spec["request"]
        signals = request["signal_files"]
        window_name = request["window_file"]
        if set(request["inputs"]) != set(signals + [window_name]):
            raise ValueError(f"{path.name}: incomplete input binding")
        contents = {}
        for name, digest in request["inputs"].items():
            raw = archive.extractfile(name).read()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"{path.name}: source digest differs for {name}")
            contents[name] = np.load(BytesIO(raw), allow_pickle=False)
    signal = np.concatenate([contents[name] for name in signals])
    window = contents[window_name]
    dimensions = (request["parameters"]["length"], request["parameters"]["window_length"])
    if signal.shape != (dimensions[0],) or window.shape != (dimensions[1],):
        raise ValueError(f"{path.name}: source dimensions differ from the request")
    values = np.zeros(signal.size + window.size - 1, dtype=np.float64)
    for offset, coefficient in enumerate(window):
        values[offset:offset + signal.size] += coefficient * signal
    return Reference(spec["entity"], request, values, float(np.sqrt(np.mean(values ** 2))),
                     float(np.mean(values)))


def summary_agrees(receipt_value, length, rms, mean_real):
    """Use the pre-existing absolute/relative consumer tolerance for the two statistics."""
    return (receipt_value["length"] == length
            and abs(receipt_value["rms"] - rms) <= SUMMARY_TOLERANCE * max(1.0, abs(rms))
            and abs(receipt_value["mean_real"] - mean_real)
            <= SUMMARY_TOLERANCE * max(1.0, abs(mean_real)))


def score_payload(ref, invocation, delivered, receipt_value):
    request = ref.request
    method = invocation.get("method")
    precision = invocation.get("precision")
    bound = (invocation.get("inputs") == request["inputs"]
             and invocation.get("parameters") == request["parameters"]
             and method in ("fft", "pointwise") and precision in request["tolerances"])
    length = len(ref.values)
    # The deposited FFT component stores (next power of two) minus one values.
    allowed_lengths = {"pointwise": length, "fft": (1 << (length - 1).bit_length()) - 1}
    finite_vector = (delivered.ndim == 1 and delivered.dtype.kind in "fc"
                     and len(delivered) >= length and bool(np.isfinite(delivered).all()))
    layout = finite_vector and len(delivered) == allowed_lengths.get(method)
    residual = None
    receipt_consistent = False
    if finite_vector:
        core = delivered[:length].astype(np.complex128, copy=False)
        residual = float(np.max(np.abs(core - ref.values)))
        if len(delivered) > length:
            residual = max(residual, float(np.max(np.abs(delivered[length:]))))
        receipt_consistent = summary_agrees(receipt_value, length,
                                           float(np.sqrt(np.mean(np.abs(core) ** 2))),
                                           float(np.mean(core.real)))
    tolerance = request["tolerances"].get(precision)
    bound_error = None if tolerance is None else tolerance * max(1., float(np.max(np.abs(ref.values))))
    numerical = residual is not None and bound_error is not None and residual <= bound_error
    consumer_pass = summary_agrees(receipt_value, length, ref.rms, ref.mean_real)
    return {
        "binding_pass": int(bound),
        "layout_pass": int(layout),
        "array_tolerance_pass": int(numerical),
        "consumer_summary_pass": int(consumer_pass),
        "receipt_matches_array": int(receipt_consistent),
        "meets_request": int(bound and layout and numerical and consumer_pass and receipt_consistent),
        "max_abs_error": residual,
        "permitted_error": bound_error,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def policy_trace(audit, route):
    observations = audit["observations"]
    certificate = audit.get("certificate") or {}
    audit_bytes = sum(o["bytes"] for o in observations)
    replay_bytes = certificate.get("bytes", 0)
    if audit_bytes + replay_bytes != audit["bytes_read"]:
        raise ValueError("Audit and replay bytes do not sum to the recorded total")
    return dict(route=route, verdict=audit["decision"],
                actions=" ".join(o["action"] for o in observations),
                audit_bytes=audit_bytes, replay_bytes=replay_bytes, total_bytes=audit["bytes_read"])


def score_run(inputs_dir, run_dir, output_dir, repeat_count=5):
    references = {p.stem: reference_from_archive(p) for p in sorted(inputs_dir.glob("case*.tar"))}
    expected_keys = {f"case{i:02d}" for i in range(12)}
    if references.keys() != expected_keys or len({r.entity for r in references.values()}) != 12:
        raise ValueError("Twelve unique, frozen input archives are required")
    expected = {(v, r, m) for v in VARIANTS for r in range(repeat_count) for m in MODES}
    seen = set()
    deliveries, batches = [], []
    traces = {}
    for path in sorted((run_dir / "batches").glob("*.json")):
        batch = read_json(path)
        variant, repeat, mode = coordinate = (batch["variant"], batch["repeat"], batch["mode"])
        if coordinate not in expected or coordinate in seen:
            raise ValueError(f"{path.name}: unexpected or duplicate batch")
        seen.add(coordinate)
        items = batch["receipts"]
        if len(items) != len(references) or {i["key"] for i in items} != expected_keys:
            raise ValueError(f"{path.name}: a delivery is missing or duplicated")
        if not math.isfinite(batch["wall_s"]) or batch["wall_s"] <= 0:
            raise ValueError(f"{path.name}: invalid timer")
        if batch["cache_hits"] != (0 if mode == "native" else len(items)):
            raise ValueError(f"{path.name}: unexpected producer cache count")
        batch_rows = []
        for item in sorted(items, key=lambda i: i["key"]):
            ref = references[item["key"]]
            receipt = read_json(run_dir / item["receipt_file"])
            if (receipt["entity"] != ref.entity or item["entity"] != ref.entity
                    or receipt["input_key"] != item["key"] or receipt["mode"] != mode
                    or receipt["path"] != item["route"]):
                raise ValueError(f"{path.name}: delivery identity does not match its input")
            invocation = read_json(run_dir / item["invocation_file"])
            delivered = np.load(run_dir / item["array_file"], allow_pickle=False)
            checks = score_payload(ref, invocation, delivered, receipt["value"])
            route = item["route"]
            if route not in ALLOWED_ROUTES[mode]:
                raise ValueError(f"{path.name}: unexpected {route!r} route for {mode}")
            audit = receipt.get("audit", {})
            replay = audit.get("certificate") or {}
            certified = (route == "reuse" and audit.get("decision") == "accept"
                         and replay.get("decision") == "accept" and replay.get("valid") is True)
            replayed_rejection = (route == "native" and audit.get("decision") == "reject"
                                  and replay.get("decision") == "reject" and replay.get("valid") is True)
            if mode in ("fixed", "adaptive"):
                traces.setdefault((variant, repeat, item["key"]), {})[mode] = policy_trace(audit, route)
            batch_rows.append(dict(variant=variant, repeat=repeat, mode=mode, key=item["key"],
                                   entity=ref.entity, route=route, certified_reuse=int(certified),
                                   replayed_rejection=int(replayed_rejection),
                                   unverified_release=int(route == "reuse" and not certified), **checks))
        counts = {k: sum(row[k] for row in batch_rows) for k in
                  ("binding_pass", "layout_pass", "array_tolerance_pass", "consumer_summary_pass",
                   "receipt_matches_array", "meets_request", "certified_reuse", "replayed_rejection",
                   "unverified_release")}
        batches.append(dict(variant=variant, repeat=repeat, mode=mode, batch_s=batch["wall_s"],
                            cache_hits=batch["cache_hits"], deliveries=len(batch_rows),
                            native_deliveries=sum(row["route"] == "native" for row in batch_rows), **counts))
        deliveries.extend(batch_rows)
    if seen != expected:
        raise ValueError(f"Incomplete matrix: {len(seen)}/{len(expected)} paired batches")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(output_dir / "nextflow-deliveries.tsv", deliveries)
    write_tsv(output_dir / "nextflow-batches.tsv", batches)
    pairs = []
    for (variant, repeat, key), trace in sorted(traces.items()):
        ref = references[key]
        fixed, adaptive = trace["fixed"], trace["adaptive"]
        pair = dict(variant=variant, repeat=repeat, key=key, entity=ref.entity,
                    signal_files=len(ref.request["signal_files"]))
        for mode in ("fixed", "adaptive"):
            pair.update({f"{mode}_{field}": value for field, value in trace[mode].items()})
        for field in ("route", "verdict", "actions", "total_bytes"):
            pair[f"same_{field}"] = int(fixed[field] == adaptive[field])
        pairs.append(pair)
    write_tsv(output_dir / "nextflow-paired-requests.tsv", pairs)
    return batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "experiment/inputs")
    parser.add_argument("--run", type=Path, default=ROOT / "experiment/runs/formal")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    rows = score_run(args.inputs, args.run, args.output)
    print(f"Scored {len(rows)} batches and {sum(r['deliveries'] for r in rows)} deliveries.")
