"""Time matched economic orders on archived convolution inputs and a pinned direct reference."""
import argparse
import gzip
import importlib.util
import json
import os
from pathlib import Path
import platform
import random
import shutil
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
ARMS = ("fixed", "adaptive", "native", "reference_delivery")
SEED = 882741


def load_adapters(package, reference):
    sys.path.insert(0, str(reference))
    spec = importlib.util.spec_from_file_location("reference_study", reference / "run.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.configure(package)
    return base


def freeze(base, package, reference, records, out):
    from economic_order import select_economic_order
    path = reference / "records/cost-freeze.json"
    archived = base.read(path)
    fit = [r for r in records if r["partition"] == "fit"]
    if {r["id"] for r in fit} != set(archived["fit_ids"]) or len(fit) != 12:
        raise ValueError("unexpected development split")
    if archived["prior_valid"] != .5 or archived["default_future_plan_s"] != 0:
        raise ValueError("archived policy objective changed")
    selected = {}
    for key, prices in archived["policies"].items():
        profile, _ = key.rsplit("/", 1)
        example = next(r for r in fit if r["profile"] == profile)
        model = base.original.public_model(example, prices["file"])
        selected[key] = select_economic_order(model, **base.original.economics(prices["file"]))
        if selected[key]["orders_examined"] != 5040 or selected[key]["evaluation_outcomes_used"]:
            raise ValueError("incomplete selection")
    if len(selected) != 12:
        raise ValueError("missing calibration")
    base.write(out / "order-freeze.json", dict(costs_sha256=base.sha(path.read_bytes()),
               manifest_sha256=base.sha((package/"convolution/mechanism-cases.json").read_bytes()),
               fit_ids=archived["fit_ids"], prior=.5, orders=selected, frozen_epoch=time.time()))
    return archived["policies"], selected


def deliver_reference(base, case, context, registry, identity, output):
    for name, digest in case.request["inputs"].items():
        if base.sha(context.get(name, source=True)) != digest:
            raise ValueError("source identity mismatch")
    loader = base.trusted.FileReplayContext(case, registry, identity)
    values = loader._load_reference()
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / case.request["output"], values.astype(np.complex128), allow_pickle=False)
    # This is a native-format artifact from the reference builder, with its own provenance.
    (output / "delivery.json").write_bytes(base.encoded(dict(
        provider="pinned-direct-reference", request_sha256=base.sha(base.encoded(case.request)),
        implementation=identity, output=case.request["output"], dtype="complex128")))
    consumed = base.lowpass.consume(base.original.ext.Case(case.family, output, case.sources, case.request))
    return consumed, dict(source_bytes=context.bytes_read, **loader.file_metrics)


def job(base, record, cache, arm, prices, orders, registry, identity, output):
    case = base.original.case_of(record)
    context = base.new_context(case, cache)
    key = record["profile"] + "/" + cache
    start_epoch = time.time()
    start = time.perf_counter()
    audit = None
    reference_reads = None
    native = None
    failure = None
    route = "native"
    if arm == "reference_delivery":
        consumed, reference_reads = deliver_reference(base, case, context, registry, identity, output)
        route = arm
    else:
        if arm != "native":
            calibration = prices[key]["file"]
            model = base.original.public_model(record, calibration)
            try:
                audit, context = base.original.ext.audit(
                    case, "static" if arm == "fixed" else "CAV-Plan",
                    order=orders[key]["order"] if arm == "fixed" else (),
                    economic=base.original.economics(calibration), prepared_context=context,
                    return_context=True, warm=cache == "warm_inputs", context_type=base.lowpass.LowpassContext,
                    model_factory=lambda *args, **kwargs: model,
                    certificate_verifier=base.file_verifier(registry, identity))
                if any(o["action"] == "inputs" and not o["outcome"] for o in audit["observations"]):
                    raise ValueError("source identity mismatch")
                if audit["decision"] == "accept" and audit["terminal"] != "rerun":
                    route = "certified_fft"
            except base.trusted.ReferenceUnavailable as exc:
                if str(exc) == "live_source_mismatch":
                    raise
                failure = str(exc)
        if route == "certified_fft":
            consumed = base.lowpass.consume(case, context)
        else:
            native = base.native(record, output, cache, context)
            consumed = native["materialized"]
    wall = time.perf_counter() - start
    return dict(case_id=record["id"], profile=record["profile"], context=cache, method=arm,
                route=route, wall_s=wall, started_epoch=start_epoch, finished_epoch=time.time(),
                output=None if route == "certified_fft" else output.relative_to(output.parent.parent).as_posix(),
                audit=audit, native=native, consume=consumed, reference_reads=reference_reads,
                reference_error=failure)


def check(base, row, record, registry, work):
    req = record["request"]
    _, folder = base.locations(registry, req)
    ref = np.load(folder / "reference.npy", allow_pickle=False)
    certified = row["route"] == "certified_fft"
    path = Path(record["bundle"]) if certified else work / row["output"]
    raw = (path / req["output"]).read_bytes()
    import io
    values = np.load(io.BytesIO(raw), allow_pickle=False)
    full = len(ref)
    if certified:
        certificate = row["audit"]["certificate"]
        if not (certificate["valid"] and certificate["decision"] == "accept"):
            raise ValueError("uncertified candidate")
        full_expected, padded = base.lowpass.output_lengths(req)
        if full_expected != full or len(values) != padded or values.dtype != np.complex64:
            raise ValueError("FFT representation mismatch")
    elif len(values) != full or values.dtype != np.complex128 or not np.array_equal(values, ref):
        raise ValueError("materialized array differs from direct output")
    if not np.isfinite(values).all():
        raise ValueError("nonfinite delivery")
    resid = float(np.max(np.abs(values[:full] - ref)))
    tail = float(np.max(np.abs(values[full:]))) if len(values) > full else 0.
    scale = max(1., float(np.max(np.abs(ref))))
    if max(resid, tail) > req["tolerances"]["single"] * scale:
        raise ValueError("FFT tolerance exceeded")
    value = row["consume"]["value"]
    consumed_values = values[:full]
    expected = dict(length=full, rms=float(np.sqrt(np.mean(np.abs(consumed_values)**2))),
                    mean_real=float(np.mean(consumed_values.real)))
    if value != expected:
        raise ValueError("wrong consumption")
    if row["route"] == "reference_delivery":
        receipt = base.read(path / "delivery.json")
        if receipt["request_sha256"] != base.sha(base.encoded(req)) or receipt["provider"] != "pinned-direct-reference":
            raise ValueError("wrong delivery receipt")
    else:
        invocation = base.read(path / "invocation.json")
        expected_method = ("fft","single") if certified else ("pointwise","double")
        if ((invocation["method"], invocation["precision"]) != expected_method or
                invocation["inputs"] != req["inputs"] or invocation["parameters"] != req["parameters"]):
            raise ValueError("wrong invocation")
    return dict(job=row["id"], route=row["route"], array_sha256=base.sha(raw), length=len(values),
                max_residual=resid, max_padding=tail, reference_scale=scale, consumer_verified=True)


def controls(base, record, prices, orders, registry, identity, work, evidence):
    root = work / "controls"
    # Isolate both failures from the evaluation registry and candidate files.
    bundle = root / "bad-candidate"
    shutil.copytree(record["bundle"], bundle)
    file = bundle / record["request"]["output"]
    array = np.load(file, allow_pickle=False)
    array[len(array)//8] += 1000
    np.save(file, array, allow_pickle=False)
    altered = dict(record, bundle=str(bundle))
    if base.original.independent.inspect(altered)["decision"] != "reject":
        raise ValueError("alteration is not a real violation")
    pin, folder = base.locations(registry, record["request"])
    bad = root / "invalid-reference"
    badpin, old = base.locations(bad, record["request"])
    shutil.copytree(folder, old)
    badpin.parent.mkdir(parents=True)
    badpin.write_text("0"*64+"\n", encoding="ascii")
    rows = []
    for name, candidate, reg in (("altered_value",altered,registry), ("invalid_pin",record,bad)):
        for arm in ("fixed", "adaptive"):
            row = job(base, candidate, "cold", arm, prices, orders, reg, identity, work/"controls-out"/(name+arm))
            row["id"] = name + "/" + arm
            if row["route"] != "native":
                raise ValueError("control released wrong output")
            if name == "invalid_pin" and row["reference_error"] != "untrusted_manifest":
                raise ValueError("reference control did not exercise the verifier")
            if name == "altered_value" and row["audit"]["decision"] != "reject":
                raise ValueError("altered candidate control did not exercise rejection")
            rows.append(dict(control=name, job=row, scoring=check(base,row,candidate,registry,work)))
    base.write(evidence / "controls.json", rows)


def run(package, reference, out, pilot):
    base = load_adapters(package, reference)
    records = base.read(package/"convolution/mechanism-cases.json")["cases"]
    fit = [r for r in records if r["partition"] == "fit"]
    evaluate = [r for r in records if r["partition"] == "evaluate"]
    if len(evaluate) != 24 or set(r["id"] for r in fit) & set(r["id"] for r in evaluate):
        raise ValueError("evaluation split")
    out.mkdir(parents=True, exist_ok=False)
    work, evidence = out / "work", out / "records"
    registry = work / "registry"
    evidence.mkdir()
    identity = base.implementation()
    with threadpool_limits(limits=1):
        base.write(evidence / "environment.json",dict(seed=SEED, pilot=pilot, python=sys.version,
                   numpy=np.__version__, scipy=__import__("scipy").__version__, os=platform.platform(),
                   processor=platform.processor(), implementation=identity,
                   pools=[{k:v for k,v in p.items() if k!="filepath"} for p in threadpool_info()]))
        prices, orders = freeze(base,package,reference,records,evidence)
        print("Frozen 12 priorities using development costs.", flush=True)
        selected = [fit[0],fit[-1]] if pilot else evaluate
        with gzip.open(evidence/"builds.jsonl.gz","xt",encoding="utf8") as stream:
            cases = [base.prepare(r,i,work,registry,stream) for i,r in enumerate(selected)]
        blocks = [(r,c,rep) for r in cases for c in base.CONTEXTS for rep in range(4)]
        random.Random(SEED).shuffle(blocks)
        ids = {r["id"]:r for r in cases}
        rows = []
        with gzip.open(evidence/"jobs.jsonl.gz","xt",encoding="utf8") as stream:
            for block,(r,c,rep) in enumerate(blocks):
                sequence = list(ARMS)
                rng = random.Random(f"{SEED}/{r['id']}/{c}")
                rng.shuffle(sequence)
                shifts = list(range(4))
                rng.shuffle(shifts)
                offset = shifts[rep]
                for pos,arm in enumerate(sequence[offset:]+sequence[:offset]):
                    idx = len(rows)
                    row = job(base,r,c,arm,prices,orders,registry,identity,work/"delivered"/str(idx))
                    if row["reference_error"] or (row["audit"] and row["audit"]["planner_fallback"]):
                        raise RuntimeError("unexpected reference or search failure in the clean matrix")
                    row.update(id=idx, block=block, repeat=rep, position=pos)
                    base.append(stream,row)
                    rows.append(row)
                if (block+1)%24==0:
                    print(f"{block+1}/{len(blocks)} blocks",flush=True)
        with gzip.open(evidence/"validation.jsonl.gz","xt",encoding="utf8") as stream:
            for row in rows:
                base.append(stream,check(base,row,ids[row["case_id"]],registry,work))
        if pilot:
            controls(base,cases[-1],prices,orders,registry,identity,work,evidence)
        print(f"{len(rows)} timed deliveries and full-array checks complete.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root",type=Path,default=HERE.parent)
    parser.add_argument("--reference",type=Path,default=HERE.parent/"conv-reference")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    run(args.package_root.resolve(),args.reference.resolve(),args.out.resolve(),args.pilot)
