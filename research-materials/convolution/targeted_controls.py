"""Run the six-profile cost-model experiment from the original case and policy freeze."""
import argparse
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CODE = HERE.parent / "experiment/code"
sys.path.insert(0, str(CODE / "src"))
sys.path.insert(0, str(CODE / "paper/scripts"))
import nftest_contract_assertions as independent
from sciready_cf.active import external_workflows as ext, lowpass
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.model import Model

METHODS = ("CAV-Plan", "static", "omit_replay", "unshared_reads", "always_rerun")
CACHES = ("cold", "warm_inputs")


def public_model(record, calibration, method="CAV-Plan", *, prior_valid=.5):
    model = lowpass.make_model(record["request"], costs=calibration["costs"], prior_valid=prior_valid)
    if calibration.get("resource_costs"):
        actions = []
        for action in model.actions:
            names = tuple(calibration["resources"][action.id])
            if method == "unshared_reads":
                extra = sum(calibration["resource_costs"][r] for r in names)
                actions.append(replace(action, cost=action.cost + extra))
            else:
                actions.append(replace(action, resources=names))
        model = Model(model.worlds, model.labels, tuple(actions), model.responses, model.weights,
                      calibration["resource_costs"] if method != "unshared_reads" else {})
    return model


def economics(calibration):
    return dict(rerun=calibration["rerun_s"], reuse=calibration["reuse_s"], future_plan=0.,
                certificate=CertificateCost.from_dict(calibration["certificate_cost"]))


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def case_of(record, bundle=None):
    return ext.Case("lowpass", Path(record["bundle"]) if bundle is None else bundle,
                    Path(record["sources"]), record["request"])


def materialize_inputs(folder, request, archived_inputs):
    if archived_inputs:
        folder.mkdir(parents=True, exist_ok=False)
        with ZipFile(HERE / "frozen-source-arrays.zip") as archive:
            for name, expected in request["inputs"].items():
                data = archive.read(expected + ".npy")
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Archived array digest mismatch: {name}")
                (folder / name).write_bytes(data)
    else:
        generated = lowpass.prepare_sources(folder, request["parameters"], chunks=len(request["signal_files"]))
        if generated != request:
            raise ValueError(f"Regenerated input bytes differ from the freeze in {folder}. "
                             "Use the documented numerical environment to regenerate exact bytes, "
                             "or use --archived-inputs with a fresh --out to run on the original arrays.")


def prepare(out, manifest, archived_inputs=False):
    prepared = []
    for original in manifest["cases"]:
        partition, entity = original["partition"], original["entity"]
        folder = out / "inputs" / partition / entity
        request = original["request"]
        materialize_inputs(folder, request, archived_inputs)
        record = dict(original, sources=str(folder), bundle=str(folder / "fft_single"))
        case = case_of(record)
        lowpass.rerun(case, case.bundle, method="fft", precision="single")
        lowpass.rerun(case, folder / "pointwise_double")
        check = independent.inspect(record)
        if check["decision"] != "accept" or check["clauses"] != original["independent_reference"]["clauses"]:
            raise ValueError(f"Independent candidate verification failed for {entity}: {check}")
        record["independent_reference"] = check
        prepared.append(record)
        print("prepared", record["id"], flush=True)
    write(out / "prepared-cases.json", prepared)
    return prepared


def native(record, output):
    case = case_of(record)
    start = time.perf_counter()
    recipe = lowpass.rerun(case, output)
    materialized = lowpass.consume(case_of(record, output))
    return dict(wall_s=time.perf_counter() - start, recipe=recipe, materialized=materialized,
                output=output.relative_to(output.parent.parent).as_posix())


def mechanism_job(record, cache, method, policy, output):
    case = case_of(record)
    context = lowpass.LowpassContext(case)
    if cache == "warm_inputs":
        for name in record["request"]["inputs"]:
            context.get(name, source=True)
        context.bytes_read = 0
        context.accesses.clear()
        context.metrics = {k: 0 for k in context.metrics}
    audit = None
    reused = False
    epoch, started = time.time(), time.perf_counter()
    if method != "always_rerun":
        model = public_model(record, policy["calibration"], method)
        econ = economics(policy["calibration"])
        if method == "omit_replay":
            econ["certificate"] = 0.
        audit, context = ext.audit(case, "static" if method == "static" else "CAV-Plan",
            budget=8, order=policy["static"]["order"], economic=econ, prepared_context=context,
            return_context=True, warm=cache == "warm_inputs", context_type=lowpass.LowpassContext,
            model_factory=lambda *a, **kw: model, certificate_verifier=lowpass.verify)
        reused = audit["decision"] == "accept" and audit["terminal"] != "rerun"
    executed = None if reused else native(record, output)
    consumed = lowpass.consume(case, context) if reused else executed["materialized"]
    elapsed = time.perf_counter() - started
    finished = time.time()

    baseline = case_of(record, case.sources / "pointwise_double")
    expected = lowpass.consume(baseline)["value"]
    value = consumed["value"]
    if (value["length"] != expected["length"] or
            any(abs(value[key] - expected[key]) > 1e-5 * max(1., abs(expected[key]))
                for key in ("rms", "mean_real"))):
        raise ValueError("Consumer output differs from direct double precision")
    correctness = {"independent_consumer_reference": True}
    if method == "always_rerun":
        correctness["reference"] = lowpass.reference(case_of(record, output))
        if not correctness["reference"]["valid"]:
            raise ValueError("Native reference failed")
    if reused and not audit["certificate"]["valid"]:
        raise ValueError("Reuse without successful certificate replay")
    return dict(case_id=record["id"], family="lowpass", entity=record["entity"], variant=record["variant"],
                cache=cache, method=method, wall_s=elapsed, started_epoch=epoch, finished_epoch=finished,
                reused=reused, audit=audit, native=executed, consume=consumed, status="completed",
                correctness=correctness, cost_ablation=method)


def evaluate(out, records, freeze):
    selected = [r for r in records if r["partition"] == "evaluate"]
    blocks = [(r, cache, rep) for r in selected for cache in CACHES for rep in range(3)]
    seed = freeze["seed"]
    random.Random(seed).shuffle(blocks)
    raw = out / "mechanism-jobs.jsonl"
    count = 0
    with raw.open("x", encoding="utf-8", newline="\n") as stream:
        for record, cache, rep in blocks:
            order = list(METHODS)
            random.Random(f"{seed}/{record['id']}/{cache}/{rep}").shuffle(order)
            policy = freeze["policies"][record["profile"] + "/" + cache]
            for method in order:
                result = mechanism_job(record, cache, method, policy, out / "native" / str(count))
                key = "|".join((record["id"], cache, str(rep), method))
                result.update(key=key, repeat=rep, profile=record["profile"])
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                stream.flush()
                count += 1
            if count % 60 == 0:
                print(f"{count}/720 jobs", flush=True)
    if count != 720:
        raise ValueError(f"Expected 720 timed jobs, found {count}")
    return raw


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def trace(row):
    audit = row["audit"]
    if audit is None:
        return row["reused"], None
    return (row["reused"], audit["decision"], audit["terminal"],
            [(o["action"], o["outcome"]) for o in audit["observations"]])


def verify_run(out, records, raw, archived_inputs=False):
    historical = HERE.parent / "evidence/replay-price-jobs.jsonl.gz"
    with gzip.open(historical, "rt", encoding="utf-8") as stream:
        reference = [json.loads(line) for line in stream]
    jobs = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    by_case = {r["id"]: r for r in records}
    hashes = {r["id"]: digest(Path(r["sources"]) / "pointwise_double" / r["request"]["output"])
              for r in records}
    if len(jobs) != 720 or len({r["key"] for r in jobs}) != 720 or len(reference) != 720:
        raise ValueError("Incomplete or duplicated job matrix")
    routes = Counter()
    for current, previous in zip(jobs, reference, strict=True):
        if current["key"] != previous["key"] or trace(current) != trace(previous):
            raise ValueError("Changed block order, decision or check sequence: " + current["key"])
        if current["reused"]:
            routes["replayed_reuses"] += 1
        else:
            record = by_case[current["case_id"]]
            if digest(out / current["native"]["output"] / record["request"]["output"]) != hashes[record["id"]]:
                raise ValueError("Native array differed from prepared direct reference: " + current["key"])
            routes["matching_native_arrays"] += 1
    summary = dict(jobs=len(jobs), input_source="archived_arrays" if archived_inputs else "generated",
                   archived_routes_and_check_sequences_matched=len(jobs), **routes)
    with gzip.open(out / "mechanism-jobs.jsonl.gz", "wb") as stream:
        stream.write(raw.read_bytes())
    write(out / "validation.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for inputs, receipts and outputs")
    parser.add_argument("--archived-inputs", action="store_true",
                        help="materialize SHA-256-verified original inputs instead of generating them")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = read(HERE / "mechanism-cases.json")
    freeze = read(HERE / "mechanism-freeze.json")
    if len(manifest["cases"]) != 36 or len(freeze["policies"]) != 12 or freeze["evaluation_outcomes_used"]:
        raise ValueError("Incomplete or unexpected case and cost freeze")
    with threadpool_limits(limits=1):
        prepared = prepare(out, manifest, args.archived_inputs)
        raw = evaluate(out, prepared, freeze)
        verify_run(out, prepared, raw, args.archived_inputs)


if __name__ == "__main__":
    main()
