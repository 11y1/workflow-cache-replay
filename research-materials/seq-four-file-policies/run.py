"""Time economic fixed order and CAV-Plan under one four-file release guarantee."""
import argparse
import gc
import hashlib
import importlib.util
import itertools
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


HERE = Path(__file__).resolve().parent
SEED = 261127
MODES = ("fixed", "adaptive", "native")
CONDITIONS = ("eligible", "omitted")
METHOD = {"fixed": "static", "adaptive": "CAV-Plan"}


def read(path):
    return json.loads(path.read_bytes())


def load_common(root):
    spec = importlib.util.spec_from_file_location("trim_reference", root / "seq-completeness/run.py")
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    return common


def schedule(accessions, pilot):
    rng = random.Random(SEED)
    orders = list(itertools.permutations(MODES))
    base = {}
    for condition in CONDITIONS:
        rng.shuffle(orders)
        for index, accession in enumerate(accessions):
            base[accession, condition] = orders[index]
    result = []
    for repeat in range(1 if pilot else 3):
        blocks = list(base)
        rng.shuffle(blocks)
        for accession, condition in blocks:
            order = base[accession, condition]
            for position, mode in enumerate(order[repeat:] + order[:repeat], 1):
                result.append(dict(accession=accession, condition=condition, repeat=repeat + 1,
                                   position=position, mode=mode))
    return result


def prepare_omission(common, original, changed_dir):
    changed_dir.mkdir()
    req = original.request
    for name in ("invocation.json", *req["qc_reports"], *req["outputs"].values()):
        shutil.copyfile(original.bundle / name, changed_dir / name)
    for role in ("1P", "2P"):
        path = changed_dir / req["outputs"][role]
        raw = path.read_bytes()
        records = raw.rsplit(b"\n", 5)
        common.require(len(records) == 6 and records[-1] == b"" and
                       records[1].startswith(b"@") and records[3].startswith(b"+") and
                       len(records[2]) == len(records[4]), "incomplete final FASTQ record")
        path.write_bytes(records[0] + b"\n")
    return common.ext.Case("sapporo", changed_dir, original.sources, req)


def audit_candidate(common, case, method, policy, store):
    gate = {}

    def verify(candidate, observations, verdict, *, context_options):
        if verdict != "accept":
            return common.ext.verify(candidate, observations, verdict, context_options=context_options)
        by_action = {obs["action"]: obs["files"] for obs in observations}
        acquired = {}
        for role, name in candidate.request["outputs"].items():
            action = "paired" if role.endswith("P") else "orphans"
            acquired[name] = by_action[action]["bundle:" + name]
        gate["acquisition"] = common.completeness_check(candidate.request, acquired, store)
        replay, ctx = common.ext.verify(candidate, observations, verdict, context_options=context_options,
                                        return_context=True)
        reopened = {name: ctx._digest(ctx.get(name)) for name in candidate.request["outputs"].values()}
        gate["replay"] = common.completeness_check(candidate.request, reopened, store)
        common.require(acquired == reopened and
                       gate["acquisition"]["roles_match"] == gate["replay"]["roles_match"] and
                       gate["acquisition"]["request_key"] == gate["replay"]["request_key"],
                       "acquisition and replay disagree")
        return replay

    prices = dict(rerun=policy["rerun_s"], reuse=policy["reuse_s"], future_plan=0.0,
                  certificate=common.CertificateCost.from_dict(policy["certificate_cost"]))
    audit, ctx = common.ext.audit(case, method, costs=policy["costs"], order=policy["order"],
                                  prior_valid=0.5, economic=prices, certificate_verifier=verify,
                                  return_context=True)
    certificate = audit["certificate"]
    release = (audit["decision"] == "accept" and certificate["valid"] and
               gate["acquisition"]["accept"] and gate["replay"]["accept"])
    return audit, ctx, gate, release


def deliver(common, case, mode, policy, store, tools, destination, expected):
    gc.collect()
    audit, ctx, gate, allow = None, None, {}, False
    native_receipt = None
    start = time.perf_counter()
    if mode in METHOD:
        audit, ctx, gate, allow = audit_candidate(common, case, METHOD[mode], policy, store)
    if allow:
        delivered = case
        consumer = common.ext.consume(delivered, ctx)
    else:
        delivered = common.ext.Case("sapporo", destination, case.sources, case.request)
        native_receipt = common.rerun(delivered, destination, tools)
        consumer = common.ext.consume(delivered)
    elapsed = time.perf_counter() - start
    score = common.score(delivered, expected, consumer["value"])
    row = dict(wall_s=elapsed, route="reuse" if allow else "native", consumer=consumer["value"],
               consumer_s=consumer["wall_s"], consumer_extra_bytes=consumer["bytes"], post_timer_score=score)
    if audit is not None:
        cert = audit["certificate"]
        row["audit"] = dict(method=audit["method"], retained_decision=audit["decision"],
                            planner_fallback=audit["planner_fallback"], planning_s=audit["planning_s"],
                            audit_including_replay_s=audit["wall_s"], audit_and_replay_bytes=audit["bytes_read"],
                            observations=[{"action": e["action"], "outcome": e["outcome"],
                                           "files": e["files"]} for e in audit["observations"]],
                            retained_replay_valid=cert["valid"] if cert else None,
                            replay_bytes=cert["bytes"] if cert else 0, gates=gate)
    if native_receipt is not None:
        row["native_steps"] = common.validate_native(native_receipt, case.request)
        row["native_invocation_sha256"] = common.digest_file(destination / "invocation.json")
        row["receipt_write_retries"] = len(native_receipt["write_retry_events"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=HERE.parent)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--tools", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new run directory")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root, inputs, tools, out = (p.resolve() for p in (args.bundle_root, args.inputs, args.tools, args.out))
    common = load_common(root)
    out.mkdir(parents=True, exist_ok=False)
    scratch = out / "generated"
    scratch.mkdir()
    local_temp = scratch / "tmp"
    local_temp.mkdir()
    os.environ.update(TEMP=str(local_temp), TMP=str(local_temp))
    stage = {"stage": "preflight"}
    try:
        modules = common.load_implementation(root)
        distributions = common.check_tools(tools)
        java = subprocess.run(["java", "-version"], capture_output=True, text=True, check=True)
        reference_file = root / "prior-study/sequencing/native-references.json"
        dataset = read(reference_file)
        policy = dataset["cold_policy"]
        fit = read(HERE / "cold-selection.json")
        frozen = fit["fixed_selection"]
        common.require(fit["prior_valid"] == 0.5 and not frozen["evaluation_outcomes_used"] and
                       frozen["orders_examined"] == 5040 and fit["calibration"] == {
                           k: policy[k] for k in ("costs", "rerun_s", "reuse_s", "certificate_cost")} and
                       frozen["order"] == policy["order"], "frozen fixed and adaptive model mismatch")
        store = root / "seq-completeness/results/references"
        accs = ["DRR018436"] if args.pilot else sorted(dataset["evaluation"])
        common.require(args.pilot or len(accs) == 6, "expected six previously studied samples")
        setups = [json.loads(s) for s in (store.parent / "setup.jsonl").read_text(encoding="utf8").splitlines()]
        lookup = {row["accession"]: row for row in setups}
        design = dict(pilot=args.pilot, seed=SEED, start_utc=common.now(), python=sys.version,
                      platform=platform.platform(), processor=platform.processor(), logical_cpus=os.cpu_count(),
                      clock=str(time.get_clock_info("perf_counter")), java=(java.stderr or java.stdout).strip(),
                      accessions=accs, biosamples={a: lookup[a]["biosample"] for a in accs},
                      existing_reference_setup_s={a: lookup[a]["wall_s"] for a in accs},
                      implementation_sha256=modules, tool_files_verified=distributions,
                      native_reference_sha256=common.digest_file(reference_file),
                      reference_driver_sha256=common.digest_file(root / "seq-completeness/run.py"),
                      driver_sha256=common.digest_file(Path(__file__)), schedule=schedule(accs, args.pilot))
        common.dump(out / "design.json", design)
        cases, candidates = {}, []
        for a in accs:
            expected = dataset["evaluation"][a]
            req = expected["request"]
            clean = common.ext.Case("sapporo", inputs / a / "clean", inputs / a, req)
            trusted = common.load_trusted(req, store)
            common.require(trusted["trimmed_sha256"] == expected["trimmed_sha256"] and
                           all(common.digest_file(clean.sources / n) == h for n, h in req["inputs"].items()),
                           "reference or source mismatch")
            omitted = prepare_omission(common, clean, scratch / ("omitted-" + a))
            for condition, case in zip(CONDITIONS, (clean, omitted)):
                cases[a, condition] = case
                observed = common.file_hashes(case)
                matches = {r: observed[n] == expected["trimmed_sha256"][n] for r,n in req["outputs"].items()}
                common.require(all(v == (condition == "eligible" or r.endswith("U")) for r,v in matches.items()),
                               "incorrect candidate intervention")
                candidates.append(dict(accession=a, condition=condition, request_key=trusted["request_key"],
                                       four_hashes=observed, roles_match=matches))
        common.dump(out / "candidates.json", candidates)
        for i, task in enumerate(design["schedule"], 1):
            a, condition, mode = task["accession"], task["condition"], task["mode"]
            stage = dict(stage="job", index=i, **task)
            print(common.now(), f"{i}/{len(design['schedule'])}", a, condition, mode, flush=True)
            row = deliver(common, cases[a, condition], mode, policy, store, tools, scratch / f"job-{i:03}",
                          dataset["evaluation"][a])
            common.append(out / "jobs.jsonl", dict(index=i, **task, **row))
        common.dump(out / "completion.json", dict(status="ok", jobs=len(design["schedule"]),
                                                   finished_utc=common.now()))
    except Exception as exc:
        common.append(out / "failures.jsonl", dict(**stage, utc=common.now(), error=str(exc),
                                                   traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
