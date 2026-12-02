"""Paired whole-job sequencing comparison using the archived implementation."""
import argparse
import csv
import gc
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
ORDER_SEED = 261126
MODES = ("retained", "complete", "native")
ARCHIVES = {
    "fastqc_v0.11.9.zip": "15510a176ef798e40325b717cac556509fb218268cfdb9a35ea6776498321369",
    "Trimmomatic-0.38.zip": "dbef403d339b7767531159c01faa2d89d1bcf2ddd07e57b51df50e8787f16159",
}
RUNNER_SHA = "3181e09b015e0af04f7a75d4a7041bc2d70f10dfb02b9b945afb7b02f5064bd8"


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def append(path, value):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def digest_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_implementation(root):
    global ext, rerun, CertificateCost
    sys.path.insert(0, str(root / "experiment/code/src"))
    from sciready_cf.active import external_workflows as ext
    from sciready_cf.active.costs import CertificateCost
    from sciready_cf.active.external_replay import rerun
    source = Path(sys.modules[rerun.__module__].__file__)
    require(digest_file(source) == RUNNER_SHA, "unexpected native runner")
    active = source.parent
    return {p.name: digest_file(p) for p in sorted(active.glob("*.py"))}


def check_tools(tools):
    counts = {}
    for name, expected in ARCHIVES.items():
        path = tools / name
        require(digest_file(path) == expected, "unexpected tool archive: " + name)
        with ZipFile(path) as distribution:
            members = [item for item in distribution.infolist() if not item.is_dir()]
            for item in members:
                require((tools / item.filename).read_bytes() == distribution.read(item),
                        "unpacked tool differs: " + item.filename)
            counts[name] = len(members)
    return counts


def binding(request):
    # Input order distinguishes mates even when canonical JSON sorts mapping keys.
    return {
        "format": "sequencing-native-trim/1", "request": request,
        "ordered_inputs": list(request["inputs"].items()), "recipe": ext.RECIPE,
        "output_roles": [[part, request["outputs"][part]] for part in ext.TRIM_PARTS],
        "native_runner_sha256": RUNNER_SHA, "tool_zip_sha256": ARCHIVES,
    }


def request_key(request):
    encoded = json.dumps(binding(request), sort_keys=True, ensure_ascii=True,
                         separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def load_trusted(request, store):
    key = request_key(request)
    record = json.loads((store / (key + ".json")).read_bytes())
    # JSON serializes input (name, digest) tuples as lists.
    expected_binding = json.loads(json.dumps(binding(request)))
    require(record["request_key"] == key and record["binding"] == expected_binding, "trusted request mismatch")
    require(set(record["trimmed_sha256"]) == set(request["outputs"].values()), "incomplete trusted reference")
    require(all(len(h) == 64 and set(h) <= set("0123456789abcdef") for h in record["trimmed_sha256"].values()),
            "invalid trusted digest")
    return record


def file_hashes(case):
    return {name: digest_file(case.bundle / name) for name in case.request["outputs"].values()}


def validate_native(receipt, request):
    require(receipt["status"] == "completed" and receipt["recipe"] == ext.RECIPE and
            receipt["inputs"] == request["inputs"], "unexpected native invocation")
    steps = receipt["steps"]
    require([s["step"] for s in steps] == ["qc1", "trimming", "qc2"] and
            all(s["exit_code"] == 0 for s in steps), "native recipe did not complete")
    return [{k: s[k] for k in ("step", "exit_code", "wall_s")} for s in steps]


def build_reference(case, tools, out, store):
    """This function can read only the frozen request, source prefixes and tools."""
    started = time.perf_counter()
    src_hashes = {n: digest_file(case.sources / n) for n in case.request["inputs"]}
    require(src_hashes == case.request["inputs"], "source prefixes differ from request")
    inputs_done = time.perf_counter()
    native = ext.Case("sapporo", out, case.sources, case.request)
    receipt = rerun(native, out, tools)
    steps = validate_native(receipt, case.request)
    native_done = time.perf_counter()
    hashes = file_hashes(native)
    key = request_key(case.request)
    record = {"request_key": key, "binding": binding(case.request), "trimmed_sha256": hashes}
    path = store / (key + ".json")
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
        handle.flush()
        os.fsync(handle.fileno())
    require(load_trusted(case.request, store)["trimmed_sha256"] == hashes, "reference write/read mismatch")
    finished = time.perf_counter()
    return {"wall_s": finished - started, "source_check_s": inputs_done - started,
            "native_receipt_s": native_done - inputs_done, "four_hashes_and_registration_s": finished - native_done,
            "input_sha256": src_hashes, "steps": steps, "request_key": key, "trimmed_sha256": hashes,
            "receipt_write_retries": len(receipt["write_retry_events"])}


def completeness_check(request, hashes, store):
    start = time.perf_counter()
    trusted = load_trusted(request, store)
    roles = {p: hashes[name] == trusted["trimmed_sha256"][name] for p, name in request["outputs"].items()}
    return {"request_key": trusted["request_key"], "roles_match": roles,
            "accept": all(roles.values()), "reference_check_s": time.perf_counter() - start}


def reuse(case, policy, store, complete):
    economic = dict(rerun=policy["rerun_s"], reuse=policy["reuse_s"], future_plan=0.0,
                    certificate=CertificateCost.from_dict(policy["certificate_cost"]))
    full = {}

    def verifier(case, evidence, decision, *, context_options):
        if decision != "accept":
            return ext.verify(case, evidence, decision, context_options=context_options)
        # All four acquisition hashes already bind the bytes read by paired/orphan checks.
        observations = {e["action"]: e for e in evidence}
        acquired = {}
        for part, name in case.request["outputs"].items():
            evidence_action = "paired" if part.endswith("P") else "orphans"
            acquired[name] = observations[evidence_action]["files"]["bundle:" + name]
        full["acquisition"] = completeness_check(case.request, acquired, store)
        # The independent verifier reopens the physical files, uses its separate parser/hash
        # implementation, and compares every observed action to the submitted certificate.
        verified, ctx = ext.verify(case, evidence, decision, context_options=context_options, return_context=True)
        again = {name: ctx._digest(ctx.get(name)) for name in case.request["outputs"].values()}
        full["replay"] = completeness_check(case.request, again, store)
        require(acquired == again and full["acquisition"]["roles_match"] == full["replay"]["roles_match"]
                and full["acquisition"]["request_key"] == full["replay"]["request_key"], "full replay disagrees")
        return verified

    options = {"certificate_verifier": verifier} if complete else {}
    result, ctx = ext.audit(case, "CAV-Plan", costs=policy["costs"], order=policy["order"],
                            economic=economic, return_context=True, **options)
    cert = result["certificate"]
    require(cert is not None and cert["valid"], "invalid retained-read certificate")
    admitted = result["decision"] == "accept" and (not complete or full["replay"]["accept"])
    consumer = ext.consume(case, ctx) if admitted else None
    finished = time.perf_counter()
    row = {
        "decision": "accept" if admitted else "reject", "retained_decision": result["decision"],
        "retained_replay_valid": cert["valid"], "retained_replay_s": cert["wall_s"],
        "audit_including_replay_s": result["wall_s"], "planning_s": result["planning_s"],
        "actions": [e["action"] for e in result["observations"]],
        "audit_and_replay_bytes": result["bytes_read"], "replay_bytes": cert["bytes"],
        "consumer": consumer["value"] if consumer else None, "consumer_s": consumer["wall_s"] if consumer else None,
        "consumer_extra_bytes": consumer["bytes"] if consumer else None, "full_evidence": full,
    }
    return finished, row, result["observations"]


def score(case, expected, consumer):
    checked = file_hashes(case)
    require(checked == expected["trimmed_sha256"], "eligible output mismatch")
    require(consumer == expected["consumer"], "delivered consumer disagrees with independent native record")
    steps = validate_native(json.loads((case.bundle / "invocation.json").read_bytes()), case.request)
    return {"trimmed_sha256": checked, "consumer_matches": True, "native_invocation_matches": True,
            "exit_codes": [s["exit_code"] for s in steps]}


def job(case, mode, policy, store, tools, out, expected):
    gc.collect()
    start = time.perf_counter()
    if mode == "native":
        native = ext.Case("sapporo", out, case.sources, case.request)
        receipt = rerun(native, out, tools)
        consumed = ext.consume(native)
        finished = time.perf_counter()
        row = {"decision": "rerun", "consumer": consumed["value"], "consumer_s": consumed["wall_s"],
               "consumer_extra_bytes": consumed["bytes"], "steps": validate_native(receipt, case.request),
               "receipt_write_retries": len(receipt["write_retry_events"])}
        delivered = native
    else:
        finished, row, _ = reuse(case, policy, store, mode == "complete")
        require(row["decision"] == "accept", "frozen eligible candidate rejected")
        delivered = case
    row["wall_s"] = finished - start
    row["post_timer_score"] = score(delivered, expected, row["consumer"])
    return row


def omitted_control(case, policy, store, out, archived):
    original = reuse(case, policy, store, True)
    require(original[1]["decision"] == "accept", "pre-omission full check failed")
    out.mkdir()
    for name in ["invocation.json", *case.request["outputs"].values(), *case.request["qc_reports"]]:
        shutil.copyfile(case.bundle / name, out / name)
    for part in ("1P", "2P"):
        path = out / case.request["outputs"][part]
        lines = path.read_bytes().splitlines(keepends=True)
        require(len(lines) >= 8 and len(lines) % 4 == 0, "incomplete paired FASTQ")
        path.write_bytes(b"".join(lines[:-4]))
    changed = ext.Case("sapporo", out, case.sources, case.request)
    old_valid = True
    try:
        old_valid = ext.verify(changed, original[2], "accept")["valid"]
    except ValueError as exc:
        if str(exc) != "external_certificate_mismatch":
            raise
        old_valid = False
    retained = reuse(changed, policy, store, False)[1]
    complete = reuse(changed, policy, store, True)[1]
    different_request = dict(case.request, qc_reports=list(reversed(case.request["qc_reports"])))
    different_key_absent = False
    try:
        load_trusted(different_request, store)
    except FileNotFoundError:
        different_key_absent = True
    require(not old_valid and original[1]["consumer"] == archived["original_consumer"] and
            retained["decision"] == "accept" and retained["consumer"] == archived["changed_consumer"] and
            complete["decision"] == "reject" and complete["consumer"] is None and
            complete["full_evidence"]["replay"]["roles_match"] == {"1P": False, "2P": False, "1U": True, "2U": True} and
            different_key_absent, "omission or request substitution control failed")
    return {"accession": "DRR018436", "removed": ["final record of 1P", "final record of 2P"],
            "old_certificate_still_valid": old_valid, "original": original[1], "fresh_retained": retained,
            "fresh_complete": complete, "different_request_lookup_absent": different_key_absent}


def schedule(accessions, pilot):
    randomizer = random.Random(ORDER_SEED)
    orders = list(itertools.permutations(MODES))
    base = {a: orders[i % len(orders)] for i, a in enumerate(accessions)}
    rows = []
    for repeat in range(1 if pilot else 3):
        shuffled = list(accessions)
        randomizer.shuffle(shuffled)
        for accession in shuffled:
            order = base[accession]
            for position, mode in enumerate(order[repeat:] + order[:repeat], 1):
                rows.append(dict(accession=accession, repeat=repeat + 1, position=position, mode=mode))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=HERE.parent)
    parser.add_argument("--inputs", type=Path, required=True, help="root containing ACCESSION/FASTQ.gz and ACCESSION/clean/")
    parser.add_argument("--tools", type=Path, required=True, help="verified archives and their unpacked directories")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--pilot", action="store_true", help="one DRR018436 block and the omission control")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    root, inputs, tools, out = (p.resolve() for p in (args.bundle_root, args.inputs, args.tools, args.out))
    out.mkdir(parents=True, exist_ok=False)
    scratch = out / "generated"
    store = out / "references"
    scratch.mkdir()
    store.mkdir()
    stage = {"stage": "preflight"}
    try:
        modules = load_implementation(root)
        counts = check_tools(tools)
        java = subprocess.run(["java", "-version"], check=True, capture_output=True, text=True)
        prior = root / "prior-study/sequencing"
        all_refs = json.loads((prior / "native-references.json").read_bytes())
        policy = all_refs["cold_policy"]
        accs = ["DRR018436"] if args.pilot else sorted(all_refs["evaluation"])
        require(len(accs) == (1 if args.pilot else 6), "evaluation set changed")
        with ZipFile(root / "prior-study/supplementary-data.zip") as z:
            old_control = json.loads(z.read("paper/supplementary-data/sapporo-omitted-pair.json"))
            rows = csv.DictReader(io.StringIO(z.read("paper/supplementary-data/input-files.tsv").decode()), delimiter="\t")
            sources = [r for r in rows if r["accession"] in accs]
        design = {"pilot": args.pilot, "start_utc": now(), "python": sys.version, "platform": platform.platform(),
                  "processor": platform.processor(), "logical_cpus": os.cpu_count(), "java": (java.stderr or java.stdout).strip(),
                  "tool_archives_sha256": ARCHIVES, "extracted_tool_files_verified": counts,
                  "implementation_sha256": modules, "source_manifest_sha256": digest_file(prior / "native-references.json"),
                  "benchmark_sha256": digest_file(Path(__file__)), "order_seed": ORDER_SEED,
                  "clock": str(time.get_clock_info("perf_counter")), "accessions": accs, "schedule": schedule(accs, args.pilot)}
        dump(out / "design.json", design)
        cases = {}
        for a in accs:
            ref = all_refs["evaluation"][a]
            request = ref["request"]
            expected = {r["name"]: r["sha256"] for r in sources if r["accession"] == a}
            require(expected == request["inputs"], "request/input manifest mismatch")
            case = ext.Case("sapporo", inputs / a / "clean", inputs / a, request)
            cases[a] = case
            stage = {"stage": "reference", "accession": a}
            print(now(), "reference", a, flush=True)
            result = build_reference(case, tools, scratch / ("trusted-" + a), store)
            require(result["trimmed_sha256"] == ref["trimmed_sha256"], "new native run differs from archived hashes")
            append(out / "setup.jsonl", dict(accession=a, biosample=next(r["biosample"] for r in sources if r["accession"] == a),
                                             status="ok", archived_match=True, **result))
        for n, task in enumerate(design["schedule"], 1):
            a = task["accession"]
            stage = {"stage": "job", "index": n, **task}
            print(now(), f"job {n}/{len(design['schedule'])}", a, task["mode"], flush=True)
            row = job(cases[a], task["mode"], policy, store, tools, scratch / f"native-{n:02d}-{a}",
                      all_refs["evaluation"][a])
            append(out / "jobs.jsonl", dict(index=n, status="ok", **task, **row))
        stage = {"stage": "omission_control"}
        control = omitted_control(cases["DRR018436"], policy, store, scratch / "omitted-pair", old_control)
        dump(out / "omission.json", control)
        dump(out / "completion.json", {"status": "ok", "finished_utc": now(), "jobs": len(design["schedule"]),
                                       "setups": len(accs), "omission_passed": True})
        print(now(), "completed", flush=True)
    except Exception as exc:
        append(out / "failures.jsonl", dict(**stage, utc=now(), error_type=type(exc).__name__, message=str(exc),
                                            traceback=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
