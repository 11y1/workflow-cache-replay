"""Pair the three complete Nextflow policies on the original requests and batches."""

import argparse
import csv
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys
import tarfile

import numpy as np


HERE = Path(__file__).resolve().parent
VARIANTS = ("valid", "binding", "numerical")
MODES = ("native", "fixed", "adaptive")
SCORES = ("binding_pass", "layout_pass", "array_tolerance_pass", "consumer_summary_pass",
          "receipt_matches_array", "meets_request")
COUNT_FIELDS = ("checks", "audit_bytes", "replay_bytes", "total_bytes")
TIME_FIELDS = ("worker_s", "audit_s", "planning_s", "replay_s", "inputs_check_s", "inputs_replay_s")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_requests(root, design):
    requests = {}
    for key, entry in design["inputs"].items():
        path = root / "experiment/inputs" / f"{key}.tar"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], f"Changed request {key}")
        with tarfile.open(path) as archive:
            spec = json.load(archive.extractfile("request.json"))
        require(spec["entity"] == entry["entity"], f"Wrong entity in {key}")
        requests[key] = spec
    require(len(requests) == len({s["entity"] for s in requests.values()}) == 12, "Invalid input manifest")
    return requests


def profile(spec):
    request = spec["request"]
    return f"{request['parameters']['length']}-{len(request['signal_files'])}"


def cost_measurements(requests, output):
    with gzip.open(HERE / "fit-calibration.json.gz", "rt", encoding="utf-8") as stream:
        freeze = json.load(stream)
    online_entities = {s["entity"] for s in requests.values()}
    rows, charges = [], []
    require(len(freeze["policies"]) == len(freeze["measurements"]) == 6, "Missing a calibration layout")
    for group in freeze["measurements"]:
        entity = group["entity"]
        n, f, _ = entity.split("/")[-1].split("-")
        layout = n[1:] + "-" + f[1:]
        fit = freeze["policies"][layout]
        fit_selection = fit["selection"]
        matching = [s for s in requests.values() if profile(s) == layout]
        require(entity not in online_entities and len(matching) == 2 and len(group["values"]) == 3,
                f"Unmatched fit profile {layout}")
        require(all(s["economic_policy"] == fit for s in matching) and
                fit_selection["evaluation_outcomes_used"] is False, f"Frozen policy differs for {layout}")
        measured = []
        for i, rep in enumerate(group["values"]):
            actual = dict(acquire_s=sum(o["wall_s"] for o in rep["observations"]),
                          replay_s=rep["certificate"]["wall_s"], consume_s=rep["consume"]["wall_s"],
                          native_s=rep["native"]["wall_s"])
            require(rep["certificate"]["valid"] and len(rep["observations"]) == 7, f"Invalid fit {layout}/{i}")
            measured.append(sum(actual.values()))
            rows.append(dict(profile=layout, fit_entity=entity, repeat=i, **actual,
                             measured_components_s=measured[-1]))
        charges.append(dict(profile=layout, fit_entity=entity, timed_fit_repeats=len(measured),
                            common_fit_components_s=sum(measured), fixed_selection_s=fit_selection["wall_s"],
                            orders_examined=fit_selection["orders_examined"], priority=" ".join(fit["order"])))
    write_rows(output / "calibration-measurements.tsv", rows)
    write_rows(output / "layout-setup.tsv", charges)
    return sum(c["fixed_selection_s"] for c in charges), sum(c["common_fit_components_s"] for c in charges)


def evidence(receipt):
    mode = receipt["mode"]
    audit = receipt.get("audit", {})
    observations = audit.get("observations", [])
    certificate = audit.get("certificate") or {}
    names = [o["action"] for o in observations]
    route = receipt["path"]
    verdict = audit.get("decision", "na")
    replayed = bool(certificate.get("valid") and certificate["decision"] == verdict)
    require(len(names) == len(set(names)), "Duplicate evidence action")
    if mode == "native":
        require(not audit and route == "native", "Unexpected candidate audit in direct arm")
    else:
        require(not audit["planner_fallback"], "Search fallback occurred")
        require(verdict in ("accept", "reject") and route == ("reuse" if verdict == "accept" else "native")
                and replayed and list(certificate["action_costs"]) == names, "Certificate and route disagree")
    action_bytes = [o["bytes"] for o in observations]
    audit_bytes = sum(action_bytes)
    replay_bytes = certificate.get("bytes", 0)
    require(audit_bytes + replay_bytes == audit.get("bytes_read", 0), "Evidence bytes do not reconcile")
    return dict(route=route, verdict=verdict, replayed=int(replayed), actions=" ".join(names),
                action_bytes=" ".join(str(b) for b in action_bytes), checks=len(names), audit_bytes=audit_bytes,
                replay_bytes=replay_bytes, total_bytes=audit_bytes + replay_bytes, worker_s=receipt["worker_s"],
                audit_s=audit.get("wall_s", 0), planning_s=audit.get("planning_s", 0),
                replay_s=certificate.get("wall_s", 0),
                inputs_check_s=sum(o["wall_s"] for o in observations if o["action"] == "inputs"),
                inputs_replay_s=certificate.get("action_costs", {}).get("inputs", 0))


def collect(root, formal, design, requests, output):
    sys.path.insert(0, str(root / "analysis"))
    from score_deliveries import reference_from_archive, score_payload

    references = {k: reference_from_archive(root / "experiment/inputs" / f"{k}.tar") for k in requests}
    with (root / "results/nextflow-deliveries.tsv").open(encoding="utf-8", newline="") as stream:
        scores = {(r["variant"], int(r["repeat"]), r["mode"], r["key"]): r
                  for r in csv.DictReader(stream, delimiter="\t")}
    by_input, elapsed, registrations, registered_objects = defaultdict(list), {}, {}, {}
    all_rows = []
    for variant in VARIANTS:
        paths = list((formal / "registrations").glob(f"register_{variant}_*.json"))
        require(len(paths) == 1, f"Registration ambiguity: {variant}")
        registration = read_json(paths[0])
        require(registration["producer_jobs"] == 12 and registration["consumer_jobs"] == 12,
                f"Invalid registration: {variant}")
        registrations[variant] = registration["wall_s"]
        for key, relative in registration["registered_files"].items():
            with tarfile.open(formal / relative) as archive:
                registered_objects[variant, key] = tuple(archive.extractfile(name).read()
                                                         for name in ("invocation.json", "filtered.npy"))
    for block in design["schedule"]:
        variant, repeat = block["variant"], block["repeat"]
        labelled = {}
        for mode in ("consume", *MODES):
            coord = variant, repeat, mode
            b = read_json(formal / "batches" / f"{variant}_{repeat}_{mode}.json")
            require((b["variant"], b["repeat"], b["mode"]) == coord and b["wall_s"] > 0 and
                    len(b["receipts"]) == 12 and {i["key"] for i in b["receipts"]} == set(requests),
                    f"Missing or duplicate delivery: {coord}")
            require(b["cache_hits"] == (0 if mode == "native" else 12), f"Cache resolution differs in {coord}")
            if mode != "consume":
                require(coord not in elapsed, f"Duplicate batch {coord}")
                elapsed[coord] = b["wall_s"]
            for item in b["receipts"]:
                key = item["key"]
                receipt = read_json(formal / item["receipt_file"])
                ref = references[key]
                require((receipt["entity"], receipt["mode"], receipt["input_key"], receipt["path"]) ==
                        (ref.entity, mode, key, item["route"]), f"Receipt identity {coord}/{key}")
                score = score_payload(ref, read_json(formal / item["invocation_file"]),
                                      np.load(formal / item["array_file"], allow_pickle=False), receipt["value"])
                if item["route"] in ("consume", "reuse"):
                    delivered = tuple((formal / item[name]).read_bytes() for name in ("invocation_file", "array_file"))
                    require(delivered == registered_objects[variant, key], f"Delivered object changed {coord}/{key}")
                archived = scores[coord + (key,)]
                require(all(score[k] == int(archived[k]) for k in SCORES), f"Array re-score differs {coord}/{key}")
                if mode == "consume":
                    labelled[key] = dict(candidate_pass=score["meets_request"],
                                         candidate_binding=score["binding_pass"],
                                         candidate_array=score["array_tolerance_pass"])
                    continue
                spec = requests[key]
                record = dict(variant=variant, repeat=repeat, key=key, entity=ref.entity,
                              samples=ref.request["parameters"]["length"], files=len(ref.request["signal_files"]),
                              policy=mode, **labelled[key], **evidence(receipt),
                              delivered_pass=score["meets_request"])
                require(profile(spec) == f"{record['samples']}-{record['files']}", "Input layout differs")
                by_input[variant, key, mode].append(record)
                all_rows.append(record)
        expected = {"valid": (1, 1, 1), "binding": (0, 0, 1), "numerical": (0, 1, 0)}[variant]
        require(all(tuple(row.values()) == expected for row in labelled.values()), f"Candidate labels {variant}")
    require(len(elapsed) == 45 and len(by_input) == 108, "Incomplete pair matrix")
    write_rows(output / "requests.tsv", sorted(all_rows, key=lambda r: (r["variant"], r["repeat"], r["key"], r["policy"])))
    return by_input, elapsed, registrations


def input_summaries(by_input, output):
    rows = []
    for (variant, key, mode), repetitions in sorted(by_input.items()):
        require(len(repetitions) == len({r["repeat"] for r in repetitions}) == 5, f"Wrong repeat count {key}")
        constant = {k: v for k, v in repetitions[0].items() if k != "repeat" and k not in TIME_FIELDS}
        require(all(all(r[k] == v for k, v in constant.items()) for r in repetitions),
                f"Non-identical trajectories across repeats: {variant}/{key}/{mode}; inspect requests.tsv")
        rows.append(dict(**constant, technical_repeats=len(repetitions),
                         **{"mean_" + k: mean(r[k] for r in repetitions) for k in TIME_FIELDS}))
    write_rows(output / "input-paths.tsv", rows)
    work = []
    matched = {(r["variant"], r["files"], r["key"], r["policy"]): r for r in rows}
    for variant in VARIANTS:
        for files in (1, 8, 32):
            pairs = [(r, matched[variant, files, key, "adaptive"]) for (v, f, key, mode), r in matched.items()
                     if (v, f, mode) == (variant, files, "fixed")]
            require(len(pairs) == 4, "Expected four distinct signals per file count")
            extra = [a for f, a in pairs if "inputs" in a["actions"].split() and "inputs" not in f["actions"].split()]
            extra_times = [r["mean_inputs_check_s"] + r["mean_inputs_replay_s"] for r in extra]
            work.append(dict(variant=variant, files=files, inputs=len(pairs),
                             same_route_inputs=sum(f["route"] == a["route"] for f, a in pairs),
                             same_sequence_inputs=sum(f["actions"] == a["actions"] for f, a in pairs),
                             same_check_count_inputs=sum(f["checks"] == a["checks"] for f, a in pairs),
                             same_byte_count_inputs=sum(f["total_bytes"] == a["total_bytes"] for f, a in pairs),
                             fixed_checks=sum(f["checks"] for f, a in pairs),
                             adaptive_checks=sum(a["checks"] for f, a in pairs),
                             fixed_check_replay_bytes=sum(f["total_bytes"] for f, a in pairs),
                             adaptive_check_replay_bytes=sum(a["total_bytes"] for f, a in pairs),
                             adaptive_only_input_checks=len(extra),
                             extra_check_mean_s=mean(r["mean_inputs_check_s"] for r in extra) if extra else "na",
                             extra_replay_mean_s=mean(r["mean_inputs_replay_s"] for r in extra) if extra else "na",
                             extra_check_and_replay_mean_s=mean(extra_times) if extra else "na",
                             extra_check_and_replay_min_input_mean_s=min(extra_times) if extra else "na",
                             extra_check_and_replay_max_input_mean_s=max(extra_times) if extra else "na"))
    write_rows(output / "order-work.tsv", work)
    return rows


def crossover(charge, saving):
    return math.ceil(charge / saving) if saving > 0 else "no finite crossing"


def block_summaries(elapsed, input_rows, registrations, selection, fit, output):
    batches, contrasts, conditions = [], [], []
    for variant in VARIANTS:
        stage = {m: [elapsed[variant, r, m] for r in range(5)] for m in MODES}
        for repeat in range(5):
            times = {m: stage[m][repeat] for m in MODES}
            batches.append(dict(variant=variant, repeat=repeat, inputs=12, **{m + "_s": t for m, t in times.items()},
                                adaptive_minus_fixed_s=times["adaptive"] - times["fixed"],
                                fixed_minus_native_s=times["fixed"] - times["native"],
                                adaptive_minus_native_s=times["adaptive"] - times["native"]))
        for mode in MODES:
            inputs = [r for r in input_rows if (r["variant"], r["policy"]) == (variant, mode)]
            conditions.append(dict(variant=variant, policy=mode, inputs=len(inputs), blocks=5,
                                   input_reuses=sum(r["route"] == "reuse" for r in inputs),
                                   input_recomputations=sum(r["route"] == "native" for r in inputs),
                                   correct_inputs=sum(r["delivered_pass"] for r in inputs),
                                   **{"per_batch_" + k: sum(r[k] for r in inputs) for k in COUNT_FIELDS},
                                   mean_batch_s=mean(stage[mode]), min_batch_s=min(stage[mode]),
                                   max_batch_s=max(stage[mode]), common_fit_components_s=0 if mode == "native" else fit,
                                   prior_registration_s=0 if mode == "native" else registrations[variant],
                                   fixed_priority_selection_s=selection if mode == "fixed" else 0))
        for method, comparator in (("adaptive", "fixed"), ("fixed", "native"), ("adaptive", "native")):
            delta = [x - y for x, y in zip(stage[method], stage[comparator])]
            leave = [mean(delta[:i] + delta[i+1:]) for i in range(5)]
            order_contrast = (method, comparator) == ("adaptive", "fixed")
            contrasts.append(dict(variant=variant, method=method, comparator=comparator, paired_blocks=5,
                                  mean_delta_s=mean(delta), min_delta_s=min(delta), max_delta_s=max(delta),
                                  method_faster_blocks=sum(d < 0 for d in delta),
                                  min_leave_one_out_delta_s=min(leave), max_leave_one_out_delta_s=max(leave),
                                  fixed_setup_crossing_batches=crossover(selection, mean(delta)) if order_contrast else "na",
                                  leave_one_out_crossing_low=crossover(selection, max(leave)) if order_contrast else "na",
                                  leave_one_out_crossing_high=crossover(selection, min(leave)) if order_contrast else "na",
                                  individual_block_crossing_low=crossover(selection, max(delta)) if order_contrast else "na",
                                  individual_block_crossing_high=crossover(selection, min(delta)) if order_contrast else "na"))
    write_rows(output / "blocks.tsv", batches)
    write_rows(output / "contrasts.tsv", contrasts)
    write_rows(output / "conditions.tsv", conditions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent, help="Extracted Research Materials root")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for all tables")
    args = parser.parse_args()
    root, output = args.root.resolve(), args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    formal = root / "experiment/runs/formal"
    design = read_json(formal / "design.json")
    requests = read_requests(root, design)
    selection, fit = cost_measurements(requests, output)
    by_input, elapsed, registrations = collect(root, formal, design, requests, output)
    rows = input_summaries(by_input, output)
    block_summaries(elapsed, rows, registrations, selection, fit, output)
    print(f"{len(requests)} inputs; {len(by_input)} input, condition and policy rows; "
          f"{len(elapsed)} timed batches. Fixed enumeration {selection:.6f} s; "
          f"shared calibration components {fit:.6f} s.")


if __name__ == "__main__":
    main()
