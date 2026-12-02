"""Validate the paired run and regenerate all published sequencing summaries."""
import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, median


HERE = Path(__file__).resolve().parent
MODES = ("retained", "complete", "native")
USES = (1, 2, 5, 10)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def quantile(sorted_values, q):
    point = q * (len(sorted_values) - 1)
    low = math.floor(point)
    return sorted_values[low] + (point - low) * (sorted_values[math.ceil(point)] - sorted_values[low])


def describe(values, *, bootstrap=False):
    d = {"mean": mean(values), "median": median(values), "min": min(values), "max": max(values)}
    if bootstrap:
        # Every ordered size-six empirical resample is equally likely, including duplicates.
        averages = sorted(sum(sample) / len(values) for sample in itertools.product(values, repeat=len(values)))
        d["paired_input_bootstrap95"] = [quantile(averages, 0.025), quantile(averages, 0.975)]
    return d


def analyze(source, out, native_references):
    design, completion = read(source / "design.json"), read(source / "completion.json")
    jobs, setups = lines(source / "jobs.jsonl"), lines(source / "setup.jsonl")
    require(not design["pilot"] and completion["status"] == "ok" and completion["omission_passed"],
            "expected completed formal trial")
    accs = design["accessions"]
    require(len(accs) == len(set(accs)) == len(set(s["biosample"] for s in setups)) == 6 and
            len(setups) == 6 and {s["accession"] for s in setups} == set(accs) and
            len(jobs) == len(design["schedule"]) == 54, "incomplete study")
    lookup = {r["accession"]: r for r in setups}
    archived = read(native_references)["evaluation"]
    require(set(archived) == set(accs) and hashlib.sha256(native_references.read_bytes()).hexdigest() ==
            design["source_manifest_sha256"], "archived reference file differs")
    for a in accs:
        setup = lookup[a]
        record = read(source / "references" / (setup["request_key"] + ".json"))
        encoded = json.dumps(record["binding"], sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        require(hashlib.sha256(encoded).hexdigest() == record["request_key"] == setup["request_key"] and
                record["binding"]["request"] == archived[a]["request"] and
                record["binding"]["ordered_inputs"] == [list(pair) for pair in archived[a]["request"]["inputs"].items()] and
                setup["input_sha256"] == archived[a]["request"]["inputs"] and
                record["trimmed_sha256"] == setup["trimmed_sha256"] == archived[a]["trimmed_sha256"],
                "persisted reference or original request mismatch")
    omission = read(source / "omission.json")
    require(omission["different_request_lookup_absent"] and not omission["old_certificate_still_valid"]
            and omission["original"]["consumer"]["outputs"]["1P"]["records"] == 18803
            and omission["fresh_retained"]["consumer"]["outputs"]["1P"]["records"] == 18802
            and omission["fresh_retained"]["retained_replay_valid"]
            and omission["fresh_retained"]["consumer"]["qc_totals"] == [20000, 20000]
            and omission["fresh_complete"]["decision"] == "reject" and omission["fresh_complete"]["consumer"] is None
            and omission["fresh_complete"]["full_evidence"]["replay"]["roles_match"] ==
            {"1P": False, "1U": True, "2P": False, "2U": True}, "omission control failed")
    measures, amortization = [], []
    for i, (j, scheduled) in enumerate(zip(jobs, design["schedule"]), 1):
        require(j["index"] == i and all(j[k] == v for k, v in scheduled.items()) and
                j["status"] == "ok" and j["wall_s"] > 0, "unexpected or failed job")
        jscore = j["post_timer_score"]
        require(jscore["consumer_matches"] and j["consumer"] == archived[j["accession"]]["consumer"] and jscore["native_invocation_matches"] and
                jscore["exit_codes"] == [0, 0, 0] and jscore["trimmed_sha256"] == lookup[j["accession"]]["trimmed_sha256"],
                "output score failed")
        if j["mode"] != "native":
            require(j["decision"] == "accept" and j["retained_replay_valid"] and len(set(j["actions"])) == 7,
                    "eligible candidate missing retained certificate")
        if j["mode"] == "complete":
            for phase in ("acquisition", "replay"):
                gate = j["full_evidence"][phase]
                require(gate["accept"] and set(gate["roles_match"]) == {"1P", "1U", "2P", "2U"} and
                        all(gate["roles_match"].values()) and gate["request_key"] == lookup[j["accession"]]["request_key"],
                        "four-file comparison failed")
    for a in accs:
        s = lookup[a]
        require(s["status"] == "ok" and s["archived_match"] and len(s["trimmed_sha256"]) == 4 and
                [step["exit_code"] for step in s["steps"]] == [0, 0, 0], "unverified setup")
        sample_jobs = [j for j in jobs if j["accession"] == a]
        for mode in MODES:
            arm = [j for j in sample_jobs if j["mode"] == mode]
            require(sorted(j["repeat"] for j in arm) == [1, 2, 3] and sorted(j["position"] for j in arm) == [1, 2, 3],
                    "method positions or repeats unbalanced")
        for repeat in (1, 2, 3):
            block = [j for j in sample_jobs if j["repeat"] == repeat]
            require(len(block) == 3 and {j["mode"] for j in block} == set(MODES)
                    and all(j["consumer"] == block[0]["consumer"] for j in block), "unmatched block")
        avg = {m: mean(j["wall_s"] for j in sample_jobs if j["mode"] == m) for m in MODES}
        complete = [j for j in sample_jobs if j["mode"] == "complete"]
        saved = avg["native"] - avg["complete"]
        c = sample_jobs[0]["consumer"]
        measures.append({
            "accession": a, "biosample": s["biosample"], "input_pairs": c["qc_totals"][0],
            "retained_pairs": c["outputs"]["1P"]["records"], **{m + "_s": avg[m] for m in MODES},
            "complete_minus_retained_s": avg["complete"] - avg["retained"], "native_minus_complete_s": saved,
            "retained_saving_pct": 100 * (1 - avg["retained"]/avg["native"]),
            "complete_saving_pct": 100 * saved / avg["native"], "setup_s": s["wall_s"],
            "break_even_reuses": math.ceil(s["wall_s"] / saved) if saved > 0 else None,
            "complete_acquire_reference_s": mean(j["full_evidence"]["acquisition"]["reference_check_s"] for j in complete),
            "complete_replay_reference_s": mean(j["full_evidence"]["replay"]["reference_check_s"] for j in complete),
            "complete_retained_replay_s": mean(j["retained_replay_s"] for j in complete),
        })
        for k in USES:
            total = s["wall_s"] + k * avg["complete"]
            amortization.append({"accession": a, "eligible_reuses": k, "setup_s": s["wall_s"],
                                 "complete_s_per_reuse": total / k, "complete_total_s": total,
                                 "native_total_s": k * avg["native"], "native_minus_complete_s_per_reuse": avg["native"] - total / k})
    out.mkdir(parents=True, exist_ok=True)
    tsv(out / "by-input.tsv", measures)
    tsv(out / "amortization.tsv", amortization)
    fields = ["retained_s", "complete_s", "native_s", "setup_s", "complete_minus_retained_s", "native_minus_complete_s",
              "retained_saving_pct", "complete_saving_pct", "complete_acquire_reference_s", "complete_replay_reference_s",
              "complete_retained_replay_s"]
    summary = {f: describe([r[f] for r in measures], bootstrap=f in ("complete_saving_pct", "retained_saving_pct",
                                                                      "complete_minus_retained_s", "native_minus_complete_s"))
               for f in fields}
    pair_rows = []
    for a, repeat in itertools.product(accs, (1, 2, 3)):
        block = {j["mode"]: j["wall_s"] for j in jobs if j["accession"] == a and j["repeat"] == repeat}
        pair_rows.append({"accession": a, "repeat": repeat, **{k + "_s": v for k, v in sorted(block.items())},
                          "complete_minus_retained_s": block["complete"] - block["retained"],
                          "native_minus_complete_s": block["native"] - block["complete"]})
    tsv(out / "paired-blocks.tsv", pair_rows)
    summary["complete_faster_than_retained_inputs"] = sum(r["complete_minus_retained_s"] < 0 for r in measures)
    summary["complete_faster_than_native_inputs"] = sum(r["native_minus_complete_s"] > 0 for r in measures)
    summary["individual_break_even_reuses"] = {r["accession"]: r["break_even_reuses"] for r in measures}
    gain = summary["native_minus_complete_s"]["mean"]
    summary["equal_allocation_break_even_reuses_per_input"] = math.ceil(summary["setup_s"]["mean"] / gain) if gain > 0 else None
    summary["mean_amortized_complete_s_per_reuse"] = {k: mean(r["complete_s_per_reuse"] for r in amortization
                                                             if r["eligible_reuses"] == k) for k in USES}
    summary["setup_components_s"] = {key: mean(r[key] for r in setups) for key in
                                     ("source_check_s", "native_receipt_s", "four_hashes_and_registration_s")}
    summary["design"] = {"biosamples": len(accs), "eligible_jobs": len(jobs), "paired_blocks": len(pair_rows),
                         "setups": len(setups), "unit": "wall-clock seconds", "native_artifact_score_per_job": 4,
                         "exact_empirical_resamples": len(accs) ** len(accs), "native_steps_per_rerun": 3}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=HERE / "analysis")
    parser.add_argument("--native-references", type=Path, default=HERE.parent / "prior-study/sequencing/native-references.json")
    args = parser.parse_args()
    print(json.dumps(analyze(args.results, args.out, args.native_references), indent=2))
