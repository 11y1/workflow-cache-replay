"""Summarize local execution slots, Pegasus publication and the separate core audit study."""

import argparse
from collections import defaultdict
import csv
from io import StringIO
import itertools
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
MODES = ("native", "fixed", "adaptive")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tsv(lines):
    return list(csv.DictReader(lines, delimiter="\t"))


def archived(z, name):
    return tsv(StringIO(z.read("paper/supplementary-data/" + name).decode("utf-8")))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_interval(values):
    """Percentiles of all ordered, with-replacement resamples of five original block pairs."""
    dist = sorted(mean(draw) for draw in itertools.product(values, repeat=len(values)))
    return tuple(dist[ceil(p * len(dist)) - 1] for p in (0.025, 0.975))


def slot_study(root, output):
    base = root / "concurrency"
    design = json.loads((base / "records/design.json").read_text(encoding="utf-8"))
    source = json.loads((root / "experiment/runs/formal/design.json").read_text(encoding="utf-8"))
    require(design["inputs"] == source["inputs"] and design["condition"] == "eligible", "Slot input mismatch")
    with (base / "scores/batches.tsv").open(encoding="utf-8", newline="") as stream:
        scores = {(int(r["repeat"]), int(r["slots"]), r["policy"]): r for r in tsv(stream)}
    with (base / "scores/deliveries.tsv").open(encoding="utf-8", newline="") as stream:
        deliveries = tsv(stream)
    require(len(deliveries) == len({(r["slots"], r["repeat"], r["policy"], r["key"]) for r in deliveries}) == 360
            and all(r["meets_request"] == "1" for r in deliveries), "Incomplete scientific scores")
    times = {}
    for repeat, block in enumerate(design["schedule"]):
        require(sorted(map(tuple, block)) == sorted(itertools.product((1, 4), MODES)), "Incomplete slot block")
        for position, (slots, policy) in enumerate(block):
            folder = base / f"records/slots{slots}"
            b = json.loads((folder / "batches" / f"valid_{repeat}_{policy}.json").read_text(encoding="utf-8"))
            scored = scores[repeat, slots, policy]
            with (folder / b["trace_file"]).open(encoding="utf-8", newline="") as stream:
                consumers = [r for r in tsv(stream) if r["name"].startswith("CONSUME (")]
            require(len(consumers) == 12 and all(r["status"] == "COMPLETED" for r in consumers), "Invalid trace")
            events = [(int(r[k]), v) for r in consumers for k, v in (("start", 1), ("complete", -1))]
            peak = max(itertools.accumulate(v for _, v in sorted(events)))
            require(int(scored["position"]) == position and float(scored["wall_s"]) == b["wall_s"]
                    and int(scored["consumer_peak"]) == peak == slots and scored["correct"] == "12"
                    and int(scored["certified_reuse"]) == (0 if policy == "native" else 12), "Invalid slot batch")
            times[repeat, slots, policy] = b["wall_s"]
    require(len(times) == len(scores) == 30, "Unexpected slot matrix")
    pairs, summary = [], []
    for policy in MODES:
        ratios, differences = [], []
        for repeat in range(5):
            one, four = (times[repeat, slots, policy] for slots in (1, 4))
            ratios.append(four / one)
            differences.append(four - one)
            pairs.append(dict(policy=policy, repeat=repeat, one_s=one, four_s=four,
                              four_minus_one_s=differences[-1], four_over_one=ratios[-1]))
        low, high = bootstrap_interval(differences)
        summary.append(dict(policy=policy, paired_blocks=5, inputs_per_batch=12, one_s=mean(times[r, 1, policy] for r in range(5)),
                            four_s=mean(times[r, 4, policy] for r in range(5)), mean_four_minus_one_s=mean(differences),
                            min_four_minus_one_s=min(differences), max_four_minus_one_s=max(differences),
                            block_bootstrap_p025_s=low, block_bootstrap_p975_s=high, mean_four_over_one=mean(ratios),
                            min_ratio=min(ratios), max_ratio=max(ratios), four_faster=sum(d < 0 for d in differences)))
    write(output / "slot-pairs.tsv", pairs)
    write(output / "slot-summary.tsv", summary)


def pegasus_study(z, output):
    source = json.loads((HERE / "pegasus-batch-stages.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for j in archived(z, "pegasus-stage-jobs.tsv"):
        groups[j["batch"], j["category"]].append(float(j["duration_s"]))
    stages = {"Preparation": "preparation_s", "Integrity preflight": "integrity_s", "Planner": "planning_s",
              "Compute jobs": "compute", "Stage-in jobs": "stage_in", "Stage-out jobs": "stage_out",
              "Registration jobs": "registration", "Directory jobs": "directory",
              "Launcher/postscripts": "launcher_and_postscript_s", "Complete batch": "complete_s"}
    observed = {}
    for row in source:
        mode = row["strategy"]
        repeat = int(row["batch"].split("_")[0][1:])
        for group, seconds in row["job_groups_s"].items():
            durations = groups[row["batch"], group]
            require(len(durations) == row["job_counts"][group] and isclose(sum(durations), seconds),
                    f"Pegasus stage mismatch {row['batch']}/{group}")
        entry = {**row, **row["job_groups_s"]}
        require(isclose(sum(entry[k] for k in list(stages.values())[:-1]), entry["complete_s"]),
                f"Pegasus wall time does not reconcile {mode}/{repeat}")
        for label, key in stages.items():
            observed[mode, repeat, label] = entry[key]
    means = archived(z, "pegasus-stage-means.tsv")
    rows = []
    for prior in means:
        label = prior["stage"]
        for mode in ("native", "resume", "contract", "adaptive"):
            vals = [observed[mode, rep, label] for rep in range(3)]
            require(isclose(mean(vals), float(prior[mode])), f"Pegasus prior mean differs {mode}/{label}")
            rows.append(dict(policy=mode, stage=label, inputs_per_batch=12, technical_repeats=3,
                             repeat_0_s=vals[0], repeat_1_s=vals[1], repeat_2_s=vals[2],
                             mean_s=mean(vals), min_s=min(vals), max_s=max(vals)))
    write(output / "pegasus-publication.tsv", rows)


def core_study(z, output):
    pairs = archived(z, "path-timing-pairs.tsv")
    rows = []
    for original in archived(z, "path-timing-summary.tsv"):
        condition = {k: original[k] for k in ("cohort", "metric", "cache_mode")}
        members = [r for r in pairs if all(r[k] == v for k, v in condition.items())]
        require(len(members) == len({(r["task_id"], r["repeat"]) for r in members}) == int(original["technical_pairs"])
                and len({r["entity"] for r in members}) == int(original["inputs"]), "Invalid core audit group")
        require(all(r["fixed_minus_adaptive_actions"] == original["fixed_minus_adaptive_actions"] and
                    r["fixed_minus_adaptive_bytes"] == original["fixed_minus_adaptive_bytes"] for r in members),
                "Work-count changes within core audit group")
        rows.append({k: original[k] for k in ("cohort", "metric", "cache_mode", "requests", "inputs", "sources",
                     "technical_pairs", "fixed_minus_adaptive_actions", "fixed_minus_adaptive_bytes",
                     "fixed_minus_adaptive_s", "difference_ci_low_s", "difference_ci_high_s")})
    write(output / "core-audits.tsv", rows)
    amort = archived(z, "path-timing-amortization.tsv")
    finite = []
    for r in amort:
        saving = float(r["adaptive_minus_fixed_online_s"])
        crossing = ceil(float(r["selection_all_nine_budgets_s"]) / saving) if saving > 0 else "NA"
        require(str(crossing) == r["break_even_requests"], "Core amortization cross-check failed")
        if saving > 0:
            finite.append(crossing)
    print(f"Core audit study: {len(finite)}/{len(amort)} settings with positive fixed online savings, "
          f"{min(finite)} to {max(finite)} requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    slot_study(args.root, args.out)
    with ZipFile(args.root / "prior-study/supplementary-data.zip") as packed:
        pegasus_study(packed, args.out)
        core_study(packed, args.out)
    print("Reconciled 30 local slot batches and 12 Pegasus publication batches.")


if __name__ == "__main__":
    main()
