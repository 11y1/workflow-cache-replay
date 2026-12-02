"""Aggregate independent delivery scores by serial batch and paired repeat."""

import argparse
import csv
from pathlib import Path
import statistics

from score_deliveries import MODES, ROOT, VARIANTS, write_tsv


LABELS = {
    "native": "Recompute", "consume": "Direct cache", "assertion": "Independent assertions",
    "audit": "Fixed audit", "fixed": "Economic fixed", "adaptive": "CAV-Plan",
}
CONDITIONS = {"valid": "Eligible", "binding": "Cutoff mismatch", "numerical": "Numerical violation"}
COUNT_FIELDS = ("deliveries", "consumer_summary_pass", "array_tolerance_pass", "binding_pass",
                "layout_pass", "receipt_matches_array", "meets_request", "native_deliveries",
                "certified_reuse", "replayed_rejection", "unverified_release")


def summarize(folder):
    with (folder / "nextflow-batches.tsv").open(encoding="utf-8", newline="") as stream:
        batches = list(csv.DictReader(stream, delimiter="\t"))
    by_key = {(r["variant"], int(r["repeat"]), r["mode"]): r for r in batches}
    expected = {(v, r, m) for v in VARIANTS for r in range(5) for m in MODES}
    if len(batches) != len(expected) or set(by_key) != expected:
        raise ValueError("Expected five complete repeats of the three conditions and six methods")
    with (folder / "nextflow-paired-requests.tsv").open(encoding="utf-8", newline="") as stream:
        requests = list(csv.DictReader(stream, delimiter="\t"))
    expected_requests = {(v, r, f"case{i:02d}") for v in VARIANTS for r in range(5) for i in range(12)}
    if (len(requests) != len(expected_requests) or
            {(p["variant"], int(p["repeat"]), p["key"]) for p in requests} != expected_requests):
        raise ValueError("Expected one fixed/adaptive request pair per condition, repeat and input")
    summary, pairs = [], []
    for variant in VARIANTS:
        for mode in MODES:
            block = [by_key[variant, r, mode] for r in range(5)]
            seconds = [float(r["batch_s"]) for r in block]
            totals = {field: sum(int(r[field]) for r in block) for field in COUNT_FIELDS}
            summary.append(dict(variant=variant, mode=mode, batches=5,
                                mean_s=statistics.mean(seconds), min_s=min(seconds),
                                max_s=max(seconds), median_s=statistics.median(seconds), **totals))
            comparators = ["native", "assertion"]
            if mode == "adaptive":
                comparators.extend(["fixed", "audit"])
            for comparator in comparators:
                if mode == comparator:
                    continue
                for repeat, sec in enumerate(seconds):
                    baseline = float(by_key[variant, repeat, comparator]["batch_s"])
                    pairs.append(dict(variant=variant, repeat=repeat, mode=mode, comparator=comparator,
                                      seconds=sec, comparator_s=baseline, delta_s=sec - baseline,
                                      ratio=sec / baseline))
    paired_groups = {}
    for row in pairs:
        key = row["variant"], row["mode"], row["comparator"]
        paired_groups.setdefault(key, []).append(row)
    contrasts = []
    for (variant, mode, comparator), records in paired_groups.items():
        delta = [r["delta_s"] for r in records]
        for i, row in enumerate(records):
            row["mean_delta_other_repeats_s"] = statistics.mean(delta[:i] + delta[i+1:])
        contrasts.append(dict(variant=variant, mode=mode, comparator=comparator,
                              paired_batches=len(records), mean_delta_s=statistics.mean(delta),
                              min_delta_s=min(delta), max_delta_s=max(delta),
                              faster_batches=sum(d < 0 for d in delta),
                              mean_paired_ratio=statistics.mean(r["ratio"] for r in records)))
    write_tsv(folder / "nextflow-summary.tsv", summary)
    write_tsv(folder / "nextflow-paired-batches.tsv", pairs)
    write_tsv(folder / "nextflow-contrasts.tsv", contrasts)
    return summary, by_key, requests, contrasts


def write_tables(folder, summary, batches, requests, contrasts):
    by_cell = {(s["variant"], s["mode"]): s for s in summary}
    lines = [r"\begin{tabular}{@{}l rr rr rr@{}}", r"\toprule",
             " & " + " & ".join(fr"\multicolumn{{2}}{{c}}{{{CONDITIONS[v]}}}" for v in VARIANTS) + r" \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Strategy & Met/60 & Mean s & Met/60 & Mean s & Met/60 & Mean s \\", r"\midrule"]
    for mode in MODES:
        cells = [LABELS[mode]]
        for variant in VARIANTS:
            row = by_cell[variant, mode]
            if row["deliveries"] != 60:
                raise ValueError(f"Incomplete cell: {variant}, {mode}")
            cells.extend([str(row["meets_request"]), f"{row['mean_s']:.2f}"])
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\midrule",
                  r"\multicolumn{7}{@{}l}{\textit{CAV-Plan paired with economic fixed order}} \\"])
    fixed = {c["variant"]: c for c in contrasts if c["mode"] == "adaptive" and c["comparator"] == "fixed"}
    same_order = [sum(int(p["same_actions"]) for p in requests if p["variant"] == v) for v in VARIANTS]
    for label, values in (
            ("Identical action sequence", [f"{n}/60" for n in same_order]),
            ("CAV-Plan faster", [f"{fixed[v]['faster_batches']}/5" for v in VARIANTS]),
            ("Mean paired difference (s)", [f"{fixed[v]['mean_delta_s']:+.2f}" for v in VARIANTS])):
        cells = [label] + [fr"\multicolumn{{2}}{{c}}{{{x}}}" for x in values]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (folder / "nextflow-main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Condition & Strategy & Summary & Array & Met & Replay A/R & Mean [min, max] s \\", r"\midrule"]
    for variant in VARIANTS:
        for i, mode in enumerate(MODES):
            row = by_cell[variant, mode]
            timing = f"{row['mean_s']:.2f} [{row['min_s']:.2f}, {row['max_s']:.2f}]"
            replay = (f"{row['certified_reuse']}/{row['replayed_rejection']}"
                      if mode in ("audit", "fixed", "adaptive") else "--")
            cells = [CONDITIONS[variant] if i == 0 else "", LABELS[mode],
                     *(str(row[k]) for k in ("consumer_summary_pass", "array_tolerance_pass",
                                              "meets_request")), replay, timing]
            lines.append(" & ".join(cells) + r" \\")
        if variant != VARIANTS[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (folder / "nextflow-supplement.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    lines = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
             r"Condition & Strategy & Repeat 1 & Repeat 2 & Repeat 3 & Repeat 4 & Repeat 5 \\", r"\midrule"]
    for variant in VARIANTS:
        for i, mode in enumerate(MODES):
            cells = [CONDITIONS[variant] if i == 0 else "", LABELS[mode]]
            for repeat in range(5):
                seconds = float(batches[variant, repeat, mode]["batch_s"])
                cells.append(f"{seconds:.2f}")
            lines.append(" & ".join(cells) + r" \\")
        if variant != VARIANTS[-1]:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (folder / "nextflow-repeats.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    table, batches, requests, contrasts = summarize(args.results)
    write_tables(args.results, table, batches, requests, contrasts)
    print(f"Generated {len(table)} method/condition cells and their paired timing contrasts.")
