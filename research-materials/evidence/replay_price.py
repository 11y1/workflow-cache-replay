"""Recalculate the replay-price ablation from the 720 original complete-job records."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np


METHODS = {"CAV-Plan", "static", "always_rerun", "omit_replay", "unshared_reads"}
RECORDS = Path(__file__).with_name("replay-price-jobs.jsonl.gz")


def layout(profile):
    """Sample, window and file counts in the published layout order."""
    match = re.fullmatch(r"lowpass/n(\d+)-w(\d+)-f(\d+)", profile)
    if not match:
        raise ValueError(f"Unknown convolution profile: {profile}")
    return tuple(map(int, match.groups()))


def read_inputs(source):
    jobs = defaultdict(dict)
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = (row["profile"], row["cache"], row["entity"], row["repeat"])
            method = row["method"]
            if method in jobs[key] or row["status"] != "completed" or row["wall_s"] <= 0:
                raise ValueError(f"Duplicate or incomplete job: {key}, {method}")
            if row["reused"]:
                audit = row["audit"]
                cert = audit["certificate"]
                if audit["decision"] != "accept" or not cert["valid"] or row["native"] is not None:
                    raise ValueError(f"Reuse without a replayed acceptance: {key}, {method}")
            elif row["native"] is None:
                raise ValueError(f"Missing native execution: {key}, {method}")
            jobs[key][method] = row
    if len(jobs) != 144 or any(set(block) != METHODS for block in jobs.values()):
        raise ValueError("Expected 144 complete five-policy blocks")
    return jobs


def summarize(jobs):
    cells = defaultdict(dict)
    for (profile, cache, entity, repeat), block in jobs.items():
        cells[profile, cache].setdefault(entity, {})[repeat] = block
    if len(cells) != 12:
        raise ValueError("Expected six signal layouts in both contexts")
    for profile, cache in sorted(cells, key=lambda cell: (layout(cell[0]), cell[1])):
        inputs = cells[profile, cache]
        if len(inputs) != 4 or any(set(repeats) != {0, 1, 2} for repeats in inputs.values()):
            raise ValueError(f"Expected four inputs with three repeats: {profile}, {cache}")
        times = defaultdict(list)
        reuses = defaultdict(int)
        changed = 0
        for _, repeats in sorted(inputs.items()):
            for method in METHODS:
                times[method].append(mean(block[method]["wall_s"] for block in repeats.values()))
                reuses[method] += sum(block[method]["reused"] for block in repeats.values())
            changed += sum(
                block["CAV-Plan"]["reused"] != block["omit_replay"]["reused"]
                for block in repeats.values()
            )
        omitted = np.array(times["omit_replay"])
        native_ratios = omitted / times["always_rerun"]
        priced_ratios = omitted / times["CAV-Plan"]
        rng = np.random.default_rng(20261111)
        draws = rng.integers(0, len(inputs), (10_000, len(inputs)))
        native_ci = np.quantile(native_ratios[draws].mean(axis=1), [0.025, 0.975])
        priced_ci = np.quantile(priced_ratios[draws].mean(axis=1), [0.025, 0.975])
        yield {
            "profile": profile, "context": cache, "paired_jobs": 12,
            "full_reuses": reuses["CAV-Plan"], "fixed_reuses": reuses["static"],
            "unshared_reuses": reuses["unshared_reads"], "omit_reuses": reuses["omit_replay"],
            "changed_choices": changed, "inputs_slower_than_native": int((native_ratios > 1).sum()),
            "omit_to_native": native_ratios.mean(), "lower_95": native_ci[0], "upper_95": native_ci[1],
            "omit_s": mean(times["omit_replay"]), "full_s": mean(times["CAV-Plan"]),
            "native_s": mean(times["always_rerun"]),
            "omit_to_priced": priced_ratios.mean(), "priced_lower_95": priced_ci[0],
            "priced_upper_95": priced_ci[1], "inputs_slower_than_priced": int((priced_ratios > 1).sum()),
        }


def measured_table(rows):
    lines = [r"\begin{tabular}{@{}rrlccr@{}}", r"\toprule",
             r"Signal samples & Files & Context & Zero/direct native & Zero/fully priced CAV-Plan"
             r" & Zero slower than priced \\", r"\midrule"]
    for row in rows:
        if not row["changed_choices"]:
            continue
        samples, _, files = layout(row["profile"])
        context = {"cold": "Fresh", "warm_inputs": "Preloaded"}[row["context"]]
        native = "{omit_to_native:.2f} [{lower_95:.2f}, {upper_95:.2f}]".format(**row)
        priced = "{omit_to_priced:.2f} [{priced_lower_95:.2f}, {priced_upper_95:.2f}]".format(**row)
        lines.append(f"{samples:,} & {files} & {context} & {native} & {priced} & "
                     f"{row['inputs_slower_than_priced']}/4 " + r"\\")
    return "\n".join([*lines, r"\bottomrule", r"\end{tabular}", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--table", type=Path, help="Also write the switched layouts as a LaTeX table.")
    args = parser.parse_args()
    rows = list(summarize(read_inputs(args.records)))
    if args.table:
        args.table.write_text(measured_table(rows), encoding="utf-8")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
