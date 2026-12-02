"""Recalculate clean sequencing savings from the archived 288 complete jobs."""
import argparse
from collections import defaultdict
import csv
import io
from itertools import product
import math
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, help="read an extracted sapporo-jobs.tsv")
    args = parser.parse_args()
    if args.jobs:
        table = args.jobs.read_text(encoding="utf-8")
    else:
        path = Path(__file__).resolve().parents[1] / "supplementary-data.zip"
        with ZipFile(path) as archive:
            table = archive.read("paper/supplementary-data/sapporo-jobs.tsv").decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(table), delimiter="\t"))
    groups = defaultdict(list)
    ids = set()
    for row in rows:
        elapsed = float(row["wall_s"])
        if row["status"] != "completed" or not math.isfinite(elapsed) or elapsed <= 0:
            raise ValueError("Invalid recorded complete-job time")
        groups[row["entity"], row["cache"], row["variant"], row["method"]].append(elapsed)
        ids.add((row["entity"], row["accession"], row["study"]))
    entities = sorted({entity for entity, _, _ in ids})
    caches = ("cold", "warm_inputs")
    methods = ("CAV-Plan", "static", "full_audit", "always_rerun")
    matrix = set(product(entities, caches, ("clean", "bad_binding"), methods))
    if (len(ids) != 6 or len(entities) != 6 or len({acc for _, acc, _ in ids}) != 6
            or len({project for _, _, project in ids}) != 3 or set(groups) != matrix
            or any(len(jobs) != 3 for jobs in groups.values())):
        raise ValueError("Expected six biological inputs and three complete jobs in each of 96 cells")

    indices = np.random.default_rng(20261030).integers(len(entities), size=(10000, len(entities)))
    print(f"{len(rows)} completed jobs, {len(entities)} BioSamples, {len(groups)} triplicate cells")
    print("context\tmethod\tfaster_inputs\tsaving_pct\tbootstrap_lo_pct\tbootstrap_hi_pct")
    for cache in caches:
        for method in ("CAV-Plan", "static"):
            savings = np.array([
                100 * (1 - mean(groups[e, cache, "clean", method]) /
                       mean(groups[e, cache, "clean", "always_rerun"])) for e in entities
            ])
            lower, upper = np.quantile(savings[indices].mean(axis=1), [0.025, 0.975])
            print(f"{cache}\t{method}\t{sum(savings > 0)}/6\t{savings.mean():.1f}\t{lower:.1f}\t{upper:.1f}")


if __name__ == "__main__":
    main()
