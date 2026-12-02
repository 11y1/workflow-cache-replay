"""Recalculate the sequencing and fixed-budget headline effects from the submitted data."""

import argparse
import csv
import io
import json
from pathlib import Path
import statistics
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def recalculate(archive):
    with zipfile.ZipFile(archive) as z:
        with z.open("paper/figure-data/fig03-input-means.tsv") as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
            jobs = {(r["entity"], r["cache"], r["method"]): float(r["mean_s"])
                    for r in rows if r["variant"] == "clean"}
        entities = sorted({k[0] for k in jobs})
        if len(entities) != 6:
            raise ValueError("Expected one evaluation prefix per BioSample")
        savings = {}
        for archive_key, context in (("cold", "cold"), ("warm_inputs", "preloaded")):
            for method in ("CAV-Plan", "static"):
                ratios = [jobs[e, archive_key, method] / jobs[e, archive_key, "always_rerun"] for e in entities]
                savings[f"{context}/{method}"] = 100 * (1 - statistics.mean(ratios))
        with z.open("paper/supplementary-data/core-stopping-pairs.tsv") as stream:
            rows = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig"), delimiter="\t")
            pairs = 0
            agree = 0
            fewer = set()
            affected_budget_points = set()
            all_budget_points = set()
            max_saved_checks = 0
            for r in rows:
                if r["condition"] != "reselected":
                    continue
                pairs += 1
                agree += r["decision"] == r["cav_decision"]
                point = r["metric"], r["budget_index"]
                all_budget_points.add(point)
                saved = int(r["actions"]) - int(r["cav_actions"])
                if saved > 0:
                    if r["decision"] != "reject":
                        raise ValueError("Saved checks are not confined to rejection episodes")
                    fewer.add(r["key"].rsplit("|", 2)[0])
                    affected_budget_points.add(point)
                    max_saved_checks = max(max_saved_checks, saved)
    return {"sequencing_inputs": len(entities), "sequencing_savings_percent": savings,
            "paired_decisions": pairs, "agreeing_decisions": agree,
            "budget_points": len(all_budget_points), "starts_with_fewer_adaptive_checks": len(fewer),
            "affected_budget_points": sorted(affected_budget_points), "most_checks_saved": max_saved_checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "prior-study/supplementary-data.zip")
    args = parser.parse_args()
    print(json.dumps(recalculate(args.archive), indent=2, ensure_ascii=False))
