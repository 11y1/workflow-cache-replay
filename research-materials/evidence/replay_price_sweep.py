"""Solve CAV-Plan at six replay prices using frozen calibration and recorded input observations."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from replay_price import RECORDS, layout, read_inputs

CONVOLUTION = Path(__file__).resolve().parents[1] / "convolution"
sys.path.insert(0, str(CONVOLUTION))
from targeted_controls import economics, public_model
from sciready_cf.active.costs import CertificateCost
from sciready_cf.active.io import tupled
from sciready_cf.active.planner import Planner


PERCENT = (0, 25, 50, 75, 90, 100)


def solve(model, costs, observations, scale):
    replay = costs["certificate"]
    scaled = CertificateCost(scale * replay.base, tuple((a, scale * c) for a, c in replay.actions))
    options = dict(costs, certificate=scaled, mode="economic")
    planner = Planner(model)
    states, actions = model.initial, []
    try:
        while model.verdict(states) == "defer":
            action = planner.choose(states, actions, **options)
            if action in (None, "rerun"):
                break
            if action not in observations:
                raise ValueError(f"No recorded observation for the selected check: {action}")
            states = model.observe(states, action, observations[action])
            actions.append(action)
        reuse = model.verdict(states) == "accept" and planner.choose(states, actions, **options) != "rerun"
        if planner.fallback or not states:
            raise ValueError("Offline trajectory encountered a planning limit or an out-of-model observation")
        return reuse, tuple(actions)
    finally:
        planner.close()


def input_sweep(case, calibration, blocks):
    model = public_model(case, calibration)
    costs = economics(calibration)
    observations = {}
    for block in blocks:
        for row in block.values():
            for obs in (row["audit"] or {}).get("observations", []):
                action, outcome = obs["action"], tupled(obs["outcome"])
                if observations.setdefault(action, outcome) != outcome:
                    raise ValueError(f"Inconsistent observation for {case['entity']}, {action}")
    traces = {p: solve(model, costs, observations, p / 100) for p in PERCENT}
    for p, method in ((0, "omit_replay"), (100, "CAV-Plan")):
        for block in blocks:
            job = block[method]
            action_ids = tuple(obs["action"] for obs in job["audit"]["observations"])
            if traces[p] != (job["reused"], action_ids):
                raise ValueError(f"Endpoint mismatch with job {job['key']}")

    bracket = None
    if traces[0][0] and not traces[100][0]:
        lo, hi = 0., 1.
        while hi - lo > 0.000001:
            mid = (lo + hi) / 2
            if solve(model, costs, observations, mid)[0]:
                lo = mid
            else:
                hi = mid
        bracket = 100 * lo, 100 * hi
    return [traces[p][0] for p in PERCENT], bracket


def sweep(jobs, cases, policies):
    cells = defaultdict(list)
    for case in cases:
        if case["partition"] != "evaluate":
            continue
        profile, entity = case["profile"], case["entity"]
        for cache in ("cold", "warm_inputs"):
            calibration = policies[f"{profile}/{cache}"]["calibration"]
            blocks = [jobs[profile, cache, entity, repeat] for repeat in range(3)]
            cells[profile, cache].append(input_sweep(case, calibration, blocks))
    if len(cells) != 12 or any(len(inputs) != 4 for inputs in cells.values()):
        raise ValueError("Expected four evaluation inputs in each of twelve settings")
    for profile, cache in sorted(cells, key=lambda cell: (layout(cell[0]), cell[1])):
        inputs = cells[profile, cache]
        counts = [sum(paths[i] for paths, _ in inputs) for i in range(len(PERCENT))]
        brackets = [pair for _, pair in inputs if pair is not None]
        row = {"profile": profile, "context": cache, "inputs": len(inputs),
               "endpoint_jobs_checked": 2 * 3 * len(inputs)}
        row.update({f"reuses_at_{p}": n for p, n in zip(PERCENT, counts)})
        row["switch_lower_pct"] = min(pair[0] for pair in brackets) if brackets else None
        row["switch_upper_pct"] = max(pair[1] for pair in brackets) if brackets else None
        yield row


def sweep_table(rows):
    lines = [r"\begin{tabular}{@{}rrlrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{6}{c}{Replay estimate (\% of calibration)} & Reuse-to-native \\",
             r"\cmidrule(lr){4-9}",
             r"Signal samples & Files & Context & 0 & 25 & 50 & 75 & 90 & 100 & switch (\%) \\",
             r"\midrule"]
    for row in rows:
        samples, _, files = layout(row["profile"])
        context = {"cold": "Fresh", "warm_inputs": "Preloaded"}[row["context"]]
        counts = [row[f"reuses_at_{p}"] for p in PERCENT]
        lo, hi = row["switch_lower_pct"], row["switch_upper_pct"]
        transition = "--" if lo is None else f"{(lo + hi)/2:.1f}"
        values = [f"{samples:,}", str(files), context, *map(str, counts), transition]
        lines.append(" & ".join(values) + r" \\")
    totals = [sum(row[f"reuses_at_{p}"] == row["inputs"] for row in rows) for p in PERCENT]
    lines += [r"\midrule", r"\multicolumn{3}{l}{Settings reusing all inputs (of 12)} & "
              + " & ".join(map(str, totals)) + r" & \\", r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=RECORDS)
    parser.add_argument("--cases", type=Path, default=CONVOLUTION / "mechanism-cases.json")
    parser.add_argument("--freeze", type=Path, default=CONVOLUTION / "mechanism-freeze.json")
    parser.add_argument("--table", type=Path, help="Also write a LaTeX table of the modeled choices.")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))["cases"]
    policies = json.loads(args.freeze.read_text(encoding="utf-8"))["policies"]
    rows = list(sweep(read_inputs(args.records), cases, policies))
    if args.table:
        args.table.write_text(sweep_table(rows), encoding="utf-8")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], delimiter="\t", lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
