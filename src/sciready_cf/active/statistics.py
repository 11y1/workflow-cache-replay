"""Source-balanced, paired entity inference; all views remain in one cluster."""
from collections import defaultdict
import numpy as np


def entity_auc(rows, labels, *, budget_grid=tuple(range(9))):
    grid = tuple(budget_grid)
    if len(grid) < 2 or any(b <= a for a, b in zip(grid, grid[1:])):
        raise ValueError("invalid_budget_grid")
    meta = {r["task_id"]: r for r in labels}
    task_curves = defaultdict(dict)
    for row in rows:
        key = (row["method"], row["task_id"], row.get("seed", 101))
        budget = row["budget"]
        if budget in task_curves[key]: raise ValueError("duplicate_task_budget")
        valid = row.get("verification", {}).get("valid", False)
        task_curves[key][budget] = float(valid and row["decision"] in ("accept", "reject") and not row.get("error") and not row.get("unsafe_determination"))
    for method in {key[0] for key in task_curves}:
        if {tid for m, tid, seed in task_curves if m == method} != set(meta):
            raise ValueError("unpaired_task_cohorts")
    groups = defaultdict(list)
    for (method, tid, _), curve in task_curves.items():
        if set(curve) != set(grid): raise ValueError("incomplete_budget_grid")
        label = meta[tid]
        score = sum((curve[a] + curve[b]) * (b - a) / 2 for a, b in zip(grid, grid[1:])) / (grid[-1] - grid[0])
        groups[(method, label["source"], label["entity"])].append(score)
    return {key: float(np.mean(values)) for key, values in groups.items()}


def descriptive_cost(rows, labels, budget_grid):
    """Secondary frozen-cost coverage AUC; no extra primary hypotheses."""
    scores = entity_auc(rows, labels, budget_grid=budget_grid)
    methods = sorted({k[0] for k in scores})
    means = {method: {source: float(np.mean([v for (m, s, _), v in scores.items() if m == method and s == source]))
                      for source in ("H01", "H02", "H03", "H04") if any(m == method and s == source for m, s, _ in scores)} for method in methods}
    return {"source_means": means,
            "primary_source_equal_auc": {m: float(np.mean([v[s] for s in ("H01", "H02", "H03")])) for m, v in means.items() if all(s in v for s in ("H01", "H02", "H03"))},
            "budget_grid": list(budget_grid), "normalization": "trapezoidal_integral_divided_by_grid_span",
            "role": "secondary_descriptive_cost_budget", "H04_role": "descriptive_only"}


def compare(rows, labels, *, resamples=10_000, seed=101):
    if resamples < 1: raise ValueError("invalid_resamples")
    scores = entity_auc(rows, labels)
    methods = sorted({k[0] for k in scores})
    source_means = {method: {source: float(np.mean([v for (m, s, _), v in scores.items() if m == method and s == source]))
                             for source in ("H01", "H02", "H03", "H04") if any(m == method and s == source for m, s, _ in scores)} for method in methods}
    comparisons = []
    rng = np.random.default_rng(seed)
    for baseline in ("static", "EC2"):
        if "CAV-Plan" not in methods or baseline not in methods: continue
        if not all(any(m == "CAV-Plan" and s == source for m, s, _ in scores) for source in ("H01", "H02", "H03")): continue
        diffs = []
        for source in ("H01", "H02", "H03"):
            entities = sorted(e for m, s, e in scores if m == "CAV-Plan" and s == source)
            other = {e for m, s, e in scores if m == baseline and s == source}
            if not entities or set(entities) != other: raise ValueError("unpaired_or_missing_source_entities")
            diffs.append(np.asarray([scores["CAV-Plan", source, e] - scores[baseline, source, e] for e in entities]))
        effect = float(np.mean([a.mean() for a in diffs]))
        bootstrap = sum(a[rng.integers(0, len(a), (resamples, len(a)))].mean(axis=1) for a in diffs) / 3
        # Source equality weights survive unequal entity counts.
        null = sum((rng.choice((-1, 1), size=(resamples, len(a))) * a).mean(axis=1) for a in diffs) / 3
        p = (1 + int(np.sum(np.abs(null) >= abs(effect) - 1e-15))) / (resamples + 1)
        comparisons.append({"baseline": baseline, "effect": effect, "ci95": np.quantile(bootstrap, [.025, .975]).tolist(),
                            "p_raw": p, "entity_counts": [len(a) for a in diffs]})
    running = 0.0
    for rank, item in enumerate(sorted(comparisons, key=lambda x: x["p_raw"])):
        running = max(running, (len(comparisons) - rank) * item["p_raw"])
        item["p_holm"] = min(1.0, running)
    return {"source_means": source_means, "primary_source_equal_auc": {m: float(np.mean([v[s] for s in ("H01", "H02", "H03")])) for m, v in source_means.items() if all(s in v for s in ("H01", "H02", "H03"))},
            "comparisons": comparisons, "resamples": resamples, "seed": seed, "H04_role": "descriptive_only"}
