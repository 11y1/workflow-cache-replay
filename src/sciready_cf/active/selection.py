"""Fit costs and exhaustive branch-aware static selection, without test outcomes."""
from collections import Counter, defaultdict
from itertools import permutations
import json
import statistics
import time
import numpy as np
from .actions import Executor
from .certificate import make, verify
from .contracts import IDS, ROLES, compile_contract
from .io import read, write, tupled


def acquire_all(base, task, *, costs=None):
    model = compile_contract(task, costs=costs)
    executor = Executor(base, task, model)
    for role in task["initial"]: executor.execute(IDS[role], initial=True)
    for action in model.actions:
        if action.available and action.id not in executor.done and set(action.prerequisites) <= executor.done:
            executor.execute(action.id)
    states = model.initial
    for obs in executor.observations: states = model.observe(states, obs["action"], obs["outcome"])
    result = verify(base, task, make(task, executor.observations, model, states))
    if not result["valid"]: raise ValueError("selection_evidence_invalid:" + str(result))
    return model, executor.observations, result


def static_scores(model, observations, orders):
    """All permutations in parallel; O(2^A A W + A! A^2), O(A! A+2^A).

    Only 256 possible acquired-action masks are replayed, rather than opening
    files or running numeric checks for every one of the 40,320 orders.
    """
    outputs = {o["action"]: tupled(o["outcome"]) for o in observations}
    initial = sum(1 << int(o["action"][1:]) for o in observations if o["initial"])
    available_mask = sum(1 << int(a[1:]) for a in outputs)
    decisive = np.zeros(256, dtype=bool)
    enabled = np.zeros((256, 8), dtype=bool)
    for mask in range(256):
        if mask & ~available_mask or mask & initial != initial: continue
        done = tuple(f"a{i:02d}" for i in range(8) if mask & (1 << i))
        if any(not set(a.prerequisites) <= set(done) for a in model.actions if a.id in done): continue
        states = model.initial
        for action in done: states = model.observe(states, action, outputs[action])
        decisive[mask] = model.verdict(states) in ("accept", "reject")
        for action in model.enabled(states, done): enabled[mask, int(action.id[1:])] = True
    masks = np.full(len(orders), initial, dtype=np.int16)
    first = np.where(decisive[masks], 0, 99).astype(np.int16)
    cost = np.zeros(len(orders))
    row = np.arange(len(orders))
    action_cost = np.asarray([a.cost for a in model.actions])
    for step in range(1, 9):
        choices = enabled[masks[:, None], orders]
        live = (first == 99) & choices.any(axis=1)
        selected = orders[row, choices.argmax(axis=1)]
        cost[live] += action_cost[selected[live]]
        masks[live] |= np.left_shift(1, selected[live])
        first[live & decisive[masks]] = step
    auc = np.where(first == 0, 1.0, np.where(first < 99, (8.5 - first) / 8.0, 0.0))
    return auc, cost


def development_rows(labels, holdout_workflow=None, holdout_view=None):
    return [r for r in labels if r["split"] in ("fit", "select")
            and r["workflow"] != holdout_workflow and r["view"] != holdout_view]


def freeze(base, output, *, sample_fit_entities=2, holdout_workflow=None, holdout_view=None):
    start = time.perf_counter()
    tasks = {t["id"]: t for t in read(base / "public/tasks.json")}
    labels = read(base / "private/labels.json")
    if holdout_workflow is not None and holdout_workflow not in {r["workflow"] for r in labels}: raise ValueError("unknown_holdout_workflow")
    if holdout_view is not None and holdout_view not in {r["view"] for r in labels}: raise ValueError("unknown_holdout_view")
    labels = development_rows(labels, holdout_workflow, holdout_view)
    measurements = defaultdict(list)
    certificates = []
    fit_entities = {}
    for source in ("H01", "H02", "H03", "H04"):
        fit_entities[source] = sorted({r["entity"] for r in labels if r["split"] == "fit" and r["source"] == source})[:sample_fit_entities]
    cost_view = "sufficient" if holdout_view == "complementary_records_missing" else "complementary_records_missing"
    for label in labels:
        if label["split"] != "fit" or label["entity"] not in fit_entities[label["source"]] or label["view"] != cost_view: continue
        _, observations, check = acquire_all(base, tasks[label["task_id"]])
        for obs in observations: measurements[ROLES[int(obs["action"][1:])]].append(obs["wall_s"])
        certificates.append(check["wall_s"])
    costs = {role: max(1e-9, statistics.median(values)) for role, values in measurements.items()}
    selected = [r for r in labels if r["split"] == "select"]
    if not selected: raise ValueError("select_partition_empty")
    counts = Counter(r["source"] for r in selected)
    orders = np.array(list(permutations(range(8))), dtype=np.int8)
    auc, expected_cost = np.zeros(len(orders)), np.zeros(len(orders))
    groups = {}
    for label in selected:
        task = tasks[label["task_id"]]
        model, observations, _ = acquire_all(base, task)
        key = json.dumps([task["workflow"].endswith("NORM-CLIP"), task["revision_visible"], task["unavailable"],
                          [(o["action"], o["outcome"], o["initial"]) for o in observations]], sort_keys=True)
        if key not in groups:
            groups[key] = [compile_contract(task, costs=costs), observations, 0.0]
        if label["source"] in ("H01", "H02", "H03"):
            groups[key][2] += 1.0 / 3 / counts[label["source"]]
    for model, observations, weight in groups.values():
        score, spent = static_scores(model, observations, orders)
        auc += weight * score
        expected_cost += weight * spent
    best = min(range(len(orders)), key=lambda i: (-round(float(auc[i]), 12), float(expected_cost[i]), tuple(orders[i])))
    result = {"schema": "active-freeze-v1", "holdout_workflow": holdout_workflow, "holdout_view": holdout_view,
              "costs": costs, "cost_observations": {r: len(v) for r, v in measurements.items()},
              "fit_entities": fit_entities, "certificate_cost": statistics.median(certificates),
              "future_plan_cost": 0.0, "future_plan_cost_note": "measured separately by operation calibration before timing",
              "static_order": [ROLES[i] for i in orders[best]], "static_orders_examined": len(orders),
              "select_episodes": len(selected), "equivalent_response_groups": len(groups),
              "selection_objective": "H01-H03 source-equal coverage AUC; H04 descriptive",
              "select_static_auc": float(auc[best]), "select_expected_action_cost": float(expected_cost[best]),
              "main_prior": "uniform_semantic_states", "evaluate_outcomes_used": False,
              "wall_s": time.perf_counter() - start}
    fitted = {}
    for label in labels:
        if label["split"] != "fit": continue
        counts_for_workflow = fitted.setdefault(label["workflow"], {})
        key = str(tuple(label["actual_world"]))
        counts_for_workflow[key] = counts_for_workflow.get(key, 0) + 1
    result["fit_prior_sensitivity"] = fitted
    write(output, result)
    return result
