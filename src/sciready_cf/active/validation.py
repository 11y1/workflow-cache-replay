"""Private data acceptance and E1 exhaustive realised-evidence analysis."""
from collections import Counter
from itertools import combinations
import time
from .actions import Executor
from .contracts import IDS, compile_contract
from .io import read, write, tupled
from .runner import run_episode


def realised_bound(model, observations, initial=()):
    """Ex-post minimum feasible certificate, not an adaptive policy bound."""
    outcomes = {o["action"]: tupled(o["outcome"]) for o in observations}
    initial = set(initial)
    available = sorted(set(outcomes) - initial)
    best = best_cost = None
    visited = certified = 0
    for count in range(len(available) + 1):
        for choice in combinations(available, count):
            done = set(initial) | set(choice)
            if any(not set(a.prerequisites) <= done for a in model.actions if a.id in done): continue
            states = model.initial
            for action in sorted(done): states = model.observe(states, action, outcomes[action])
            visited += 1
            if model.verdict(states) in ("accept", "reject"):
                certified += 1
                if best is None: best = count
                acquired = [a for a in model.actions if a.id in done]
                old_resources = {r for a in model.actions if a.id in initial for r in a.resources}
                new_resources = {r for a in acquired for r in a.resources} - old_resources
                cost = sum(a.cost for a in acquired if a.id not in initial) + sum(model.resource_costs.get(r, 0.0) for r in new_resources)
                best_cost = cost if best_cost is None else min(cost, best_cost)
    return {"minimum_additional_groups": best, "minimum_additional_cost": best_cost,
            "feasible_observation_sets": visited, "certified_sets": certified}


def validate_dataset(base, *, methods=("CAV-Plan", "EC2", "full_audit"), limit=None, output=None):
    start = time.perf_counter()
    tasks = read(base / "public/tasks.json")
    labels = {r["task_id"]: r for r in read(base / "private/labels.json")}
    if limit is not None: tasks = tasks[:limit]
    errors, outcomes, worlds = [], Counter(), Counter()
    records = []
    for index, task in enumerate(tasks):
        truth = labels[task["id"]]["truth"]
        expected_world = tuple(labels[task["id"]]["actual_world"])
        model = compile_contract(task, compress=False)
        if expected_world not in model.worlds:
            errors.append({"task_id": task["id"], "error": "actual_world_absent"})
            continue
        actual_index = model.worlds.index(expected_world)
        worlds[len(model.worlds)] += 1
        for method in methods:
            result = run_episode(base, task, method=method)
            for obs in result["certificate"]["observations"]:
                if model.responses[obs["action"]][actual_index] != tupled(obs["outcome"]):
                    errors.append({"task_id": task["id"], "method": method, "error": "actual_state_eliminated", "action": obs["action"]})
            if result["error"] or not result["verification"]["valid"]:
                errors.append({"task_id": task["id"], "method": method, "error": result["error"] or result["verification"]})
            if result["decision"] in ("accept", "reject") and (result["decision"] == "accept") != truth:
                errors.append({"task_id": task["id"], "method": method, "error": "unsafe_determination"})
            outcomes[method + ":" + result["decision"]] += 1
            records.append({k: v for k, v in result.items() if k != "certificate"})
        if (index + 1) % 96 == 0: print({"validated_tasks": index + 1, "errors": len(errors)}, flush=True)
    report = {"tasks": len(tasks), "traces": len(records), "errors": errors, "outcomes": dict(outcomes),
              "world_counts": dict(worlds), "wall_s": time.perf_counter() - start, "passed": not errors}
    if output:
        write(output, report)
        write(output.with_name(output.stem + "-traces.json"), records)
    return report
