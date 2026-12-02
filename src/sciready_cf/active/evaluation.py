"""Stream E1/E2 records to disk and retain every failed/deferred episode."""
from collections import Counter
import json
import math
import random
import time
from .contracts import ROLES
from .io import read, write
from .runner import run_episode
from .planner import METHODS
from .selection import acquire_all
from .validation import realised_bound
from .statistics import compare, descriptive_cost


RANDOM_SEEDS = (101, 202, 303, 404, 505)


def cost_budget_grid(costs):
    """Nine predeclared levels, using fit costs only and no observed outcome."""
    values = [float(costs[role]) for role in ROLES]
    if any(not math.isfinite(v) or v <= 0 for v in values): raise ValueError("invalid_frozen_cost")
    maximum = sum(values)
    return tuple(maximum * index / 8 for index in range(9))


def execution_schedule(task_id, methods, budget_indices, *, schedule_seed=101):
    jobs = [(method, seed, index) for method in methods
            for seed in (RANDOM_SEEDS if method == "uniform_random" else (101,)) for index in budget_indices]
    # Independent from each policy's RNG; reproducible across Python processes.
    random.Random(f"active-e2:{schedule_seed}:{task_id}").shuffle(jobs)
    return jobs


def evaluate(base, freeze_path, output, *, partition="evaluate", methods=("CAV-Plan", "static", "EC2"),
             budgets=tuple(range(9)), limit=None, ablation=None, holdout_only=False,
             cost_budget=False, schedule_seed=101):
    if partition not in ("fit", "select", "evaluate"): raise ValueError("unknown_partition")
    if not methods or len(set(methods)) != len(methods) or any(method not in METHODS for method in methods):
        raise ValueError("unknown_or_duplicate_methods")
    if not budgets or len(set(budgets)) != len(budgets) or any(type(b) is not int or b not in range(9) for b in budgets):
        raise ValueError("invalid_or_duplicate_budget_indices")
    policy = read(freeze_path)
    grid = cost_budget_grid(policy["costs"]) if cost_budget else tuple(range(9))
    budget_unit = "fit_frozen_seconds" if cost_budget else "action_groups"
    labels = [r for r in read(base / "private/labels.json") if r["split"] == partition]
    if holdout_only:
        if not policy.get("holdout_workflow") and not policy.get("holdout_view"): raise ValueError("no_frozen_holdout")
        labels = [r for r in labels if r["workflow"] == policy.get("holdout_workflow") or r["view"] == policy.get("holdout_view")]
    if not labels: raise ValueError("empty_evaluation_partition")
    if limit is not None: labels = labels[:limit]
    lookup = {t["id"]: t for t in read(base / "public/tasks.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists(): raise FileExistsError("Choose a fresh result path; completed traces are not overwritten")
    start, counts, summary_rows = time.perf_counter(), Counter({"unsafe_determinations": 0, "execution_errors": 0,
                                                              "invalid_certificates": 0, "planner_fallbacks": 0}), []
    reasons, errors = Counter(), Counter()
    with output.open("w", encoding="utf-8") as stream:
        for task_index, label in enumerate(labels, 1):
            task = lookup[label["task_id"]]
            for execution_index, (method, seed, budget_index) in enumerate(execution_schedule(task["id"], methods, budgets, schedule_seed=schedule_seed)):
                prior = policy.get("fit_prior_sensitivity", {}).get(task["workflow"]) if ablation == "fit_prior" else None
                result = run_episode(base, task, method="legacy_one_step_CAA" if ablation == "one_step" and method == "CAV-Plan" else method,
                                     budget=grid[budget_index], costs=policy["costs"], order=policy["static_order"], prior=prior, seed=seed,
                                     compress=ablation != "no_compression", fieldwise=ablation == "fieldwise_cost",
                                     ignore_prerequisites=ablation == "no_prerequisites", unit=not cost_budget)
                result["method"] = method
                result.update(partition=partition, ablation=ablation, budget_index=budget_index,
                              budget_unit=budget_unit, execution_index=execution_index,
                              spent_frozen_cost=sum(policy["costs"][ROLES[int(o["action"][1:])]] for o in result["certificate"]["observations"] if not o["initial"]),
                              unsafe_determination=result["decision"] in ("accept", "reject") and (result["decision"] == "accept") != label["truth"])
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                counts[result["decision"]] += 1
                counts["unsafe_determinations"] += int(result["unsafe_determination"])
                counts["execution_errors"] += int(bool(result["error"]))
                counts["invalid_certificates"] += int(not result["verification"]["valid"])
                counts["planner_fallbacks"] += int(result["planner_fallback"])
                reasons[result["reason"]] += 1
                if result["error"]: errors[result["error"]] += 1
                compact = {k: result[k] for k in ("task_id", "method", "seed", "budget", "decision", "error", "unsafe_determination")}
                compact["verification"] = {"valid": result["verification"]["valid"]}
                summary_rows.append(compact)
            stream.flush()
            if task_index % 32 == 0 or task_index == len(labels):
                print(json.dumps({"completed_episodes": task_index, "total_episodes": len(labels),
                                  "traces": len(summary_rows), "counts": dict(counts),
                                  "elapsed_s": time.perf_counter() - start}), flush=True)
    result = {"partition": partition, "episodes": len(labels), "traces": len(summary_rows), "counts": dict(counts), "wall_s": time.perf_counter() - start,
              "complete_partition": limit is None, "holdout_only": holdout_only,
              "formal_full_cohort": limit is None and partition == "evaluate" and not read(base / "manifest.json")["pilot"], "ablation": ablation,
              "cost_budget": cost_budget, "budget_unit": budget_unit, "budget_grid": [grid[b] for b in sorted(budgets)],
              "frozen_costs": policy["costs"], "reasons": dict(reasons), "errors": dict(errors),
              "run_parameters": {"methods": list(methods), "random_seeds": list(RANDOM_SEEDS), "deterministic_seed": 101,
                                 "budget_indices": list(budgets), "freeze_file": str(freeze_path), "static_order": policy["static_order"],
                                 "prior": "fit_prior_sensitivity" if ablation == "fit_prior" else "uniform_semantic_states",
                                 "schedule_seed": schedule_seed, "schedule": "per_task_seeded_shuffle_of_all_method_seed_budget_combinations",
                                 "cache_conditions": "fresh_executor_and_verifier_per_trace; OS_page_cache_not_cleared",
                                 "planning_limits": {"seconds": 30, "cached_states": 250000, "fallback": "EC2"}}}
    if limit is None and set(budgets) == set(range(9)):
        if cost_budget: result["cost_statistics"] = descriptive_cost(summary_rows, labels, grid)
        else: result["statistics"] = compare(summary_rows, labels)
    write(output.with_suffix(".summary.json"), result)
    return result


def evidence_analysis(base, output, *, partition="evaluate", limit=None, freeze_path=None):
    if partition not in ("fit", "select", "evaluate"): raise ValueError("unknown_partition")
    costs = read(freeze_path)["costs"] if freeze_path is not None else None
    tasks = {t["id"]: t for t in read(base / "public/tasks.json")}
    labels = [r for r in read(base / "private/labels.json") if r["split"] == partition]
    if limit is not None: labels = labels[:limit]
    rows = []
    for label in labels:
        task = tasks[label["task_id"]]
        model, observations, check = acquire_all(base, task, costs=costs)
        initial = [o["action"] for o in observations if o["initial"]]
        bound = realised_bound(model, observations, initial)
        states = model.initial
        for obs in observations:
            if obs["initial"]: states = model.observe(states, obs["action"], obs["outcome"])
        positive_mass = sum(model.weights[i] for i in states if model.labels[i])
        total_mass = sum(model.weights[i] for i in states)
        majority = positive_mass > total_mass / 2
        rows.append({"task_id": task["id"], "source": label["source"], "entity": label["entity"], "view": label["view"],
                     "truth": label["truth"], "initial_decision": model.verdict(states), "full_available_decision": check["decision"],
                     "offline_uncertified_majority_wrong": majority != label["truth"], **bound})
    result = {"partition": partition, "rows": rows, "complete_partition": limit is None,
              "formal_full_cohort": limit is None and partition == "evaluate" and not read(base / "manifest.json")["pilot"],
              "uncertified_majority_diagnostic": "offline only; never authorizes reuse",
              "bound_type": "ex_post_minimum_feasible_realised_certificate; not an adaptive policy",
              "minimum_cost_unit": "fit_frozen_seconds" if costs is not None else "action_groups",
              "frozen_costs": costs, "freeze_file": str(freeze_path) if freeze_path is not None else None}
    write(output, result)
    return {"episodes": len(rows), "recoverable": sum(r["full_available_decision"] != "defer" for r in rows), "output": str(output)}
