"""Common acquisition loop for all policies; costs include certificate replay."""
import random
import time
from .actions import Executor
from .certificate import make, verify
from .contracts import IDS, compile_contract
from .planner import METHODS, Planner, greedy
from .reachability import BudgetReachability


def run_episode(base, task, *, method="CAV-Plan", budget=8, costs=None, prior=None,
                mode="budget", rerun=1.0, reuse=0.0, certificate_cost=0.0,
                future_plan=0.0, order=(), seed=101, compress=True, unit=True,
                fieldwise=False, ignore_prerequisites=False, timeout=30, max_states=250_000,
                stop_unresolvable=False):
    if method not in METHODS: raise ValueError("unknown_method")
    if budget < 0: raise ValueError("negative_budget")
    start, cpu = time.perf_counter(), time.process_time()
    compilation_start = time.perf_counter()
    model = compile_contract(task, costs=costs, prior=prior, compress=compress)
    compilation_s = time.perf_counter() - compilation_start
    executor = Executor(base, task, model)
    planner = Planner(model, timeout=timeout, max_states=max_states, fieldwise=fieldwise, ignore_prerequisites=ignore_prerequisites)
    reachability = BudgetReachability(model, unit) if stop_unresolvable else None
    states, remaining, error = model.initial, float(budget), None
    reason = "budget_exhausted"
    rng = random.Random(seed)
    try:
        for role in task["initial"]:
            outcome = executor.execute(IDS[role], initial=True)
            states = model.observe(states, IDS[role], outcome)
        while model.verdict(states) == "defer":
            if mode == 'budget' and reachability is not None:
                t = time.perf_counter()
                possible = reachability.possible(states, executor.done, remaining)
                planner.seconds += time.perf_counter() - t
                if not possible:
                    reason = 'no_determinate_branch_within_budget'
                    break
            if mode == "economic":
                action = planner.choose(states, executor.done, mode=mode, rerun=rerun, reuse=reuse,
                                        certificate=certificate_cost, future_plan=future_plan, method=method, order=order)
            elif method == "CAV-Plan":
                action = planner.choose(states, executor.done, budget=remaining, unit=unit)
            else:
                selection_start = time.perf_counter()
                try:
                    action = greedy(model, states, executor.done, method, order=order, rng=rng,
                                    fieldwise=fieldwise, ignore_prerequisites=ignore_prerequisites,
                                    budget=remaining if not unit else None, unit=unit)
                finally:
                    planner.seconds += time.perf_counter() - selection_start
            if action == "rerun":
                reason = "economic_rerun"
                break
            if action is None:
                reason = "no_new_action" if method == "no_new_action" else "no_feasible_action_or_no_budget_gain"
                break
            charge = 1 if unit else model.incremental_cost(action, executor.done, fieldwise=fieldwise)
            if mode == "budget" and charge > remaining + 1e-12: break
            outcome = executor.execute(action)
            states = model.observe(states, action, outcome)
            remaining = round(remaining - charge, 12)
        decision = model.verdict(states)
        if decision != "defer": reason = "certified" if decision != "conflict" else "record_conflict"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, ArithmeticError) as exc:
        error = f"{type(exc).__name__}:{exc}"
        decision, reason = "defer", "execution_error"
    cert = make(task, executor.observations, model, states)
    validation = verify(base, task, cert)
    if not validation["valid"]:
        decision, reason = "defer", "certificate_failed"
    if error:
        # An interrupted acquisition cannot be promoted by a partial certificate.
        decision = "defer"
    planner.close()
    if reachability is not None:
        reachability.close()
    return {"task_id": task["id"], "method": method, "seed": seed, "budget": budget, "mode": mode, "decision": decision,
            "reason": reason, "error": error, "certificate": cert, "verification": validation,
            "new_actions": sum(not o["initial"] for o in executor.observations), "remaining_budget": remaining,
            "timing": {"compile_s": compilation_s, "plan_s": planner.seconds, "read_s": executor.read_seconds,
                       "check_s": executor.check_seconds, "certificate_s": validation["wall_s"],
                       "total_s": time.perf_counter() - start, "cpu_s": time.process_time() - cpu},
            "bytes_read": executor.bytes_read + validation["bytes_read"], "planner_fallback": planner.fallback,
            "planner_states": planner.state_count, "abstract_worlds": len(model.worlds)}
