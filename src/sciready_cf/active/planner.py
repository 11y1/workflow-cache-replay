"""Exact bounded planning and baselines using only the public finite model."""
from functools import lru_cache
import math
import random
import time
from .costs import certificate_value, validate_certificate_cost

METHODS = ("no_new_action", "full_audit", "uniform_random", "cheapest_first", "static",
           "world_entropy", "verdict_entropy", "EC2", "legacy_one_step_CAA", "CAV-Plan")


def entropy(values):
    return -sum(p * math.log2(p) for p in values if p > 0)


def greedy(model, states, done, method="EC2", *, order=(), rng=None, fieldwise=False,
           ignore_prerequisites=False, budget=None, unit=True):
    if method not in METHODS: raise ValueError("unknown_method")
    actions = model.enabled(states, done, ignore_prerequisites=ignore_prerequisites)
    if budget is not None:
        actions = tuple(a for a in actions if (1.0 if unit else model.incremental_cost(a.id, done, fieldwise=fieldwise)) <= budget + 1e-12)
    if not actions or method == "no_new_action":
        return None
    if method == "uniform_random":
        return (rng or random.Random(101)).choice(actions).id
    if method == "full_audit":
        # Fixed public schema order, with the same feasibility and stopping
        # rules as all policies. The select-optimized order belongs to static.
        return min(actions, key=lambda a: a.id).id
    if method == "static":
        ranks = {role: i for i, role in enumerate(order)}
        return min(actions, key=lambda a: (ranks.get(a.role, len(ranks)), a.id)).id
    total = sum(model.weights[i] for i in states)
    weights = {i: model.weights[i] / total if total else 1 / len(states) for i in states}
    p = sum(weights[i] for i in states if model.labels[i])
    edges = p * (1 - p)
    scores = []
    for a in actions:
        branches = model.branches(states, a.id)
        cost = max(model.incremental_cost(a.id, done, fieldwise=fieldwise), 1e-15)
        world_gain = entropy([prob for _, _, prob in branches])
        conditional = 0.0
        residual_edges = 0.0
        for _, sub, prob in branches:
            positive = sum(weights[i] for i in sub if model.labels[i])
            negative = sum(weights[i] for i in sub if not model.labels[i])
            conditional += prob * entropy([positive / prob, negative / prob]) if prob else 0
            # Expected uncut cross-class edge mass (EC2), with global prior weights.
            residual_edges += prob * positive * negative
        verdict_gain = max(0.0, entropy([p, 1 - p]) - conditional)
        edge_gain = max(0.0, edges - residual_edges)
        if method == "cheapest_first": score = (-cost,)
        elif method == "world_entropy": score = (world_gain / cost,)
        elif method == "verdict_entropy": score = (verdict_gain / cost,)
        elif method == "legacy_one_step_CAA": score = (verdict_gain / cost, edge_gain / cost)
        else: score = (edge_gain / cost,)
        scores.append((score, a.id))
    return sorted(scores, key=lambda x: (tuple(-v for v in x[0]), x[1]))[0][1]


class PlanningLimit(RuntimeError):
    pass


class Planner:
    """One instance per episode: the 30 s and 250k-state limits are cumulative."""
    def __init__(self, model, *, timeout=30.0, max_states=250_000,
                 fieldwise=False, ignore_prerequisites=False):
        self.model = model
        self.timeout = timeout
        self.max_states = max_states
        self.fieldwise = fieldwise
        self.ignore_prerequisites = ignore_prerequisites
        self.seconds = 0.0
        self.state_count = 0
        self.fallback = False
        self.closed = False
        self._deadline = 0.0
        self._budget = lru_cache(None)(self._budget_impl)
        self._economic = lru_cache(None)(self._economic_impl)
        # Different acquired-read sets often induce the same compatible worlds.
        # Reuse outcome partitions rather than scan W for each Bellman edge.
        self._branches = lru_cache(maxsize=32768)(model.branches)

    def close(self):
        """Release per-episode memo tables and break bound-method cache cycles."""
        if self.closed: return
        self._budget.cache_clear()
        self._economic.cache_clear()
        self._branches.cache_clear()
        self._budget = self._economic = self._branches = None
        self.closed = True

    def _guard(self):
        self.state_count += 1
        if self.state_count > self.max_states or time.perf_counter() > self._deadline:
            raise PlanningLimit("planner_limit")

    def _actions(self, states, done):
        return self.model.enabled(states, done, ignore_prerequisites=self.ignore_prerequisites)

    def _cost(self, action, done):
        return self.model.incremental_cost(action, done, fieldwise=self.fieldwise)

    def _budget_impl(self, states, done, budget, unit):
        self._guard()
        verdict = self.model.verdict(states)
        if verdict != "defer":
            return (float(verdict in ("accept", "reject")), 0.0, None)
        best = (0.0, 0.0, None)
        for a in self._actions(states, done):
            c = self._cost(a.id, done)
            charge = 1.0 if unit else c
            if charge > budget + 1e-12: continue
            nxt = tuple(sorted((*done, a.id)))
            values = [(p, self._budget(sub, nxt, round(budget - charge, 12), unit))
                      for _, sub, p in self._branches(states, a.id)]
            candidate = (sum(p * v[0] for p, v in values), c + sum(p * v[1] for p, v in values), a.id)
            if (-candidate[0], candidate[1], a.id) < (-best[0], best[1], best[2] or "~"):
                best = candidate
        return best

    def _economic_impl(self, states, done, rerun, reuse, certificate, future_plan, method, order):
        self._guard()
        v = self.model.verdict(states)
        if v == "accept":
            certify = certificate_value(certificate, done)
            return (min(rerun, reuse + certify), None if reuse + certify < rerun else "rerun")
        if v in ("reject", "conflict"):
            return (rerun + (certificate_value(certificate, done) if v == "reject" else 0), "rerun")
        best = (rerun, "rerun")
        actions = self._actions(states, done)
        if method != "CAV-Plan":
            chosen = greedy(self.model, states, done, method, order=order, fieldwise=self.fieldwise)
            actions = tuple(a for a in actions if a.id == chosen)
        for a in actions:
            nxt = tuple(sorted((*done, a.id)))
            expected = self._cost(a.id, done) + future_plan
            expected += sum(p * self._economic(sub, nxt, rerun, reuse, certificate, future_plan, method, order)[0]
                            for _, sub, p in self._branches(states, a.id))
            if (expected, a.id) < best:
                best = (expected, a.id)
        return best

    def choose(self, states, done, *, budget=8, unit=True, mode="budget", rerun=1.0,
               reuse=0.0, certificate=0.0, future_plan=0.0, method="CAV-Plan", order=()):
        if self.closed: raise RuntimeError("planner_closed")
        if mode not in ("budget", "economic") or not math.isfinite(budget) or budget < 0:
            raise ValueError("invalid_planning_mode_or_budget")
        if any(not math.isfinite(c) or c < 0 for c in (rerun, reuse, future_plan)):
            raise ValueError("invalid_terminal_cost")
        validate_certificate_cost(certificate)
        start = time.perf_counter()
        self._deadline = start + max(0.0, self.timeout - self.seconds)
        try:
            if self.fallback: raise PlanningLimit()
            if mode == "economic":
                return self._economic(tuple(states), tuple(sorted(done)), rerun, reuse, certificate, future_plan, method, tuple(order))[1]
            return self._budget(tuple(states), tuple(sorted(done)), float(budget), unit)[2]
        except PlanningLimit:
            self.fallback = True
            self._budget.cache_clear()
            self._economic.cache_clear()
            self._branches.cache_clear()
            selected = greedy(self.model, states, done, "EC2", fieldwise=self.fieldwise,
                              budget=budget if mode == "budget" else None, unit=unit)
            if selected and mode == "economic" and self._cost(selected, done) + future_plan >= rerun:
                return "rerun"
            if selected and mode == "budget" and (1 if unit else self._cost(selected, done)) > budget:
                return None
            return selected
        finally:
            self.seconds += time.perf_counter() - start
