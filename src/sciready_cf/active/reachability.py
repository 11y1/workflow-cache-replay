"""Minimum feasible acquisition charge to any determinate semantic branch."""
from functools import lru_cache
from math import inf


class BudgetReachability:
    def __init__(self, model, unit=True):
        self.model, self.unit = model, unit
        self.minimum = lru_cache(None)(self._minimum)

    def _minimum(self, states, done):
        if self.model.verdict(states) in ('accept', 'reject'):
            return 0.0
        best = inf
        for action in self.model.enabled(states, done):
            charge = 1.0 if self.unit else self.model.incremental_cost(action.id, done)
            acquired = tuple(sorted((*done, action.id)))
            for _, branch, _ in self.model.branches(states, action.id):
                best = min(best, charge + self.minimum(branch, acquired))
        return best

    def possible(self, states, done, budget):
        return self.minimum(tuple(states), tuple(sorted(done))) <= budget + 1e-12

    def close(self):
        self.minimum.cache_clear()
        self.minimum = None
