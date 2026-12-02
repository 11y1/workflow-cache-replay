"""Finite public semantics. This module cannot read artifacts or private labels."""
from dataclasses import dataclass, field
import math
from typing import Hashable


@dataclass(frozen=True)
class Action:
    id: str
    role: str
    kind: str
    prerequisites: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    cost: float = 1.0
    available: bool = True
    branch: int | None = None
    field_count: int = 1


@dataclass
class Model:
    worlds: tuple[tuple, ...]
    labels: tuple[bool, ...]
    actions: tuple[Action, ...]
    responses: dict[str, tuple[Hashable, ...]]
    weights: tuple[float, ...] = ()
    resource_costs: dict[str, float] = field(default_factory=dict)
    members: tuple[tuple[int, ...], ...] = ()
    binding_action: str | None = None

    def __post_init__(self):
        n = len(self.worlds)
        if not n or n > 4096 or len(self.actions) > 8:
            raise ValueError("finite_model_limit")
        if len(self.labels) != n or any(type(v) is not bool for v in self.labels):
            raise ValueError("invalid_labels")
        ids = {a.id for a in self.actions}
        self._action_by_id = {a.id: a for a in self.actions}
        if len(ids) != len(self.actions) or set(self.responses) != ids:
            raise ValueError("action_response_mismatch")
        for a in self.actions:
            if not set(a.prerequisites) <= ids or a.id in a.prerequisites:
                raise ValueError("invalid_prerequisite")
            if not math.isfinite(a.cost) or a.cost < 0:
                raise ValueError("invalid_action_cost")
            if type(a.field_count) is not int or a.field_count < 1:
                raise ValueError("invalid_field_count")
            if len(self.responses[a.id]) != n:
                raise ValueError("invalid_response_count")
            for z in self.responses[a.id]:
                hash(z)
        # A cyclic dependency cannot silently become a permanently unavailable test.
        visited = set()
        while len(visited) < len(ids):
            new = {a.id for a in self.actions if set(a.prerequisites) <= visited} - visited
            if not new:
                raise ValueError("cyclic_prerequisites")
            visited |= new
        if not self.weights:
            self.weights = (1.0 / n,) * n
        if len(self.weights) != n or any(not math.isfinite(v) or v < 0 for v in self.weights) or sum(self.weights) <= 0:
            raise ValueError("invalid_prior")
        if any(not math.isfinite(c) or c < 0 for c in self.resource_costs.values()):
            raise ValueError("invalid_resource_cost")
        if not self.members:
            self.members = tuple((i,) for i in range(n))

    @property
    def initial(self):
        return tuple(range(len(self.worlds)))

    def verdict(self, states):
        if not states:
            return "conflict"
        labels = {self.labels[i] for i in states}
        return "accept" if labels == {True} else "reject" if labels == {False} else "defer"

    def observe(self, states, action, outcome):
        return tuple(i for i in states if self.responses[action][i] == outcome)

    def branches(self, states, action):
        groups = {}
        for i in states:
            groups.setdefault(self.responses[action][i], []).append(i)
        total = sum(self.weights[i] for i in states)
        # An observation can have zero fitted mass. Semantics are never pruned.
        return [(z, tuple(ids), sum(self.weights[i] for i in ids) / total if total else len(ids) / len(states))
                for z, ids in groups.items()]

    def enabled(self, states, done, *, ignore_prerequisites=False):
        if self.verdict(states) != "defer":
            return ()
        candidates = [a for a in self.actions if a.available and a.id not in done]
        # Once the run revision is observed, other revisions do not affect F.
        if self.binding_action in done:
            revisions = {self.worlds[i][0] for i in states}
            candidates = [a for a in candidates if a.branch is None or a.branch in revisions]
        # Drop only uninformative leaves. Keep reads needed by informative checks.
        useful = {a.id for a in candidates if len({self.responses[a.id][i] for i in states}) > 1}
        while True:
            expanded = useful | {p for a in candidates if a.id in useful for p in a.prerequisites if p not in done}
            if expanded == useful:
                break
            useful = expanded
        return tuple(a for a in candidates if a.id in useful and
                     (ignore_prerequisites or set(a.prerequisites) <= set(done)))

    def incremental_cost(self, action, done, *, fieldwise=False):
        a = self._action_by_id[action]
        cached = set() if fieldwise else {r for x in self.actions if x.id in done for r in x.resources}
        return a.cost * (a.field_count if fieldwise else 1) + sum(self.resource_costs.get(r, 0.0) for r in set(a.resources) - cached)

    def compressed(self):
        """Merge ONLY equal labels and every response; dependencies are action-public."""
        groups = {}
        for i in self.initial:
            key = (self.labels[i], tuple(self.responses[a.id][i] for a in self.actions),
                   self.worlds[i][0] if self.binding_action else None)
            groups.setdefault(key, []).append(i)
        ids = [g[0] for g in groups.values()]
        return Model(tuple(self.worlds[i] for i in ids), tuple(self.labels[i] for i in ids), self.actions,
                     {a.id: tuple(self.responses[a.id][i] for i in ids) for a in self.actions},
                     tuple(sum(self.weights[i] for i in g) for g in groups.values()), dict(self.resource_costs),
                     tuple(tuple(j for i in g for j in self.members[i]) for g in groups.values()), self.binding_action)
