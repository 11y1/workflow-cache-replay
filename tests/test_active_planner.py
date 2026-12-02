"""Independent small-world enumerations and adversarial planner semantics."""
from itertools import product
import pytest
from sciready_cf.active.model import Action, Model
from sciready_cf.active.planner import Planner


def boolean_model(bits):
    worlds = tuple(product((0, 1), repeat=3))
    return Model(worlds, tuple(bool(bits >> i & 1) for i in range(8)),
                 tuple(Action(str(j), str(j), "check") for j in range(3)),
                 {str(j): tuple(w[j] for w in worlds) for j in range(3)})


def brute(model, states, done, budget):
    if len({model.labels[i] for i in states}) == 1: return 1.0
    if not budget: return 0.0
    best = 0.0
    for action in set(model.responses) - done:
        values = set(model.responses[action][i] for i in states)
        score = 0
        for value in values:
            sub = tuple(i for i in states if model.responses[action][i] == value)
            score += len(sub) / len(states) * brute(model, sub, done | {action}, budget - 1)
        best = max(best, score)
    return best


def test_all_256_boolean_functions_all_budgets():
    for bits in range(256):
        model = boolean_model(bits)
        planner = Planner(model)
        for budget in range(4):
            planner.choose(model.initial, (), budget=budget)
            actual = planner._budget(model.initial, (), float(budget), True)[0]
            assert actual == pytest.approx(brute(model, model.initial, set(), budget))


def test_zero_prior_world_still_blocks_certificate():
    model = Model(((0,), (1,)), (False, True), (Action("a", "test", "check"),), {"a": (0, 1)}, (1.0, 0.0))
    assert model.verdict(model.initial) == "defer"
    assert model.verdict(model.observe(model.initial, "a", 1)) == "accept"
    assert Planner(model).choose(model.initial, (), budget=1) == "a"
    assert model.verdict(()) == "conflict"


def test_dependencies_shared_cost_and_fallback():
    model = Model(((0,), (1,)), (False, True),
                  (Action("read", "read", "read", resources=("f",), cost=.1),
                   Action("check", "check", "check", ("read",), ("f",), cost=.2)),
                  {"read": (0, 0), "check": (False, True)}, resource_costs={"f": 2.0})
    assert [a.id for a in model.enabled(model.initial, ())] == ["read"]
    assert model.incremental_cost("check", ("read",)) == .2
    assert Planner(model).choose(model.initial, (), budget=1) is None
    assert Planner(model).choose(model.initial, (), budget=2) == "read"
    p = Planner(model, max_states=0)
    assert p.choose(model.initial, (), budget=2) == "read"
    assert p.fallback
    assert Planner(model).choose(model.initial, (), mode="economic", rerun=.01) == "rerun"


def test_compression_preserves_mass_and_members():
    m = Model(((0,), (1,), (2,)), (False, False, True), (Action("x", "x", "read"),), {"x": (0, 0, 1)}, (.2, .3, .5))
    c = m.compressed()
    assert c.weights == (.5, .5)
    assert c.members == ((0, 1), (2,))
    assert c.verdict(c.initial) == "defer"


def test_invalid_models_fail_clearly():
    with pytest.raises(ValueError, match="cyclic"):
        Model(((0,),), (True,), (Action("x", "x", "read", ("y",)), Action("y", "y", "read", ("x",))), {"x": (0,), "y": (0,)})
    from sciready_cf.active.planner import greedy
    model = boolean_model(123)
    with pytest.raises(ValueError, match="unknown_method"): greedy(model, model.initial, (), "typo")


def test_economic_selector_and_actual_cost_expectation():
    worlds = tuple(product((0, 1), repeat=3))
    model = Model(worlds, tuple(bool(w[1] if w[0] == 0 else w[2]) for w in worlds),
                  tuple(Action(str(i), str(i), "check", cost=c) for i, c in enumerate((1, 2, 3, 4))),
                  {**{str(i): tuple(w[i] for w in worlds) for i in range(3)}, "3": worlds})
    for rerun, expected in ((.1, .1), (2, 2), (8, 7.5), (20, 13.5)):
        costs = []
        for actual in range(8):
            planner, states, done, paid = Planner(model), model.initial, set(), 0.0
            while True:
                verdict = model.verdict(states)
                if verdict == "accept":
                    assert model.labels[actual]
                    break
                if verdict == "reject": paid += rerun; break
                action = planner.choose(states, done, mode="economic", rerun=rerun)
                if action == "rerun": paid += rerun; break
                paid += model.incremental_cost(action, done)
                states = model.observe(states, action, model.responses[action][actual]); done.add(action)
            costs.append(paid)
        assert sum(costs)/8 == pytest.approx(expected)


def test_fieldwise_counterfactual_does_not_change_physical_actions():
    model = Model(((0,), (1,)), (False, True), (Action("a", "a", "read", cost=2, field_count=5),), {"a": (0, 1)})
    assert model.incremental_cost("a", ()) == 2
    assert model.incremental_cost("a", (), fieldwise=True) == 10


def test_episode_cache_release():
    planner = Planner(boolean_model(123))
    planner.choose(planner.model.initial, (), budget=3)
    planner.close()
    assert planner._budget is None and planner._branches is None
    with pytest.raises(RuntimeError, match="closed"): planner.choose(planner.model.initial, ())
