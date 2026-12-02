"""Compare the vectorized fixed-order selector with scalar public-world replay."""
from itertools import permutations, product

import numpy as np
import pytest

from sciready_cf.active.model import Action, Model
from sciready_cf.active.static_selection import select_budget_order


def scalar(model, order, budgets, unit=False, initial_states=None, initial_done=()):
    states = model.initial if initial_states is None else tuple(initial_states)
    mass = sum(model.weights[w] for w in states)
    curve = []
    for budget in budgets:
        value = 0.0
        for world in states:
            remaining, compatible, done = budget, states, tuple(initial_done)
            while model.verdict(compatible) == 'defer':
                affordable = [a for a in model.enabled(compatible, done)
                              if (1 if unit else model.incremental_cost(a.id, done)) <= remaining + 1e-12]
                if not affordable:
                    break
                chosen = min(affordable, key=lambda a: (order.index(a.role), a.id))
                remaining = round(remaining - (1 if unit else model.incremental_cost(chosen.id, done)), 12)
                compatible = model.observe(compatible, chosen.id, model.responses[chosen.id][world])
                done = (*done, chosen.id)
            weight = model.weights[world] / mass if mass else 1 / len(states)
            value += weight * (model.verdict(compatible) in ('accept', 'reject'))
        curve.append(value)
    area = sum((curve[i] + curve[i + 1]) / 2 * (budgets[i + 1] - budgets[i])
               for i in range(len(budgets) - 1)) / (budgets[-1] - budgets[0])
    return area, curve


@pytest.mark.parametrize('bits', [1, 23, 57, 126, 128, 150, 231, 254])
@pytest.mark.parametrize('unit', [False, True])
def test_all_orders_against_independent_world_replay(bits, unit):
    worlds = tuple(product((0, 1), repeat=3))
    model = Model(worlds, tuple(bool(bits >> i & 1) for i in range(8)),
                  tuple(Action(str(j), str(j), 'check', cost=c) for j, c in enumerate((.1, .7, 1.1))),
                  {str(j): tuple(w[j] for w in worlds) for j in range(3)},
                  (.1, .2, .05, .15, .1, .1, .2, .1))
    grid = [0, 1, 2, 3] if unit else [0, .1, .5, .7, .8, 1.2, 1.9]
    selected = select_budget_order(model, grid, unit=unit)
    expected = [scalar(model, order, grid, unit)[0] for order in permutations(('0', '1', '2'))]
    assert selected['expected_auc'] == pytest.approx(max(expected))
    _, curve = scalar(model, selected['order'], grid, unit)
    assert selected['expected_coverage'] == pytest.approx(curve)


def test_skips_unaffordable_action_and_charges_shared_resource_once():
    model = Model(((0, 0), (0, 1), (1, 0), (1, 1)), (False, False, False, True),
                  (Action('r', 'read', 'read', cost=.05, resources=('f',)),
                   Action('a', 'a', 'check', ('r',), ('f',), cost=.1),
                   Action('b', 'b', 'check', cost=.6)),
                  {'r': ('loaded',) * 4, 'a': (0, 0, 1, 1), 'b': (0, 1, 0, 1)},
                  resource_costs={'f': .2})
    grid = [0, .1, .25, .35, .6, .85, .95]
    result = select_budget_order(model, grid, unit=False)
    expected = [scalar(model, order, grid)[0] for order in permutations(('read', 'a', 'b'))]
    assert result['expected_auc'] == pytest.approx(max(expected))
    assert result['expected_coverage'][-1] == pytest.approx(1)
    # Already acquired data consumes no new budget; zero-mass compatible worlds remain semantic possibilities.
    model.weights = (0, 0, 0, 1)
    result = select_budget_order(model, grid, unit=False, initial_done=('r',))
    _, curve = scalar(model, result['order'], grid, initial_done=('r',))
    assert result['expected_coverage'] == pytest.approx(curve)


def test_terminal_and_conditional_initial_state():
    model = Model(((0,), (1,)), (False, True), (Action('x', 'x', 'check'),), {'x': (0, 1)})
    result = select_budget_order(model, [0, 1], initial_states=(1,), initial_done=('x',))
    assert result['expected_auc'] == 1
    empty = Model(((0,),), (True,), (), {})
    assert select_budget_order(empty, [0, 1])['expected_auc'] == 1


def test_grid_and_resource_limits():
    model = Model(((0,), (1,)), (False, True), (Action('x', 'x', 'check'),), {'x': (0, 1)})
    for grid in ([0], [1, 0], [0, 0], [-1, 1], [0, np.inf]):
        with pytest.raises(ValueError):
            select_budget_order(model, grid)
    with pytest.raises(MemoryError):
        select_budget_order(model, [0, 1], max_bytes=1)
