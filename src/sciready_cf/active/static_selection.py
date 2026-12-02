"""Objective-matched exhaustive static baselines on a public finite model.

Selection never reads artifact files or private labels. A static policy uses one
priority order, skips currently disabled actions, and may stop economically.
"""
from functools import lru_cache
from itertools import permutations
import math
import time

import numpy as np
from .costs import CertificateCost, certificate_value, validate_certificate_cost
from .reachability import BudgetReachability


def select_budget_order(model, budgets, *, unit=True, initial_states=None,
                        initial_done=(), timeout=60.0, max_bytes=268_435_456,
                        include_budget_specific=False, stop_unresolvable=False):
    """Exhaustively maximize public-prior coverage AUC over a fixed budget grid.

    Static means a fixed priority order among currently enabled AND affordable
    actions, exactly as in greedy(). Each world is evaluated at every budget;
    a cheap action can be chosen when a higher-priority action is unaffordable.
    Shared resource charges depend on the acquired-action mask. No private
    outcomes are used. Timeouts never return a partial winner.
    """
    grid = np.asarray(budgets, dtype=float)
    if (grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all()
            or grid[0] < 0 or not (np.diff(grid) > 0).all()):
        raise ValueError('invalid_budget_grid')
    if not math.isfinite(timeout) or timeout <= 0 or max_bytes <= 0:
        raise ValueError('invalid_selection_limit')
    if len({a.role for a in model.actions}) != len(model.actions):
        raise ValueError('static_selection_requires_unique_roles')
    states = model.initial if initial_states is None else tuple(initial_states)
    if not states or len(set(states)) != len(states) or not set(states) <= set(model.initial):
        raise ValueError('invalid_initial_states')
    actions = model.actions
    index = {a.id: i for i, a in enumerate(actions)}
    done = tuple(initial_done)
    if len(set(done)) != len(done) or not set(done) <= set(index):
        raise ValueError('invalid_initial_done')
    if any(not set(a.prerequisites) <= set(done) for a in actions if a.id in done):
        raise ValueError('invalid_initial_prerequisites')
    started = time.perf_counter()
    n = len(actions)
    count = math.factorial(n)
    if count * (64 * max(n, 1) + 16 * len(grid)) > max_bytes:
        raise MemoryError('static_selection_memory_limit')
    orders = (np.array(list(permutations(range(n))), dtype=np.int8).reshape((-1, n))
              if n else np.empty((1, 0), dtype=np.int8))
    row = np.arange(count)
    initial_mask = sum(1 << index[a] for a in done)
    available = sum(1 << i for i, a in enumerate(actions) if a.available or a.id in done)
    masks_done = [tuple(a.id for i, a in enumerate(actions) if mask & (1 << i))
                  for mask in range(1 << n)]
    legal = [mask & initial_mask == initial_mask and not mask & ~available
             and all(set(a.prerequisites) <= set(masks_done[mask])
                     for i, a in enumerate(actions) if mask & (1 << i))
             for mask in range(1 << n)]
    costs = np.array([[model.incremental_cost(a.id, acquired) for a in actions]
                      for acquired in masks_done], dtype=float).reshape((1 << n, n))
    coverage = np.zeros((len(grid), count))
    spending = np.zeros_like(coverage)
    mass = sum(model.weights[w] for w in states)
    reachability = BudgetReachability(model, unit) if stop_unresolvable else None
    for world in states:
        if time.perf_counter() - started > timeout:
            raise TimeoutError('static_selection_timeout')
        weight = model.weights[world] / mass if mass else 1.0 / len(states)
        if weight == 0:
            continue  # The compatible semantic states themselves are never pruned.
        decisive = np.zeros(1 << n, dtype=bool)
        enabled = np.zeros((1 << n, n), dtype=bool)
        minimum = np.full(1 << n, np.inf)
        for mask, acquired in enumerate(masks_done):
            if not legal[mask]:
                continue
            compatible = states
            for action in acquired:
                compatible = model.observe(compatible, action, model.responses[action][world])
            decisive[mask] = model.verdict(compatible) in ('accept', 'reject')
            if reachability is not None:
                minimum[mask] = reachability.minimum(tuple(compatible), tuple(sorted(acquired)))
            for action in model.enabled(compatible, acquired):
                enabled[mask, index[action.id]] = True
        for b, budget in enumerate(grid):
            if time.perf_counter() - started > timeout:
                raise TimeoutError('static_selection_timeout')
            masks = np.full(count, initial_mask, dtype=np.int16)
            remaining = np.full(count, budget)
            spent = np.zeros(count)
            for _ in range(n - len(done)):
                ordered_costs = costs[masks[:, None], orders]
                choices = enabled[masks[:, None], orders] & (
                    (1.0 if unit else ordered_costs) <= remaining[:, None] + 1e-12)
                live = ~decisive[masks] & choices.any(axis=1)
                if reachability is not None:
                    live &= minimum[masks] <= remaining + 1e-12
                if not live.any():
                    break
                selected = orders[row, choices.argmax(axis=1)]
                charge = costs[masks[live], selected[live]]
                spent[live] += charge
                remaining[live] = np.round(remaining[live] - (1.0 if unit else charge), 12)
                masks[live] |= np.left_shift(1, selected[live])
            coverage[b] += weight * decisive[masks]
            spending[b] += weight * spent
    area = np.sum((coverage[1:] + coverage[:-1]) * np.diff(grid)[:, None] / 2, axis=0) / (grid[-1] - grid[0])
    mean_spending = spending.mean(axis=0)
    best = min(range(count), key=lambda i: (-round(float(area[i]), 12), float(mean_spending[i]),
                                          tuple(actions[j].id for j in orders[i])))
    result = {'objective': 'public_prior_budget_coverage_auc', 'unit': bool(unit),
            'order': [actions[j].role for j in orders[best]],
            'action_order': [actions[j].id for j in orders[best]],
            'budgets': grid.tolist(), 'expected_coverage': coverage[:, best].tolist(),
            'expected_auc': float(area[best]), 'expected_spending': spending[:, best].tolist(),
            'orders_examined': count, 'initial_done': list(done),
            'evaluation_outcomes_used': False, 'wall_s': time.perf_counter() - started}
    if include_budget_specific:
        # Retain the best fixed priority order at each known allowance. The
        # original AUC winner and its tie-break remain unchanged.
        result['budget_specific'] = []
        for b, budget in enumerate(grid):
            chosen = min(range(count), key=lambda i: (
                -round(float(coverage[b, i]), 12), float(spending[b, i]),
                tuple(actions[j].id for j in orders[i])))
            result['budget_specific'].append({
                'budget': float(budget),
                'order': [actions[j].role for j in orders[chosen]],
                'action_order': [actions[j].id for j in orders[chosen]],
                'expected_coverage': float(coverage[b, chosen]),
                'expected_spending': float(spending[b, chosen]),
            })
        result['wall_s'] = time.perf_counter() - started
    if reachability is not None:
        result['stop_unresolvable'] = True
        reachability.close()
    return result


def select_economic_order(model, *, rerun, reuse=0.0, certificate=0.0,
                          future_plan=0.0, timeout=60.0, max_bytes=268_435_456):
    """Minimize public-prior expected total cost over every fixed priority order.

The stopping rule and terminal costs equal Planner's economic semantics. Each
DP node holds a vector with one value per order. No timeouts return partial wins.
"""
    if any(not math.isfinite(x) or x < 0 for x in (rerun,reuse,future_plan)):
        raise ValueError('invalid_terminal_cost')
    validate_certificate_cost(certificate)
    if not math.isfinite(timeout) or timeout <= 0 or max_bytes <= 0:
        raise ValueError('invalid_selection_limit')
    if len({a.role for a in model.actions}) != len(model.actions):
        raise ValueError('static_selection_requires_unique_roles')
    start=time.perf_counter(); n=len(model.actions)
    orders=np.array(list(permutations(range(n))),dtype=np.int8).reshape((-1,n)) if n else np.empty((1,0),dtype=np.int8)
    count=len(orders); row_index=np.arange(count)
    ranks=np.empty_like(orders)
    if n: ranks[row_index[:,None],orders]=np.arange(n,dtype=np.int8)
    indices={a.id:i for i,a in enumerate(model.actions)}
    nodes=0

    @lru_cache(None)
    def expected(states,done):
        nonlocal nodes
        nodes+=1
        if time.perf_counter()-start>timeout: raise TimeoutError('static_selection_timeout')
        # Includes cached result arrays; temporary arrays need extra headroom.
        if (nodes+4*n+8)*count*8 > max_bytes: raise MemoryError('static_selection_memory_limit')
        verdict=model.verdict(states)
        if verdict=='accept': return min(rerun,reuse+certificate_value(certificate, done))
        if verdict in ('reject','conflict'):
            return rerun+(certificate_value(certificate, done) if verdict=='reject' else 0.0)
        actions=model.enabled(states,done)
        if not actions: return rerun
        selected=np.argmin(ranks[:,[indices[a.id] for a in actions]],axis=1)
        values=np.full(count,float(rerun))
        for index,action in enumerate(actions):
            chosen=selected==index
            if not chosen.any(): continue
            nxt=tuple(sorted((*done,action.id)))
            total=np.full(count,model.incremental_cost(action.id,done)+future_plan)
            for _,sub,probability in model.branches(states,action.id):
                total += probability*expected(sub,nxt)
            values[chosen]=np.minimum(rerun,total[chosen])
        return values

    try:
        values=expected(model.initial,())
        if np.isscalar(values): values=np.full(count,float(values))
        # Export roles for greedy and action IDs for transparent inspection.
        best=min(range(count),key=lambda i:(float(values[i]),tuple(model.actions[j].id for j in orders[i])))
        return {'objective':'public_prior_economic_total_cost','order':[model.actions[j].role for j in orders[best]],
                'action_order':[model.actions[j].id for j in orders[best]],
                'expected_cost':float(values[best]),'orders_examined':count,'dp_nodes':nodes,
                'evaluation_outcomes_used':False,'wall_s':time.perf_counter()-start,
                'terminal_costs':{'rerun':rerun,'reuse':reuse,
                                  'certificate':certificate.to_dict() if isinstance(certificate, CertificateCost) else certificate,
                                  'future_plan':future_plan}}
    finally:
        expected.cache_clear()
