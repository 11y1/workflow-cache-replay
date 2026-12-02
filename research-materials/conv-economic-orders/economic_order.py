"""Economic selector from sciready_cf.active.static_selection (same function body)."""
from functools import lru_cache
from itertools import permutations
import math
import time

import numpy as np
from sciready_cf.active.costs import CertificateCost, certificate_value, validate_certificate_cost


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
