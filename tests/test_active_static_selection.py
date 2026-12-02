"""Independent enumeration checks objective-matched static selection."""
from itertools import permutations, product
import math
import pytest

from sciready_cf.active.model import Action, Model
from sciready_cf.active.planner import Planner
from sciready_cf.active.static_selection import select_economic_order
from sciready_cf.active.static_selection import select_budget_order
from sciready_cf.active.costs import CertificateCost


def independent_value(model,order,states=None,done=(),rerun=5.0,reuse=0.0,certificate=0.0,future_plan=0.0):
    states=model.initial if states is None else states
    labels={model.labels[i] for i in states}
    cert = (certificate.base + sum(c for a, c in certificate.actions if a in done)
            if isinstance(certificate, CertificateCost) else certificate)
    if labels=={True}: return min(rerun,reuse+cert)
    if labels=={False}: return rerun+cert
    enabled=model.enabled(states,done)
    if not enabled: return rerun
    ranks={role:i for i,role in enumerate(order)}
    chosen=min(enabled,key=lambda a:(ranks[a.role],a.id))
    groups={}
    for i in states: groups.setdefault(model.responses[chosen.id][i],[]).append(i)
    mass=sum(model.weights[i] for i in states)
    candidate=model.incremental_cost(chosen.id,done)+future_plan
    for group in groups.values():
        probability=sum(model.weights[i] for i in group)/mass if mass else len(group)/len(states)
        candidate+=probability*independent_value(model,order,tuple(group),tuple(sorted((*done,chosen.id))),rerun,reuse,certificate,future_plan)
    return min(rerun,candidate)


@pytest.mark.parametrize('bits',[1,23,57,126,128,150,231,254])
def test_matches_independent_exhaustion(bits):
    worlds=tuple(product((0,1),repeat=3))
    model=Model(worlds,tuple(bool(bits>>i&1) for i in range(8)),
                tuple(Action(str(j),str(j),'check',cost=c) for j,c in enumerate((.1,.7,1.1))),
                {str(j):tuple(w[j] for w in worlds) for j in range(3)},(.1,.2,.05,.15,.1,.1,.2,.1))
    costs=dict(rerun=5,reuse=.2,certificate=.3,future_plan=.01)
    result=select_economic_order(model,**costs)
    values={order:independent_value(model,order,**costs) for order in permutations(('0','1','2'))}
    assert result['expected_cost']==pytest.approx(min(values.values()))
    assert independent_value(model,result['order'],**costs)==pytest.approx(result['expected_cost'])
    planner=Planner(model)
    try:
        planner.choose(model.initial,(),mode='economic',method='static',order=result['order'],**costs)
        assert planner._economic(model.initial,(),5,.2,.3,.01,'static',tuple(result['order']))[0]==pytest.approx(result['expected_cost'])
    finally: planner.close()


def test_dependencies_shared_resource_and_zero_prior():
    model=Model(((0,),(1,)),(False,True),
        (Action('r','read','read',resources=('file',),cost=.01),
         Action('c','check','check',('r',),('file',),cost=.02),
         Action('d','direct','check',cost=.5)),
        {'r':('loaded','loaded'),'c':(False,True),'d':(False,True)},(0.,1.),resource_costs={'file':.1})
    result=select_economic_order(model,rerun=5)
    assert result['expected_cost']==pytest.approx(.13)
    assert model.verdict(model.initial)=='defer'


def test_limits_fail_without_partial_selection():
    model=Model(((0,),(1,)),(False,True),(Action('x','x','check'),),{'x':(0,1)})
    with pytest.raises(MemoryError): select_economic_order(model,rerun=10,max_bytes=1)
    with pytest.raises(ValueError): select_economic_order(model,rerun=math.nan)


def test_terminal_model_without_actions():
    model=Model(((0,),),(True,),(),{})
    assert select_economic_order(model,rerun=5,reuse=.2)['expected_cost']==.2


def test_evidence_dependent_certificate_cost_matches_scalar_and_planner():
    worlds = tuple(product((0, 1), repeat=3))
    model = Model(worlds, tuple(bool(w[0] and (w[1] or w[2])) for w in worlds),
                  tuple(Action(str(j), str(j), 'check', cost=c) for j, c in enumerate((.1, .7, 1.1))),
                  {str(j): tuple(w[j] for w in worlds) for j in range(3)})
    certificate = CertificateCost(.01, (('0', .05), ('1', .8), ('2', .2)))
    assert certificate.estimate(('0',)) == pytest.approx(.06)
    assert CertificateCost.from_dict(certificate.to_dict()) == certificate
    selected = select_economic_order(model, rerun=10, certificate=certificate)
    values = [independent_value(model, order, rerun=10, certificate=certificate)
              for order in permutations(('0', '1', '2'))]
    assert selected['expected_cost'] == pytest.approx(min(values))
    planner = Planner(model)
    try:
        planner.choose(model.initial, (), mode='economic', method='static', order=selected['order'],
                       rerun=10, certificate=certificate)
        value = planner._economic(model.initial, (), 10, 0, certificate, 0, 'static', tuple(selected['order']))[0]
        assert value == pytest.approx(min(values))
    finally:
        planner.close()


def test_certificate_cost_rejects_missing_or_invalid_calibration():
    with pytest.raises(ValueError):
        CertificateCost(-1)
    with pytest.raises(ValueError):
        CertificateCost(actions=(('a', 1), ('a', 2)))
    with pytest.raises(ValueError):
        CertificateCost().estimate(('uncalibrated',))


@pytest.mark.parametrize('unit,grid', [(True, [0, 1, 2, 3]), (False, [0, .1, .13, .5, 1])])
def test_budget_specific_winners_against_independent_world_walks(unit, grid):
    model = Model(((0,), (1,)), (False, True),
                  (Action('r', 'read', 'read', resources=('file',), cost=.01),
                   Action('c', 'check', 'check', ('r',), ('file',), cost=.02),
                   Action('d', 'direct', 'check', cost=.5)),
                  {'r': ('loaded', 'loaded'), 'c': (False, True), 'd': (False, True)},
                  (0., 1.), resource_costs={'file': .1})
    result = select_budget_order(model, grid, unit=unit, include_budget_specific=True)
    original = select_budget_order(model, grid, unit=unit)
    assert result['order'] == original['order']
    assert result['expected_auc'] == original['expected_auc']
    for selected, budget in zip(result['budget_specific'], grid):
        outcomes = []
        for order in permutations(('r', 'c', 'd')):
            states, done, remaining, spent = model.initial, (), budget, 0.
            while model.verdict(states) == 'defer':
                enabled = {a.id for a in model.enabled(states, done)}
                action = next((a for a in order if a in enabled and
                               (1 if unit else model.incremental_cost(a, done)) <= remaining + 1e-12), None)
                if action is None:
                    break
                cost = model.incremental_cost(action, done)
                remaining = round(remaining - (1 if unit else cost), 12)
                spent += cost
                done = (*done, action)
                states = model.observe(states, action, model.responses[action][1])
            outcomes.append((float(model.verdict(states) != 'defer'), spent, order))
        best = min(outcomes, key=lambda v: (-v[0], v[1], v[2]))
        assert selected['action_order'] == list(best[2])
        assert selected['expected_coverage'] == best[0]
        assert selected['expected_spending'] == pytest.approx(best[1])
