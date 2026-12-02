"""Public impossibility stops preserve semantic coverage and account for reads."""
from sciready_cf.active.model import Action, Model
from sciready_cf.active.reachability import BudgetReachability
from sciready_cf.active.static_selection import select_budget_order


def test_stop_accounts_for_prerequisites_and_shared_reads():
    model=Model(((0,),(1,)),(False,True),
        (Action('read','read','read',resources=('file',),cost=1),
         Action('test','test','check',('read',),resources=('file',),cost=2)),
        {'read':('loaded','loaded'),'test':(False,True)},resource_costs={'file':5})
    gate=BudgetReachability(model,unit=False)
    assert not gate.possible(model.initial,(),7.999)
    assert gate.possible(model.initial,(),8)
    assert gate.minimum(model.initial,('read',))==2
    gate.close()
    old=select_budget_order(model,[0,1,2],include_budget_specific=True)
    new=select_budget_order(model,[0,1,2],include_budget_specific=True,stop_unresolvable=True)
    assert old['expected_coverage']==new['expected_coverage']==[0,0,1]
    assert old['expected_spending'][1]==6 and new['expected_spending'][1]==0


def test_zero_prior_semantic_branch_is_retained():
    model=Model(((0,),(1,)),(False,True),(Action('a','a','check'),),
                {'a':(False,True)},weights=(1.,0.))
    gate=BudgetReachability(model)
    assert model.verdict(model.initial)=='defer'
    assert not gate.possible(model.initial,(),0)
    assert gate.possible(model.initial,(),1)
    gate.close()


def test_missing_decisive_action_cannot_be_bought():
    model=Model(((0,),(1,)),(False,True),
                (Action('a','a','check',available=False),),{'a':(False,True)})
    gate=BudgetReachability(model)
    assert not gate.possible(model.initial,(),100)
    gate.close()
