"""Representation admission is distinct from a bounded solver fallback."""
import pytest
from sciready_cf.active.model import Action, Model


def make_model(world_count, action_count):
    worlds=tuple((i,) for i in range(world_count))
    actions=tuple(Action(str(i),str(i),'check') for i in range(action_count))
    return Model(worlds,tuple(bool(i%2) for i in range(world_count)),actions,
                 {a.id:tuple(bool(i%2) for i in range(world_count)) for a in actions})


def test_representation_boundary_accepts_eight_actions_and_4096_worlds():
    model=make_model(4096,8)
    assert len(model.initial)==4096 and len(model.actions)==8
    assert model.verdict(model.initial)=='defer'
    assert model.verdict(model.observe(model.initial,'0',True))=='accept'


@pytest.mark.parametrize('worlds,actions',[(4097,8),(4096,9),(0,1)])
def test_representation_overflow_is_rejected_before_planning(worlds,actions):
    with pytest.raises(ValueError,match='^finite_model_limit$'):
        make_model(worlds,actions)
