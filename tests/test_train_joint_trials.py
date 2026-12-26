import pytest
import torch

from tools.eval import train_joint_trials as jt
from tools.eval import fit_prior_decisions as decisions
from tools.eval import fit_occupied_gate as gates


def test_grouped_raw_target_equals_cached_variant():
    generator = torch.Generator().manual_seed(110)
    soft = torch.rand((6,19,32,88),generator=generator,dtype=torch.float16)
    mass = jt.teacher_mass(soft)
    z = torch.randn(6,17,16,44,generator=generator,requires_grad=True)
    assert mass.shape==(6,6,16,44)
    for mode,policy in [('soft','soft'),('group','ordinary')]:
        expected = jt.members.loss(z,(None,soft),torch.ones_like(z),policy)
        actual = jt.extra(z,mass,mode)
        torch.testing.assert_close(expected,actual)
        torch.testing.assert_close(torch.autograd.grad(expected,z),torch.autograd.grad(actual,z))
    with pytest.raises(ValueError):
        jt.teacher_mass(soft[1:])


def test_row_group_is_ordinary_within_row_preserved():
    mass = torch.rand(6,6,16,44)
    z = torch.randn(6,17,16,44,requires_grad=True)
    expected = jt.extra(z,jt.members.row_control(mass),'group')
    actual = jt.extra(z,mass,'row')
    torch.testing.assert_close(torch.autograd.grad(expected,z),torch.autograd.grad(actual,z))


def test_winner_keeps_own_semantic_supervision():
    logits = torch.randn(98,18,requires_grad=True)
    dual = torch.randn(98,18,requires_grad=True)
    z,d = logits.softmax(1),dual.softmax(1)
    y = torch.randint(18,(98,))
    loss = decisions.routed_loss(z,d,y,'winner')
    grads = torch.autograd.grad(loss,(logits,dual),retain_graph=True)
    own, = torch.autograd.grad(.5*jt.train.fp.tr.objective(z,y),logits)
    g, = torch.autograd.grad(.5*gates.eligible(d,z,y),dual)
    assert torch.isfinite(loss) and own.abs().sum()>0 and g.abs().sum()>0
    torch.testing.assert_close(grads[0],own)
    torch.testing.assert_close(grads[1],g)


def test_now_and_mute_have_explicit_distinct_origins(tmp_path):
    assert jt.source_for('mute',0,tmp_path).parts[-2:]==('open','student_0.pt')
    assert jt.source_for('now',1,tmp_path)==tmp_path/'now/student_1.pt'
    assert jt.source_for('group',0,tmp_path)==tmp_path/'group/student_0.pt'
