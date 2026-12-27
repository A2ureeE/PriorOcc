import pytest
import torch
from tools.eval import odds_v306 as model


def evidence():
    torch.manual_seed(306)
    p = torch.rand(4,5,18).softmax(-1)
    p[...,4] = 0.
    p = p/p.sum(-1,keepdim=True)
    q = (torch.randn(4,5,17).softmax(-1)*torch.rand(4,5,1)).sqrt()
    q[2,0] = 0.
    return p,q,torch.randn(6,4)


def test_unknown_cell_and_zero_weight_recover_visual_input():
    p,q,w = evidence()
    r = model.correct(p,q,w)
    assert torch.equal(r[2,0],p[2,0])
    assert not r[...,4].count_nonzero()
    torch.testing.assert_close(r.sum(-1),torch.ones_like(r[...,0]))
    torch.testing.assert_close(model.correct(p,q,w*0.),p)
    assert torch.isfinite(r).all()
    assert (r-p).abs().max()>.001
    with pytest.raises(ValueError):
        model.correct(p,q[:,:,:16],w)


def test_one_model_for_any_permutation_and_preserved_occupation():
    p,q,w = evidence()
    order = torch.randperm(17)
    perm = torch.cat([order,order.new_tensor([17])])
    r = model.correct(p,q,w)
    torch.testing.assert_close(r[...,perm],model.correct(p[...,perm],q[...,order],w))
    w[:,0] = 0.
    y = model.correct(p,q,w)
    torch.testing.assert_close(y[...,17],p[...,17])
    assert (y-p).abs().max()>.001
    torch.testing.assert_close(model.equal_mass(q).square().sum(-1),q.square().sum(-1))


def test_macro_iou_gradient_at_reference_totals():
    torch.manual_seed(12)
    y = torch.arange(18).repeat(3)
    prob = torch.randn(len(y),18,dtype=torch.double).softmax(1)[:,:17].requires_grad_()
    totals = model.summarize(prob,y)
    direct = 1.-(totals[1]/totals[2]).mean()
    a, = torch.autograd.grad(direct,prob)
    linear = model.influence(prob[:23],y[:23],totals.detach())+model.influence(prob[23:],y[23:],totals.detach())
    b, = torch.autograd.grad(linear,prob)
    torch.testing.assert_close(a,b,rtol=1.e-8,atol=1.e-10)
    assert (a[y==17]>0.).all()
    with pytest.raises(ValueError):
        model.influence(prob,y,totals)


def test_equivalent_parameter_budget_and_two_decisions():
    p,q,w = evidence()
    for arm in model.ARMS:
        mod = model.Update(arm)
        assert sum(v.numel() for v in mod.parameters())==24
        out = mod(p,q)
        torch.testing.assert_close(out,p)
        (out[...,3].sum()+out[...,17].sum()).backward()
        g = next(mod.parameters()).grad
        assert torch.isfinite(g).all() and g.abs().max()>0.
    s = torch.rand(63,17)
    j = torch.rand(63,18)
    soft = model.belief(s,j)
    decision = torch.where(soft.sum(1)>.5,soft.argmax(1),17)
    assert torch.equal(decision,model.tip.law.decide(s,j))
