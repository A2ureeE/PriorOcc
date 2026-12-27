import pytest
import torch
from tools.eval import signed_v310 as model


def scene():
    torch.manual_seed(310)
    p = torch.randn(9,19,dtype=torch.float64).softmax(1)
    valid = torch.rand_like(p)>.2
    parent = torch.randint(0,6,p.shape)
    field = torch.randn(9,19,5,dtype=p.dtype)
    code = torch.randn(9,102,dtype=p.dtype,requires_grad=True)
    return p,valid,parent,field,code


def test_pooling_matches_individual_atoms_value_and_gradient():
    p,ok,b,f,code = scene()
    plan = model.project(p,ok,b,f,8)
    for mean in (True,False):
        x = model.accumulate(code,plan,mean)
        want = []
        a = code.view(-1,6,17)
        phi = torch.cat((torch.ones_like(p)[...,None],f),-1)
        if mean:
            w = p*ok
            c = w/w.sum(1,keepdim=True).clamp_min(1.e-20)
            phi = (c[...,None]*phi).sum(1,keepdim=True).expand_as(phi)
        for cell in range(8):
            i,d = torch.where(ok&(b==cell))
            w = p[i,d]
            e = torch.einsum('ik,ikc->ic',phi[i,d],a[i])
            m = w.sum()
            want.append((w[:,None]*e).sum(0)/(m*(1.+m)).sqrt().clamp_min(1.e-20))
        ref = torch.stack(want)
        torch.testing.assert_close(x,ref)
        assert not x[6:].count_nonzero()
        grad = torch.randn_like(x)
        torch.testing.assert_close(torch.autograd.grad((grad*x).sum(),code)[0],
                                   torch.autograd.grad((grad*ref).sum(),code)[0])


def test_duplicate_sparse_sites_keep_all_contributing_rays():
    p,ok,b,f,code = scene()
    plan = model.project(p,ok,b,f,9)
    ask = torch.tensor([8,5,4,2,7,3,3,4,4])
    few = model.restrict(plan,ask)
    for mean in (False,True):
        x = model.accumulate(code,plan,mean)[ask]
        y = model.accumulate(code,few,mean)
        torch.testing.assert_close(x,y)
        torch.testing.assert_close(torch.autograd.grad(x.square().sum(),code)[0],
                                   torch.autograd.grad(y.square().sum(),code)[0])
    empty = model.project(p,ok&False,b,f,8)
    assert not model.accumulate(code,empty).count_nonzero()


def test_signed_evidence_has_no_forced_foreground_and_can_learn_from_empty():
    head = model.layer()
    assert sum(x.numel() for x in head.parameters())==9894
    u = torch.full((2,18),1/18.)
    x = head(torch.randn(2,96))[:,:17]
    post = model.add(u,x)
    torch.testing.assert_close(u,post)
    (-post[:,17].log().mean()).backward()
    assert (head.bias.grad[:17]>0.).all()
    p = model.add(u,torch.stack([-torch.ones(17),torch.ones(17)]))
    assert p[0,17]>u[0,17] and p[1,17]<u[1,17]
    torch.testing.assert_close(p.sum(1),torch.ones(2))
    with pytest.raises(ValueError):
        model.add(u,x[:,1:])


def test_zero_or_identical_rays_respect_support_and_order():
    p,ok,b,f,code = scene()
    p[0] = 0.
    f[:] = f[:,:1].clone()
    plan = model.project(p,ok,b,f,6)
    perm = torch.randperm(len(p))
    rev = model.project(p[perm],ok[perm],b[perm],f[perm],6)
    fixed = model.accumulate(code,plan)
    torch.testing.assert_close(fixed,model.accumulate(code[perm],rev))
    torch.testing.assert_close(fixed,model.accumulate(code,plan,True))
    assert torch.isfinite(fixed).all()
