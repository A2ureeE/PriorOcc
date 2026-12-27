from itertools import product
import pytest
import torch
from torch import nn

from tools.eval import replay_v204 as r


def test_all_fifteen_camera_matchings_once():
    assert len(r.GROUPS)==len(set(r.GROUPS))==15
    for group in r.GROUPS:
        assert sorted(i for pair in group for i in pair)==list(range(6))
    before = torch.get_rng_state()
    records = r.tickets(['first','second'],1,{},'cpu')
    reverse = r.tickets(['second','first'],1,{},'cpu')
    for a,b in zip(records[:2],reverse[:2]):
        assert torch.equal(a,b.flip(0))
    assert not torch.equal(r.tickets(['first','second'],1,{'second':1},'cpu')[1],records[1])
    assert torch.equal(before,torch.get_rng_state())


def test_proxy_is_exact_affine_derivative_gram_even_after_mirroring():
    rng = torch.Generator().manual_seed(45)
    x = torch.randn(12,5,3,8,generator=rng)
    dy = torch.randn(12,5,3,8,generator=rng)
    w = torch.eye(5,requires_grad=True)
    each = [torch.autograd.grad((a.flatten(1)* (w.T@b.flatten(1))).sum(),w)[0]
            for a,b in zip(x,dy)]
    score = r.proxy(x,dy)
    torch.testing.assert_close(r.gram(torch.stack(each)),score)
    oracle = (dy.double().flatten(2)@x.double().flatten(2).transpose(1,2)).reshape(2,6,-1)
    oracle = oracle@oracle.transpose(1,2)
    for actual in (score,r.proxy(x.flip(-1),dy.flip(-1))):
        torch.testing.assert_close(actual.double(),oracle,rtol=2.e-6,atol=4.e-5)


@pytest.mark.parametrize('mode',r.MODES)
def test_exact_conditional_sum_and_risk_over_eight_choices(mode):
    rng = torch.Generator().manual_seed(28)
    directions = torch.randn(18,7,generator=rng)
    directions[0] = 0
    directions[6:12] = 0
    proxy = r.gram(torch.randn(18,3,generator=rng))
    proxy[2] = 0
    exact = r.gram(directions)
    perm,_,groups = r.tickets(['a','b','c'],0,{},'cpu')
    pairs,p = r.policy(proxy,perm,groups,mode)
    assert ((p>=r.LIMIT)&(p<=1.-r.LIMIT)).all()
    assert (pairs.flatten(1).sort(-1).values==torch.arange(6)).all()
    target = directions.view(3,6,7).sum(1)
    mean = torch.zeros_like(target)
    err = torch.zeros(3)
    for mask in product((0.,1.),repeat=3):
        coins = torch.tensor([mask]*3)
        chosen,scale = r.choose(pairs,p,coins)
        dx = (directions[chosen]*scale[:,None]).view(3,3,7).sum(1)
        prior = (1./scale).view(3,3).prod(1)
        mean += prior[:,None]*dx
        err += prior*(dx-target).square().sum(1)
    torch.testing.assert_close(mean,target,rtol=1.e-6,atol=2.e-6)
    torch.testing.assert_close(err,r.pair_risk(exact,pairs[:,None],p[:,None])[:,0])


def test_alignment_finds_redundant_views_and_zero_cost():
    z = torch.eye(3).repeat(2,1)
    z[3:] *= 3
    matrix = r.gram(z)
    perm,_,groups = r.tickets(['a'],5,{},'cpu')
    pairs,p = r.policy(matrix,perm,groups,'paired')
    assert ((pairs[:,:,0]-pairs[:,:,1]).abs()==3).all()
    assert r.pair_risk(matrix,pairs[:,None],p[:,None]).abs().max()<1.e-5
    # Reversing all signs destroys the cancellation structure only if one
    # of the two members changes sign.
    z[3:] *= -1
    assert r.pair_risk(r.gram(z),pairs[:,None],p[:,None]).min()>1.


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.path = nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.BatchNorm2d(4),nn.SiLU(),
                                  nn.Conv2d(4,5,1))
        self.called = []

    def encode(self,x,return_scales=False):
        self.called.append((len(x),torch.is_grad_enabled()))
        return self.path(x)


def loss(y,a):
    # Explicit nonseparability across scenes, classes and views.
    return ((y.view(2,6,-1).mean(1)@a).sin().mean()+.1*y.square().sum())


@pytest.mark.parametrize('mode',r.MODES)
def test_recomputation_and_coupled_downstream_vjp(mode):
    torch.manual_seed(12)
    m = Net().eval()
    x = torch.randn(12,3,5,7)
    p = list(m.parameters())
    a = torch.randn(5*5*7,3,requires_grad=True)
    draw = r.tickets(['a','b'],1,{},'cpu')
    before = torch.get_rng_state()
    y = r.replay(m,mode,draw,x)
    value = loss(y,a)
    out = torch.autograd.grad(value,(*p,a))
    assert m.called==[(12,False),(6,True)]
    with torch.no_grad():
        ref = m.encode(x)
    torch.testing.assert_close(y,ref,atol=0,rtol=0)
    ref.requires_grad_()
    dy,exact = torch.autograd.grad(loss(ref,a),(ref,a))
    torch.testing.assert_close(out[-1],exact,atol=0,rtol=0)
    pairs,pi = r.policy(r.proxy(ref.detach(),dy),draw[0],draw[2],mode)
    selected,scale = r.choose(pairs,pi,draw[1])
    mask = torch.zeros(12).scatter_(0,selected,scale)
    expected = torch.autograd.grad(m.encode(x),p,dy*mask[:,None,None,None])
    for u,v in zip(out[:-1],expected):
        torch.testing.assert_close(u,v,atol=1.e-5,rtol=1.e-5)
    assert torch.equal(before,torch.get_rng_state())
    with pytest.raises(ValueError):
        r.replay(m.train(),mode,draw,x)
    with pytest.raises(ValueError):
        r.replay(m.eval(),mode,draw,x.requires_grad_())
