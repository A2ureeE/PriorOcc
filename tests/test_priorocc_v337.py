import numpy as np
import torch
from projects.priorocc31 import factorization as law


def fixture():
    rnd = torch.Generator().manual_seed(337)
    z = torch.randn((2,6,18),generator=rnd,dtype=torch.double,requires_grad=True)
    y = torch.tensor([[3,7,3,7,17,17],[0,1,0,1,5,6]])
    bonus = torch.randn((2,3,18),generator=rnd,dtype=z.dtype,requires_grad=True)
    other = torch.tensor([[1,0,3,2,4,5]]).repeat(2,1)
    remote = torch.tensor([[3,2,1,0,4,5]]).repeat(2,1)
    return z,bonus,y,other,remote


def test_pair_bag_plus_assignment_is_cross_entropy_with_exact_gradients():
    z,code,y,other,remote = fixture()
    bonus = code.repeat_interleave(2,1)
    c,l = law.decompose(z,bonus,y,other,remote,'direct')
    p = (z+bonus).softmax(-1)
    iy = lambda key:p.gather(2,key[:,:,None]).squeeze(-1)
    correct = iy(y).view(2,3,2).prod(-1)
    swap = iy(law.exchange(y,other)).view(2,3,2).prod(-1)
    torch.testing.assert_close(c[:,:4].view(2,2,2).sum(-1),-(correct+swap)[:,:2].log())
    for a,b in zip(torch.autograd.grad((c+l).sum(),(z,code)),torch.autograd.grad(-iy(y).log().sum(),(z,code))):
        torch.testing.assert_close(a,b)


def test_only_placement_moves_the_relative_spatial_logit():
    for mode in ('mean','prior','only'):
        z,code,y,other,remote = fixture()
        c,l = law.decompose(z,code.repeat_interleave(2,1),y,other,remote,mode)
        (c+l).sum().backward()
        assert code.grad.abs().sum()>0
        g = z.grad
        if mode=='mean':
            gl, = torch.autograd.grad(law.assignment_loss(z,y,other).sum(),(z,))
            d = g-gl
            torch.testing.assert_close(d,law.exchange(d,other))
        else:
            torch.testing.assert_close(g[:,:4],-law.exchange(g,other)[:,:4])
            assert bool(g[:,4:].abs().sum()>0)==(mode=='prior')


def test_sites_are_unique_and_preserve_totals():
    rng = np.random.default_rng(9000)
    y = rng.integers(0,18,size=(200,200,16),dtype='u1')
    mask = rng.uniform(size=y.shape)<.52
    ids,truth,w,other,remote = law.sites(y,mask,123)
    assert ids.unique().numel()==len(ids)==4096 and (other!=remote).any()
    torch.testing.assert_close(w[other],w)
    np.testing.assert_allclose(torch.bincount(truth,weights=w.double()).numpy(),
                               np.bincount(y[mask])*4096/mask.sum(),rtol=1.e-6)
    y.fill(17)
    ids,truth,w,other,remote = law.sites(y,mask,123)
    assert torch.equal(other,torch.arange(4096)) and torch.equal(other,remote)
