import pytest
import torch
from tools.eval import exchange_v231 as e, space_v211 as s


def test_tie_aware_capacity_filling():
    q = torch.tensor([[.3,.2,.4,.1],[.0,.0,.0,.0],[.3,.2,.4,.1]])
    r = torch.tensor([[1.,2.,1.,.3],[.5,1.,.5,1.],[3.,3.,3.,3.]])
    m = torch.tensor([[.55],[.9],[.3]])
    d = e.ranked(q,r,m)
    v = d+q*m
    torch.testing.assert_close(v[0],torch.tensor([.15,.20,.2,.0]))
    torch.testing.assert_close(d.sum(1),torch.zeros(3))
    torch.testing.assert_close(d[1:],torch.zeros_like(d[1:]))
    perm = torch.tensor([3,1,2,0])
    torch.testing.assert_close(d[:,perm],e.ranked(q[:,perm],r[:,perm],m))


def test_real_boundary_prototypes():
    x = torch.tensor([[[[4.,4.,1.,1.]]],[[[-5.,-5.,8.,8.]]]])
    m = torch.tensor([[[[1.,1.,0.,0.]]],[[[1.,1.,0.,0.]]]])
    v = e.contrast(x,m)
    torch.testing.assert_close(v[:,0,0,1:3],torch.tensor([[3.,3.],[-13.,-13.]]))
    torch.testing.assert_close(v[:,:,:,::3],torch.zeros_like(v[:,:,:,::3]))
    torch.testing.assert_close(e.contrast(x,1.-m),-v)
    with pytest.raises(ValueError):
        e.contrast(x,m[:1])


def test_full_identity_and_sorted_optimality():
    g = torch.Generator().manual_seed(232)
    x = torch.randn(6,7,2,4,generator=g)
    p = torch.rand(6,8,2,4,generator=g).softmax(1)
    a = torch.rand(p.shape,generator=g)
    z = torch.randn(6,17,2,4,generator=g)
    xyz = torch.rand(6,8,2,4,3,generator=g)*4.-1.1
    v = xyz[...,2]>=-1.
    loc = s.locations(xyz)
    d,h,mass,share = e.plans(p,v,a,z,x)
    orig = s.pool(loc,p,x)
    for key,q in d.items():
        mod = e.lift(loc,p,x,q,h if key!='shifted' else h.roll(2,-1))
        torch.testing.assert_close(mod.sum((2,3)),orig.sum((2,3)),rtol=1.e-5,atol=2.e-5)
        torch.testing.assert_close(q.sum(1),torch.zeros(len(mass)),atol=1.e-6,rtol=0.)
        assert (q+mass*share).min()>-1.e-6 and (mass-mass*share-q).min()>-1.e-6
    values = {n:(b*e.o.flatten(a)).sum(1) for n,b in d.items()}
    assert ((values['rank']+1.e-6)>=values['affine']).all()
    assert ((values['wrong']-1.e-6)<=values['opposite']).all()
    torch.testing.assert_close(d['symmetric'],-d['opposite'])
