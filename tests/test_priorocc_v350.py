import math
import pytest
import torch
from projects.priorocc31.native import marginal_code, image_code


def test_independence_preserves_the_admitted_distribution_only():
    g = torch.Generator().manual_seed(350)
    p = torch.randn(13,88,generator=g,dtype=torch.double).softmax(1)
    xyz = torch.zeros(13,88,3,dtype=p.dtype)
    xyz[...,2] = torch.linspace(-1.,5.,88)
    xyz[:,0,0] = -40.
    xyz[:,1,0] = 40.
    xyz[:,2,1] = -40.001
    xyz[:,3,2] = 5.401
    xyz[:,4,2] = -1.001
    xyz[-1,:,1] = 80.
    code = torch.randn(13,102,generator=g,dtype=p.dtype)
    out,stats = marginal_code(p,xyz,code)
    assert out.shape==code.shape and out.isfinite().all()
    assert out[:,17:].count_nonzero()==0
    assert stats[0]<1.e-12 and stats[1]<1.e-12 and stats[2]>0
    valid = list(range(5,88))+[0]
    k = [0,4,10]
    r = p.cumsum(1)*2.-1.-p
    h = (xyz[:,:,2]-2.2)/3.2
    features = [torch.ones_like(p),r,1.-r*r,torch.log(1.+p*88.)/math.log(89.),h,h*h]
    z = sum(x[:,:,None]*c[:,None,:] for x,c in zip(features,code.chunk(6,1)))
    gt = (p[:,:,None]*z.softmax(2))[k][:,valid].sum(1)
    mass = p[k][:,valid].sum(1,keepdim=True)
    assert torch.allclose(out[k,:17].softmax(1)*mass,gt,rtol=1.e-10,atol=1.e-12)
    assert torch.isclose(stats[-1],p[:-1,valid].sum())


def test_already_independent_is_a_fixed_point():
    p = torch.zeros(3,88)
    p[0,:2] = .5
    p[1:,-1] = 1.
    xyz = torch.zeros(3,88,3)
    code = torch.zeros(3,102)
    code[:,:17] = torch.arange(17)
    out,s = marginal_code(p,xyz,code)
    assert torch.allclose(out[:,:17].softmax(1),code[:,:17].softmax(1))
    assert s[2]<1.e-6
    with pytest.raises(ValueError):
        marginal_code(p,xyz[:-1],code)


def test_shift_moves_only_image_features_per_sensor():
    class Pass:
        net = torch.nn.Identity()
    g = torch.Generator().manual_seed(351)
    layer = torch.randn(6,256,16,44,generator=g)
    xyz = torch.randn(6,88,16,44,3,generator=g)
    a,b = (image_code(Pass,layer,xyz,j).view(6,16,44,259) for j in (False,True))
    assert torch.equal(a[...,256:],b[...,256:])
    assert torch.equal(a[...,:256].roll(22,2),b[...,:256])
    assert not torch.equal(a,b)
