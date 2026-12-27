import numpy as np
import pytest
import torch
from tools.eval import reference_v207 as ref, space_v211 as s


def test_coordinate_order_matches_reference():
    k = np.array([[[900,0,790],[0,870,450],[0,0,1]]]*6,dtype=np.float32)
    poses = np.array([np.eye(4)]*6,dtype=np.float32)
    poses[:,0,3] = np.arange(6)
    raw = dict(K=k,world=np.stack([np.eye(4)]*7),s2e=poses,static=poses)
    x = s.frustum(torch.as_tensor(k)[None],torch.as_tensor(poses)[None])
    torch.testing.assert_close(x,ref.frustum(raw,'lidar','cpu'),rtol=0,atol=0)


@pytest.mark.parametrize('floor',[True,False])
def test_batched_sum_no_cross_scene_and_gradients(floor):
    gen = torch.Generator().manual_seed(10)
    p = torch.rand((12,4,2,4),generator=gen,requires_grad=True)
    visual = torch.randn((12,3,2,4),generator=gen,requires_grad=True)
    xyz = torch.randn((12,4,2,4,3),generator=gen)
    xyz[:,:,:,0] = torch.tensor([.2,-.2,-3.])
    sites = s.locations(xyz,floor_xy=floor,floor_z=floor)
    new = s.pool(sites,p,visual)
    old = torch.cat([ref.pool(a,b,c,truncate=not floor)
                     for a,b,c in zip(xyz.chunk(2),p.chunk(2),visual.chunk(2))])
    torch.testing.assert_close(new,old,rtol=0,atol=0)
    grad = torch.randn(old.shape,generator=gen)
    a = torch.autograd.grad(new,(p,visual),grad)
    b = torch.autograd.grad(old,(p,visual),grad)
    for u,v in zip(a,b):
        torch.testing.assert_close(u,v,rtol=0,atol=0)


def test_only_z_and_only_xy_and_signal_mask():
    xyz = torch.zeros((6,2,1,1,3))
    xyz[:,0,0,0,:] = torch.tensor([-40.25,0.,0.])
    xyz[:,1,0,0,:] = torch.tensor([0.,0.,-2.])
    p = torch.ones((6,2,1,1))
    x = torch.ones((6,1,1,1))
    xy = s.pool(s.locations(xyz,floor_xy=True),p,x)
    z = s.pool(s.locations(xyz,floor_z=True),p,x)
    assert xy[0,0,100,100]==6 and z[0,0,100,0]==6
    assert xy.sum()==z.sum()==6
    masked = s.pool(s.locations(xyz,keep=p.bool()&False),p,x)
    assert masked.count_nonzero()==0
    with pytest.raises(ValueError):
        s.locations(xyz,keep=p)


def test_visual_correction_is_additive_and_trainable():
    p = torch.ones((6,2,1,1),requires_grad=True)
    q = torch.tensor([1.,-1.]).view(1,2,1,1).repeat(6,1,1,1)
    xyz = torch.zeros((6,2,1,1,3))
    xyz[:,1,0,0,0] = 1.
    x = torch.ones((6,4,1,1))
    y = torch.ones_like(x,requires_grad=True)
    sites = s.locations(xyz)
    ordinary = s.pool(sites,p,x)
    out = s.pool(sites,p,x,(q,y))
    assert (out!=ordinary).any()
    torch.testing.assert_close(out.sum((-2,-1)),ordinary.sum((-2,-1)))
    out.square().sum().backward()
    assert y.grad.abs().sum()>0 and p.grad.abs().sum()>0
