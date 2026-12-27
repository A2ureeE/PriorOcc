from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import flow_v202 as flow


def volume(xy):
    x = torch.zeros((200,200,16,18))
    x[...,17] = 1.
    for i,j in xy:
        x[i,j,4,4] = .9
        x[i,j,4,17] = .1
        x[i,j,3,4] = .4
        x[i,j,3,17] = .6
        x[i,j,2,11] = .4
        x[i,j,2,4] = .25
        x[i,j,2,17] = .35
    return x


def setup():
    xy = torch.tensor([[10,17],[10,18],[10,19]])
    v = flow.View(xy,torch.zeros(3,dtype=torch.long),torch.tensor([[0.,.8]]),1,0.)
    return volume(xy),v


def test_overlap_reuses_same_car_capacity_and_preserves_ground():
    x,v = setup()
    a = flow.plan(x,v,1,False)
    b = flow.plan(x,v,1,True)
    assert torch.allclose(a.amount[:,4],torch.full((3,),.9))
    assert not a.amount[:,3].any() and (b.amount[:,3]>.39).all()
    assert not b.amount[:,2].any()
    for sign in ('forward','reverse','unsigned'):
        lookup,out,info = flow.patch(x,b,sign)
        assert torch.allclose(out.sum(2),torch.ones(out.shape[:2]))
        assert np.isclose(info['debit'],3*1.3)
        assert torch.allclose(out[lookup[2018]],x[10,18])
        assert torch.allclose(out[lookup[2017],2],x[10,17,2])


def test_parked_neighbor_and_cross_actor_conflicts_are_not_receivers():
    x,v = setup()
    reserved = torch.tensor([[10,20]])
    v = v._replace(xy=torch.cat((v.xy,reserved)),group=torch.tensor([0,0,0,-1]))
    a = flow.plan(x,v,1,True)
    assert 2020 not in a.plus and 2020 not in a.source
    xy = torch.tensor([[10,19],[11,20]])
    v = flow.View(xy,torch.tensor([0,1]),torch.tensor([[0.,.8],[-.8,0.]]),2,0.)
    a = flow.plan(volume(xy),v,1,False)
    assert a.conflicts==2 and len(a.source)==0


def test_groupwise_budget_split_is_exact_and_bounded():
    x,v = setup()
    a = flow.plan(x,v,1,True)
    b = flow.plan(x,v._replace(age=.5),1,True)
    u,w = flow.balance(a,b)
    assert torch.allclose(flow.budget(u),flow.budget(w))
    assert torch.allclose(flow.budget(u)+flow.budget(w),flow.budget(a))
    for f in (u,w):
        for name in ('forward','reverse','unsigned'):
            flow.patch(x,f,name)
    with pytest.raises(ValueError):
        flow.scaled(a,torch.tensor([1.2]))


def test_matching_uses_previous_centroid_and_rotates_velocity():
    xy = np.array([[100,102]],np.int64)
    old = np.array([[101,99]],np.int64)
    # 90 degree ego rotation maps the old cell to index (100,101).
    pose = np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    p = SimpleNamespace(xy=xy,group=np.array([0]),permit=np.array([True]),velocity=np.array([[0.,.8]]))
    a,b = flow.matched(volume(xy),volume(old),p,pose,.5)
    assert torch.equal(a.velocity,torch.tensor([[0.,.8]]))
    assert torch.equal(b.velocity,torch.tensor([[.8,0.]]))
    assert torch.equal(b.xy,torch.tensor(old))
    assert torch.equal(b.group,torch.tensor([0]))
    p.velocity[0] *= -1
    with pytest.raises(ValueError):
        flow.matched(volume(xy),volume(old),p,pose,.5)


def test_empty_view_is_identity():
    x = volume([])
    v = flow.View(torch.empty((0,2),dtype=torch.long),torch.empty(0,dtype=torch.long),
                  torch.empty((0,2)),0,0.)
    a = flow.plan(x,v,1,False)
    idx,out,info = flow.patch(x,a,'forward')
    assert len(out)==0 and (idx==-1).all() and info['debit']==0
