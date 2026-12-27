import numpy as np
import pytest
import torch

from tools.eval import landing_v217 as landing


def test_front_geometry_uses_first_valid_pair_and_matches_unimodal_tails():
    torch.manual_seed(217)
    d = torch.arange(10)[None,:,None,None]
    xyz = torch.zeros((6,10,2,2,3))
    xyz[...,2] = 1.-d*.7
    xyz[...,0] = torch.arange(10)[None,:,None,None]*.4
    xyz[:2,...,2] = 0
    xyz[2,:,:,1,2] = .9-d[0,:,:,0]*.24
    p = (-d.float()).softmax(1).expand(6,10,2,2).contiguous()
    v = torch.randn(6,3,2,2)
    a,b,c,e = landing.views(xyz,p,v)
    assert torch.equal(b,c) and torch.equal(b,e)
    assert torch.equal(e.sum(1),a.sum(1).clamp_max(2))
    torch.testing.assert_close(landing.front_project(xyz,p,v),landing.quick.project(xyz,p,v,'top2'))
    p = p.flip(1)
    _,b,c,e = landing.views(xyz,p,v)
    assert torch.equal(b,c) and (p*b).sum()>(p*e).sum()


def test_first_two_is_a_geometric_control_only_for_rays_starting_in_the_box():
    z = torch.tensor([-2.,-1.1,-1.,0.,1.])[None,:,None,None]
    assert landing.first_two(z).flatten().tolist()==[True,True,False,False,False]
    xyz = torch.zeros((6,10,2,2,3))
    xyz[...,2] = -2.
    xyz[:,0,...,0] = 45.
    p = torch.full((6,10,2,2),.1)
    v = torch.ones((6,3,2,2))
    with pytest.raises(ValueError,match='geometric pair'):
        landing.views(xyz,p,v)


def test_grouping_conserves_probability_and_unlabeled_columns():
    from collections import defaultdict,Counter
    values = defaultdict(Counter)
    fields = dict(mass=np.array([.5,.2,.8]),top_mass=np.array([.5,0.,.8]))
    label = np.array([7,-1,-2])
    gt = np.full((200,200,16),17,dtype=np.uint8)
    mask = np.ones_like(gt,dtype=bool)
    gt[0,0,1] = 7
    gt[0,1,0] = 11
    mask[0,2] = False
    landing.annotate(values,fields,np.arange(3),np.arange(3),np.array([0,2,7]),label,gt,mask)
    assert values['surface','visible']['mass']==.5
    assert values['surface','masked']['top_mass']==.8
    assert values['surface','all']['mass']==1.5
    assert values['column','pedestrian']['mass']==.5
    assert values['column','no_visible']['mass']==.8
    assert values['column','ground_only']['mass']==.2
    assert values['offset','4-7']['mass']==.8
