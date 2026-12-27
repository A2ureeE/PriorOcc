from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import evaluate_v202 as e
from tools.eval import flow_v202 as flow


def test_two_world_routes_can_change_independently_without_touching_local_paths():
    current = torch.zeros(200,200,16,18)
    current[...,17] = 1
    old = current.clone()
    for volume,j in ((current,7),(old,6)):
        volume[40,j,4,4] = .9
        volume[40,j,4,17] = .1
    obs = SimpleNamespace(now=current,old=old)
    cells = torch.arange(40000)
    # Model one world-coordinate read from another pillar. Keep the two
    # ego-relative reads at the true query voxel.
    table = torch.stack([cells-1,cells-2,cells],1)
    table[:2,:2] = -1
    patch = []
    for frame,j,age in ((current,7,0.),(old,6,.5)):
        view = flow.View(torch.tensor([[40,j]]),torch.tensor([0]),torch.tensor([[0.,.8]]),1,age)
        patch.append(flow.patch(frame,flow.plan(frame,view,1,True),'forward'))
    qa,qb = patch
    coords = torch.tensor([0,1,8007,8008,8009,8010,8011])*16+4
    head = e.m.fp.PathHead('flux')
    head.occupancy = e.m.fp.PathHead('dual')
    with torch.no_grad():
        head.occupancy.routes[:,0] += .75
        head.occupancy.routes[:,1] += .6
        interventions = {'a':(qa,None),'b':(None,qb),'ab':(qa,qb)}
        outputs = e.query(obs,head,table,1,coords,interventions)
        def replace(x,p):
            if p is None:
                return x
            q,y,_ = p
            ids = torch.nonzero(q[:-1]>=0).ravel()
            result = x.clone().view(-1,16,18)
            result[ids] = y[q[ids]]
            return result.view_as(x)
        for n,(pa,pb) in enumerate([(None,None),*interventions.values()]):
            a,b = replace(current,pa),replace(old,pb)
            x = e.m.fp.query((old,current),table,coords)
            y = e.m.fp.query((b,a),table,coords)
            x[:,:2] = y[:,:2]
            target = head.decide(x,1)
            assert torch.equal(outputs[n],target)
        assert not torch.equal(outputs[0],outputs[-1])


def test_two_views_do_not_invent_motion_for_an_unmatched_vehicle():
    x = torch.zeros((200,200,16,18))
    x[...,17] = 1.
    x[20,23,2,17] = .1
    x[20,23,2,4] = .9
    proposal = SimpleNamespace(xy=np.array([[20,23]]),group=np.array([0]),
                     velocity=np.array([[0.,6.]]),permit=np.array([False]))
    now,prev = flow.matched(x,x,proposal,np.eye(3),.5)
    assert (now.group<0).all() and (prev.group<0).all()
    for v in (now,prev):
        assert not flow.plan(x,v,2,True).amount.numel()
