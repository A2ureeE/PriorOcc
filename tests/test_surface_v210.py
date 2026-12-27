import numpy as np
import pytest
import torch

from tools.eval import surface_v210 as model


def one():
    p = torch.zeros(2,1,18)
    p[:,0,4] = torch.tensor([.7,.1])
    p[:,0,11] = torch.tensor([.1,.3])
    p[:,0,17] = torch.tensor([.1,.4])
    p[:,0,7] = torch.tensor([.1,.2])
    return model.Transport(torch.arange(2),torch.arange(2),p,torch.tensor([[-.3],[.3]]),.3,.3,0)


def test_preserve_exact_moving_class_and_keep_local_context():
    m = one()
    a = model.compose(m)[1]
    b = model.compose(m,'source_all')[1]
    c = model.compose(m,'target_all')[1]
    d = model.compose(m,'both_all')[1]
    assert torch.equal(a[0],c[0]) and torch.equal(a[1],b[1])
    assert torch.equal(b[0],d[0]) and torch.equal(c[1],d[1])
    assert torch.allclose(d[0,0,[7,11,17]],torch.tensor([.2,.2,.2]))
    assert torch.allclose(d[1,0,[7,11,17]],torch.tensor([.2,.3,.4])*2./3.)
    assert torch.equal(a[...,4],d[...,4])
    x = model.compose(m,'both_surface')[1]
    assert torch.equal(x[...,7],m.before[...,7])
    assert torch.isclose(x[0,0,11],torch.tensor(.25))
    assert torch.allclose(x.sum(-1),torch.ones(2,1))


def test_history_evidence_only_enters_at_the_origin():
    move = one()
    extra = torch.zeros(2,1,5)
    extra[:,:,2] = 1.
    with pytest.raises(ValueError):
        model.compose(move,'history_both')
    prior = model.compose(move,'history_both',extra)[1]
    base = model.compose(move,'both_surface')[1]
    assert torch.equal(prior[1],base[1]) and prior[0,0,13]>.24
    assert torch.equal(prior[...,4],base[...,4])
    assert torch.equal(prior[...,7],base[...,7])


def test_empty_background_returns_free_and_invalid_overdraw_fails():
    move = one()
    move.before[0] = 0.
    move.before[0,0,4] = 1.
    x = model.compose(move,'both_all')[1]
    assert torch.isclose(x[0,0,17],torch.tensor(.3))
    move.delta[1,0] = .6
    with pytest.raises(ValueError):
        model.compose(move,'empty')
    x = model.compose(move,'both_surface')[1]
    assert x.min()>=0 and torch.allclose(x.sum(-1),torch.ones(2,1))


def test_static_world_paths_and_nonexistent_history():
    pose = np.eye(3)
    pose[0,2] = .4
    a,b = model.context_maps(pose)
    assert a[200]==0 and a[0]==-1 and b[0]==200 and b[-1]==-1
    x = torch.zeros(200,200,16,18)
    x[0,0,0,11] = 1.
    sample = model.observed(x,a,torch.tensor([0,200]))
    assert sample[0].sum()==0. and sample[1,0,0]==1.


def test_vertical_span_and_equal_vehicle_budget():
    x = torch.zeros(200,200,16,18)
    x[...,17] = 1.
    x[10,10,4,[4,17]] = torch.tensor([.9,.1])
    x[10,10,3,[4,11,17]] = torch.tensor([.2,.6,.2])
    for y in (9,11):
        x[10,y,4,[11,17]] = torch.tensor([.75,.25])
    v = model.flow.View(torch.tensor([[10,10]]),torch.tensor([0]),torch.tensor([[0.,.8]]),1,0.)
    ref = model.flow.plan(x,v,1,True)
    span = model.candidates(x,ref,False)
    cover = model.candidates(x,span,True)
    assert span.amount[0,3]>.19 and not ref.amount[0,3]
    assert torch.isclose(span.amount[0,4],torch.tensor(.25))
    assert torch.isclose(cover.amount[0,4],torch.tensor(.9))
    equal = model.equal(ref,cover)
    assert torch.allclose(model.flow.budget(equal),model.flow.budget(ref))
    acts = model.actions(x,x,v,torch.arange(40000),1)
    assert tuple(acts)==model.SERIES
    assert all(torch.equal(acts['frozen'][1][...,4],acts[m][1][...,4]) for m in model.SERIES[:9])
    assert all(torch.allclose(out[1].sum(-1),torch.ones(out[1].shape[:-1])) for out in acts.values())


def test_no_motion_no_effect():
    x = torch.zeros(200,200,16,18)
    x[...,17] = 1.
    v = model.flow.View(torch.empty((0,2),dtype=torch.long),torch.empty(0,dtype=torch.long),
                   torch.empty((0,2)),0,0.)
    actions = model.actions(x,x,v,torch.arange(40000),1)
    assert all(len(out[1])==0 and out[2]['debit']==0. for out in actions.values())
