"""Analytic and negative-control checks for local teacher gradients."""
from types import SimpleNamespace

import pytest
import torch

from tools.eval import audit_edge_gradients as audit


def setup():
    torch.manual_seed(110)
    n,h,w = 2,5,6
    surface = torch.zeros(n,17,h,w)
    surface[:,11] = 1
    depth = torch.ones(4,n*h*w,dtype=torch.long)
    category = torch.full_like(depth,11)
    center = depth[0].clone(),category[0].clone()
    # At (2,2) the rightward-facing ray differs in both class and depth.
    p = 2*w+2
    category[2,p] = 7
    depth[2,p] += 4
    surface[0,11,2,2] = .75
    surface[0,7,2,2] = .25
    topology = audit.topology(surface,center,(depth,category))
    raw = torch.rand(n,19,h*2,w*2)
    raw = raw/raw.sum(1,keepdim=True)
    return surface,topology,raw


def test_facing_pairs_and_interface_domains():
    s,(a,b,core,_,groups),_ = setup()
    assert groups['all'].sum() == 2*(4*6+5*5)
    assert core.sum() == 2*(2*6+3*5)
    assert torch.equal(groups['semantic'],groups['depth'])
    assert torch.equal(groups['semantic'],groups['pedestrian_static'])
    assert not groups['car_static'].any()
    assert ((a==14)&(b==15)&groups['semantic']).any()
    assert not (groups['interior'] & groups['both']).any()
    assert s.shape == (2,17,5,6)


@pytest.mark.parametrize('shift',audit.SHIFTS)
def test_gradient_reassembly_matches_autograd_on_original_axes(shift):
    s,topo,raw = setup()
    z = torch.randn_like(s,requires_grad=True)
    prob = z.softmax(1)
    q = audit.city.distribution(raw)
    use,target,_,grad,length = audit.contributions(prob.detach(),audit.tv(q),topo,shift)
    total = 0.
    for axis in (2,3):
        v = audit.loc.edge_tv(prob,axis).movedim(axis-1,-1)
        t = audit.loc.edge_tv(q,axis).movedim(axis-1,-1)
        den = v.numel()
        if shift!='actual':
            v = v[...,1:-1]
            t = t[...,{'aligned':slice(1,-1),'minus16':slice(None,-2),'plus16':slice(2,None)}[shift]]
        total = total + .125*(v-t).square().sum()/den
    expected = audit.flat(torch.autograd.grad(total,z)[0])
    torch.testing.assert_close(grad,expected,rtol=1.e-5,atol=1.e-9)
    assert (grad.norm(dim=1)<=length+1.e-8).all()
    assert use.sum()==(len(target) if shift=='actual' else topo[2].sum())


def test_cosine_opposition_and_unsupported():
    x = torch.tensor([[1.,0.],[1.,0.],[0.,0.]])
    y = torch.tensor([[-2.,0.],[0.,1.],[0.,1.]])
    stats = audit.gradient_stats(x,y)
    groups = dict(all=torch.ones(3,dtype=torch.bool),missing=torch.tensor([False,False,True]))
    raw = dict(audit.grouped(groups,stats))
    both = audit.summary(raw['all'],1)
    assert both['active']==2
    assert both['opposed_pct']==both['reversed_pct']==both['stronger_pct']==50.
    assert both['projection_pct']==-100.
    assert audit.summary(raw['missing'],1)['cosine'] is None


def test_weighted_losses_reproduce_training_terms():
    s,topo,teacher = setup()
    plain,trained = torch.randn_like(s),torch.randn_like(s)
    net = SimpleNamespace(lifter=audit.b.pv7.JointEnergyLifterV7(64,17,88,rank=2))
    raw = (torch.zeros_like(teacher,dtype=torch.uint8),teacher)
    values = {(shift,unit,key):v for shift,unit,key,v in audit.analyze(net,plain,trained,s,raw,topo)}
    actual = values['actual','interface','all']
    assert actual['edge_loss']==pytest.approx(.25*audit.city.loss(plain,raw,'edge').item())
    assert actual['trained_loss']==pytest.approx(.25*audit.city.loss(trained,raw,'edge').item())
    site = values['actual','cell','all']
    assert site['ce_loss']==pytest.approx(net.lifter.vis_2d_ce_loss(plain,s,weight=.25).item())
    assert site['t']<=site['incident']
