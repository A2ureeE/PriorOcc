"""Directly enumerate the foreground pair objective on tiny images."""
import pytest
import torch

from tools.eval import foreground_order as o
from tools.eval import eval_real_nuscenes_v7 as b, run_v95


def fixture():
    torch.manual_seed(33)
    x = torch.randn(12,17,1,7,requires_grad=True)
    s = torch.zeros_like(x)
    s[:,7,0,0] = 1.
    s[:,4,0,1] = .25
    s[:,11,0,1] = .75
    s[:,13,0,2:4] = 1.
    s[0].zero_()
    s[2,:,0,2:4] = 0.
    return x,s


def test_ranking_is_dense_all_pairs_loss_with_camera_offset_invariance():
    x,s = fixture()
    margin = o.cs.group_margin(x)
    pos = s[:,o.cs.DYNAMIC].sum(1)
    neg = (s.sum(1)-pos).masked_fill(pos>0,0)
    got = o.ranking(margin,pos,neg)
    terms = []
    for m,p,n in zip(margin.flatten(1),pos.flatten(1),neg.flatten(1)):
        if p.sum()==0 or n.sum()==0:
            continue
        w = (p/p.sum())[:,None]*(n/n.sum())[None,:]
        terms.append(torch.log1p((w*(m[None,:]-m[:,None]).exp()).sum())*
                     torch.minimum(p.sum(),n.sum())/m.numel())
    expected = sum(terms)/len(x)
    torch.testing.assert_close(expected,got)
    torch.testing.assert_close(o.ranking(margin+torch.randn(12,1,1),pos,neg),got)
    grad1, = torch.autograd.grad(got,margin)
    grad2, = torch.autograd.grad(expected,margin)
    torch.testing.assert_close(grad1,grad2)
    assert not grad1[0].any() and not grad1[2].any()
    assert not grad1[...,4:].any()


@pytest.mark.parametrize('mode',o.MODES)
def test_no_teacher_view_and_scene_independence(mode):
    x,s = fixture()
    value = o.loss(x,s,mode)
    split = sum(o.loss(z,w,mode) for z,w in zip(x.chunk(2),s.chunk(2)))/2
    torch.testing.assert_close(value,split)
    g, = torch.autograd.grad(value,x)
    assert torch.isfinite(g).all() and value>=0
    torch.testing.assert_close(g.sum((2,3)),torch.zeros_like(g[:,:,0,0]),atol=2.e-7,rtol=0.)
    assert (g[:,7][s[:,7]>0]<=1.e-8).all()
    assert torch.equal(g[:,4],g[:,7])
    assert o.loss(x,s*0.,mode)==0


def test_original_transfer_is_equivalent_to_two_group_loss():
    x,s = fixture()
    q = torch.randn(12,19,1,7).softmax(1)
    for mode in o.ft.MODES:
        z = q.reshape(2,6,19,1,7).roll(1,1).reshape_as(q) if mode=='shift' else q
        pos,neg = z[:,o.cs.CITY_MOVABLE].sum(1),z[:,o.cs.CITY_STATIC].sum(1)
        ref = o.ft.paired_loss(x,pos,neg,s,protect=mode!='balance',balance=mode!='guard')
        torch.testing.assert_close(o.ft.loss(x,q,s,mode),ref,rtol=0,atol=0)
    with pytest.raises(ValueError):
        o.loss(x[1:],s[1:],'other')
    with pytest.raises(ValueError):
        o.loss(x,s,'fake')


def test_queue_uses_only_the_rgb_cache():
    assert tuple(run_v95.GROUPS['v113'])==b.ORDER_STUDENTS
    assert set(b.ORDER_STUDENTS)<=set(b.SURFACE_STUDENTS)
    assert not set(b.ORDER_STUDENTS)&set(b.CITY_TRAIN+b.PRIOR_INPUTS)
    jobs = dict(run_v95.stages('v113'))
    assert 'v109_both' in str(jobs['geometry'][1])
    assert 'v86_rgb.pt' in str(jobs['train']) and 'teacher' not in str(jobs['train'])
