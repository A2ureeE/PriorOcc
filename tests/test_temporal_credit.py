"""Actual route and sampling controls on small tensors. No CUDA or dataset."""
import numpy as np
import pytest
import torch

from tools.eval import forecast_paths as fp, temporal_credit as tc
from tools.eval import run_spatial_screen as screen


def pair():
    g = torch.Generator().manual_seed(771)
    current,history = (torch.randn((1,3,4,2,18),generator=g,requires_grad=True) for _ in range(2))
    ids = torch.randint(0,24,(5,47,3),generator=g)
    ids[:,:,0:2][::2,::5] = -2
    target = torch.randint(0,18,(5,47,1),generator=g)
    origins = torch.randint(-1,18,(5,47,2),generator=g)
    return current,history,torch.cat((ids,target,origins),-1).int()


def test_joint_votes_match_full_paths():
    x,h,_ = pair()
    v = torch.arange(24)
    steps,expected = [],[]
    for k in range(5):
        table = torch.stack([(v[:12]-k).clamp_min(-1),(v[:12]-1).clamp_min(-1),v[:12]],1)
        obs = (h[0].softmax(-1),x[0].softmax(-1))
        expected.append(fp.query(obs,table,v)[:,:4])
        y = (np.arange(24).reshape(3,4,2)%18).astype(np.uint8)
        steps.append(tc.pack_targets(table.numpy(),v.numpy(),y.ravel(),y,y!=5))
    rows = torch.from_numpy(np.stack(steps))
    assert (rows[:,5,5]==-1).all() and rows[1,0,4]==-1
    for mode in tc.MODES:
        found,t = tc.votes(mode,x,h,rows)
        torch.testing.assert_close(found,torch.stack(expected))
        assert torch.equal(t[0],v%18)


@pytest.mark.parametrize('name',['dual','flux'])
def test_joint_path_gradient(name):
    x,h,rows = pair()
    p,y = tc.votes('guard',x,h,rows)
    head = fp.PathHead(name)
    with torch.no_grad():
        for v in head.parameters():
            v.copy_(torch.linspace(-.55,.55,v.numel()).reshape_as(v))
    actual = tc.batched(head,p)
    expected = torch.stack([head(torch.cat([a,a[:,:2]],1),k) for k,a in enumerate(p)])
    torch.testing.assert_close(actual,expected)
    loss = tc.objective(actual,y)
    ref = torch.stack([fp.tr.objective(a,t) for a,t in zip(expected,y)]).mean()
    torch.testing.assert_close(loss,ref)
    tensors = [x,*head.parameters()]
    left = torch.autograd.grad(loss,tensors,retain_graph=True)
    right = torch.autograd.grad(ref,tensors)
    for got,want in zip(left,right):
        torch.testing.assert_close(got,want,rtol=1e-4,atol=3e-7)
    assert h.grad is None


def test_each_origin_blocks_only_its_own_gradient():
    x,h,_ = pair()
    rows = torch.tensor([[[0,6,1,12,12,11],[2,7,3,9,17,-1]]])
    for mode,update in [('future',[0,1,2,3]),('now',[0,1,2,3]),('guard',[0,3]),('strict',[0])]:
        p,y = tc.votes(mode,x,h,rows)
        g,old = torch.autograd.grad(p[...,4].sum(),(x,h),allow_unused=True)
        assert old is None
        assert g.abs().sum(-1).flatten().nonzero().flatten().tolist()==update
        swapped = rows.clone()
        swapped[...,3:] = 1
        torch.testing.assert_close(tc.votes(mode,x,h,swapped)[0],p)


def test_temporal_screen_preserves_paired_baseline():
    stages = dict(screen.stages('v126'))
    for mode in tc.MODES:
        train = stages[mode+'_train']
        assert train[train.index('--temporal')+1]==mode
        assert 'Real_v96_both' in train and '--online' in train
        assert '--with-fixed' in stages[mode+'_fit']
        if mode!='now':
            assert '--evaluate-only' in stages[mode+'_online']
    assert 'now_online' not in stages


def test_fail_closed_on_other_data():
    with pytest.raises(ValueError):
        tc.prepare('guard',dict(is_val=torch.ones(1)),[0],None,None,'cpu')
    with pytest.raises(ValueError):
        tc.active('bad',torch.tensor([[2,3]]),torch.tensor([1]))
