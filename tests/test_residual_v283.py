import numpy as np
import torch
import pytest
from tools.eval import residual_v283 as r, targets_v283 as t, fit_v283 as fit


def test_visibility_preserves_empty_and_deduplicates():
    cells = torch.tensor([[0,1,1,2],[0,1,3,1]])
    valid = torch.tensor([[1,1,1,1],[0,1,1,0]]).bool()
    target = torch.tensor([4,17,7,255],dtype=torch.uint8)
    visible = torch.tensor([True,True,False,True])
    hits,sites,where,count,label = t.select(cells,valid,target,visible)
    assert hits.tolist()==[0,1,2,5] and sites.tolist()==[0,1]
    assert where.tolist()==[0,1,1,1] and count.tolist()==[1,3] and label.tolist()==[4,17]


def test_normalized_depth_rank_and_semantic_correspondence():
    rng = torch.Generator().manual_seed(283)
    p = torch.randn((120,88),generator=rng).softmax(1)
    a,b = r.features(p),r.features(p.flip(1)).flip(1)
    b[:,:,3].neg_()
    torch.testing.assert_close(a,b,atol=2.e-6,rtol=0.)
    z = torch.randn((4224,17),generator=rng).softmax(1)
    assert torch.equal(r.wrong(r.wrong(z)),z)
    with pytest.raises(ValueError):
        r.features(p[:,:15])


def test_sparse_predictor_and_label_free_deployment_match():
    rng = torch.Generator().manual_seed(283)
    q = torch.randn((4224,17),generator=rng).softmax(-1)
    p = torch.randn((4224,88),generator=rng).softmax(-1)
    w = {k:torch.randn((17,r.WIDTH),generator=rng) for k in r.TASKS}
    h = torch.randint(4224*88,(1300,),generator=rng).unique()
    locations = torch.randint(0,127,(len(h),),generator=rng)
    phi = r.features(p)
    d = r.design(phi,q,h,locations,128)
    e = r.infer(phi,q,h,locations,128,w)
    assert e[:,-1].abs().max()>0 and e[:,0].abs().max()==0 and e[-1].abs().max()==0
    valid = torch.zeros_like(p,dtype=torch.bool)
    valid.view(-1)[h] = True
    addr = torch.full_like(p,-1,dtype=torch.long)
    addr.view(-1)[h] = locations
    for mode in r.TASKS:
        truth = r.projected(p,q if mode!='shift' else r.wrong(q),w[mode],addr,valid,128)
        torch.testing.assert_close(e[:,r.TESTS.index(mode)],truth,atol=1.e-6,rtol=1.e-5)
        if mode!='shift':
            torch.testing.assert_close(truth,(d*w[mode]).sum((1,2)),atol=1.e-6,rtol=1.e-5)


def test_offset_reduces_a_directional_error():
    rng = torch.Generator().manual_seed(283)
    state = torch.zeros((480,17,r.WIDTH))
    state[:240,1,0] = 1.
    state[240:,8,0] = 1.
    state[:,:,1:] = state[:,:,:1]*torch.rand(480,17,r.WIDTH-1,generator=rng)
    y = torch.tensor([1.]*240+[0.]*240)
    offset = 1.-y*2.
    params,record = r.fit(state,offset,y,'joint')
    score = offset+(params*state).sum((1,2))
    assert np.isfinite(record['final']) and record['final']<.2
    assert torch.equal(score>0.,y.bool())


def test_all_views_of_training_voxel_share_selection():
    n = 4800
    record = dict(hits=torch.arange(n*2),where=torch.arange(n).repeat(2),
                  logits=torch.zeros((n,18)),label=torch.arange(n)%18)
    indices,where,labels,_ = fit.select(record,0,0,True)
    assert len(labels)==4096 and len(indices)==2*len(labels)
    assert torch.all(torch.bincount(where)==2)
    assert torch.equal(record['label'][indices%n],labels[where])
    assert len(fit.select(record,0,0,False)[2])==n
