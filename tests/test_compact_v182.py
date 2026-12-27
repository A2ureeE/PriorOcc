import numpy as np
import pytest
import torch

from tools.eval import compact_v182 as small
from tools.eval import transfer_v182 as full


def synthetic(seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand((17,19,4,18),generator=g)
    x[0,0,0] = 1.
    x[0,1,1] = 0.
    x[0,1,1,4] = 1.
    x[1,1,1].zero_()
    x[1,1,1,17] = 1.
    return (x/x.sum(-1,keepdim=True)).half().contiguous()


@pytest.mark.parametrize('seed',[0,1,2])
def test_strip_peaks_and_all_forward_values_exactly_match_full_normalization(seed):
    raw = synthetic(seed)
    now = full.tp.normalized(raw)
    expect,ids,c,scores = small.sparse.selected(now)
    peak,xy,label,values = small.selected(raw,3)
    assert np.array_equal(peak,expect)
    assert torch.equal(xy,ids)
    assert torch.equal(label,c)
    assert torch.equal(values[:,:,[4,7]].half(),scores)
    rng = np.random.default_rng(seed)
    groups = rng.integers(0,10,len(xy))
    velocity = rng.normal(0.,2.,(10,2))
    velocity[:3] = [[.8,0.],[-.8,0.],[0.,0.]]
    p = small.prop.Proposal(xy.numpy(),groups,velocity,np.ones(10,bool),None,None)
    state = small.Current(raw,xy,values,None,peak)
    for k in (1,2):
        packet = full.plan(now,p,k)
        for mask in (np.ones(10),np.zeros(10),rng.random(10),rng.random(10)>.5):
            a,b,u = full.patch(now,packet,mask,'forward')
            x,y,v = small.forward(state,p,mask,k)
            assert torch.equal(a,x)
            assert torch.equal(b,y)
            assert np.allclose([u['debit'],u['delivered']],[v['debit'],v['delivered']],atol=1.e-6)
            assert u['outside']==v['outside']==0.


def test_strip_rejects_incompatible_buffers_and_handles_empty_sources():
    raw = torch.zeros((5,6,3,18),dtype=torch.float16)
    raw[...,17] = 1.
    with pytest.raises(ValueError):
        small.selected(raw.float())
    with pytest.raises(ValueError):
        small.selected(raw.transpose(0,1))
    peak,xy,_,values = small.selected(raw,1)
    p = small.prop.Proposal(xy.numpy(),np.empty(0,np.int64),np.empty((0,2)),np.empty(0,bool),None,None)
    state = small.Current(raw,xy,values,None,peak)
    lookup,out,cost = small.forward(state,p,np.empty(0),1)
    assert lookup.shape==(31,) and (lookup==-1).all()
    assert out.shape==(0,3,18) and cost['debit']==0.
