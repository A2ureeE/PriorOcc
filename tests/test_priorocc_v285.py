"""Small deterministic cases that do not use images or ground truth."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from tools.eval import history_v285 as hist, allocation_v285 as move, exchange_v280 as old


def delta(track,p,mode='split',past=False):
    update = move.transfer(p,move.prepare(track,mode,past,p.shape[:2]))
    out = p.reshape(1,-1,p.size(-2),18).expand(len(update.lookup),-1,-1,-1).clone()
    use = update.lookup>=0
    out[use] = update.field[update.lookup[use].long()]
    assert torch.isfinite(update.totals).all()
    assert out.min()>=0.
    torch.testing.assert_close(out.sum(-1),torch.ones_like(out[...,0]))
    return out.reshape(-1,*p.shape),update.totals


def field():
    p = torch.zeros((11,3,1,18))
    p[...,17] = 1.
    p[1,1,0,17] = 0.
    p[1,1,0,4] = 1.
    return p


def test_two_destinations_instead_of_average():
    p = field()
    track = hist.Track(np.array([4]),np.zeros((1,2)),np.array([[1.6,0]]),np.array([.5]))
    old1,_ = delta(track,p,'contract')
    result,_ = delta(track,p)
    assert old1[0,2,1,0,4]==1.
    assert result[0,1,1,0,4]==result[0,3,1,0,4]==.5
    assert result[0,2,1,0,4]==0.
    assert result[3,9,1,0,4]==.5


def test_history_uses_displacement_once():
    tr = hist.Track(np.array([4]),np.array([[.4,0]]),np.array([[.8,0]]),np.array([1.]))
    result,_ = delta(tr,field(),'contract',True)
    control,_ = delta(tr,field(),'observed',True)
    for k in range(5):
        assert float(result[k,2+k,1,0,4])==pytest.approx(1.,abs=1.e-7)
        assert control[k,2,1,0,4]==1.
    with pytest.raises(ValueError):
        delta(tr,field(),'contract')


def test_same_as_previous_transport_including_exits():
    rng = np.random.default_rng(55)
    p = torch.tensor(rng.uniform(.02,.9,(11,3,4,18)),dtype=torch.float32)
    p = p/p.sum(-1,keepdim=True)
    idx = np.array([0,2,4,15,23,25,32])
    tr = hist.Track(idx,np.zeros((7,2)),rng.normal(size=(7,2))*1.5,rng.uniform(.21,1,7))
    v = np.zeros((11,3,2),'f')
    v.reshape(-1,2)[idx] = tr.velocity*tr.weight[:,None]
    reference = old.redistribute(p,old.prepare(v))
    result,totals = delta(tr,p,'contract')
    torch.testing.assert_close(result,old.dense(p,reference),rtol=0,atol=0)
    torch.testing.assert_close(totals,reference.totals,rtol=0,atol=0)
    assert totals[4]>0.
    torch.testing.assert_close(totals[0]+totals[4],totals[3])


def test_track_rotates_speed_without_translating_it():
    past = SimpleNamespace(owner=np.array([[0,-1]]),size=np.ones(1))
    here = SimpleNamespace(owner=np.array([[-1,0]]),size=np.ones(1))
    pose = np.array([[0.,-1.,2.],[1.,0.,5.],[0.,0.,1.]])
    a,b = hist.track(here,past,(np.array([[0.,2.]]),np.array([0])),
                     (np.array([[2.,0.]]),np.array([-1])),pose,.5)
    np.testing.assert_array_equal(a.velocity,[[0.,2.]])
    np.testing.assert_array_equal(b.observed,[[1.,0.]])
    np.testing.assert_array_equal(b.velocity,[[2.,0.]])
    np.testing.assert_array_equal(a.site,[1])
    np.testing.assert_array_equal(b.site,[0])
    assert a.weight[0]==b.weight[0]==1.


def test_invalid_reliability_and_empty_support():
    tr = hist.Track(np.array([],int),np.zeros((0,2)),np.zeros((0,2)),np.zeros(0))
    p = field()
    out,totals = delta(tr,p,'split',True)
    torch.testing.assert_close(out,p.expand_as(out))
    assert torch.count_nonzero(totals)==0
    for w in [0.,np.nan,1.01]:
        with pytest.raises(ValueError):
            delta(hist.Track(np.array([4]),np.zeros((1,2)),np.ones((1,2)),np.array([w])),p)
