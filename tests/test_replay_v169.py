import numpy as np
import pytest
import torch

from tools.eval import replay_v169 as replay
from tools.eval import rgb_archive as ar


def test_budget_ties_and_boundaries():
    scores = np.array([.1,.4,.4,.1])
    assert replay.top_budget(scores,2).tolist()==[False,True,True,False]
    assert replay.top_budget(scores,1).tolist()==[False,True,False,False]
    assert not replay.top_budget(scores,0).any()
    assert replay.top_budget(scores,4).all()
    for bad in (-1,5):
        with pytest.raises(ValueError):
            replay.top_budget(scores,bad)
    with pytest.raises(ValueError):
        replay.top_budget(np.array([.1,np.nan]),1)


def test_pair_order_exact_under_ties_shifts_and_reverse():
    a,b = np.array([.1,.4,.8]),np.array([.4,.7])
    # Two wins, one tie and three losses.
    assert replay.twice_auc(a,b)==5
    assert replay.twice_auc(b,a)==7
    assert replay.twice_auc(a+4,b+4)==5
    assert replay.twice_auc(np.ones(7),np.ones(3))==21
    with pytest.raises(ValueError):
        replay.twice_auc([],b)


def head():
    h = ar.fp.PathHead('flux')
    h.occupancy = ar.fp.PathHead('dual')
    with torch.no_grad():
        for p in h.parameters():
            p.normal_()
    return h.eval()


def test_operating_points_preserve_head_ties_and_reference_budget():
    torch.manual_seed(19)
    h = head()
    pair = [torch.randn(4,3,2,18).softmax(3).half() for _ in range(2)]
    t = torch.randint(-1,12,(12,3),dtype=torch.int32)
    indices = np.arange(24)
    allvotes = ar.fp.query(pair,t,torch.from_numpy(indices))
    with torch.no_grad():
        result = replay.query(ar.fp,h,pair,t,indices,2,h.occupancy.bias,None)
        pred,ratios,score,checks = result
        orig = h.decide(allvotes,2).numpy()
        assert checks>0
        assert (score.shape,ratios.shape)==((24,2),(24,))
        for gate in replay.GATES:
            assert np.array_equal(pred[gate],orig)
        changed,*_ = replay.query(ar.fp,h,pair,t,indices,2,torch.zeros(18),5)
        assert (changed['budget']!=17).sum()==5
        assert np.array_equal(changed['natural'],orig)
        assert np.array_equal((changed['fixed']!=17), h.occupancy(allvotes,2).div(h.occupancy.bias.exp()).argmax(1).numpy()!=17)
        h.occupancy.bias.zero_()
        h.bias.zero_()
        tied = [torch.full_like(obs,1.) for obs in pair]
        out,*_ = replay.query(ar.fp,h,tied,t,indices,2,h.occupancy.bias,None)
        assert (out['natural']!=17).all()


def test_static_definition_requires_both_observations_with_negligible_displacement():
    old = dict(status='parked',translation=[1.,2.,3.])
    new = dict(status='parked',translation=[1.1,2.,3.])
    assert replay.stationary(old,new,True)
    assert not replay.stationary(None,new,True)
    assert not replay.stationary(old,new,False)
    assert not replay.stationary(old,dict(new,status='moving'),True)
    assert not replay.stationary(old,dict(new,translation=[1.,3.,3.]),True)


def test_old_position_collisions_are_recorded_even_across_classes():
    from tools.eval.overlap_v169 import overlaps
    items = [('a',4,'moving','entered',np.array([3,4])),
             ('a',4,'moving','vacated',np.array([1,2])),
             ('b',7,'moving','vacated',np.array([2]))]
    assert overlaps(items)==[dict(voxel=2,track='a',cls=4,vacated=2,entered=2),
                             dict(voxel=2,track='b',cls=7,vacated=1,entered=0)]
