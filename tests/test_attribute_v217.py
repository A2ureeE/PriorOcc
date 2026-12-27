from types import SimpleNamespace
import numpy as np
import pytest

from tools.eval import attribute_v217 as audit, bench_quick_v217 as bench


def test_distance_attribution_equals_iou_change_even_with_empty_unions():
    rng = np.random.default_rng(217)
    a = rng.integers(0,1000,size=(5,4,18,18))
    a[...,2,:] = 0
    a[...,3,:] = 0
    a[...,2] = 0
    a[...,3] = 0
    b = np.roll(a,1,-1)
    tt,ff,t,f,gt = audit.decomposition(a,b)
    def score(x):
        tp,y,fp = audit.pieces(x.sum(1))
        return 100.*tp/np.maximum(1,y+fp)
    np.testing.assert_allclose((tt+ff).sum(1),score(b)-score(a),atol=1.e-10)
    np.testing.assert_array_equal(t,(audit.pieces(b)[0]-audit.pieces(a)[0]))
    assert (gt[...,2:4]==0).all() and (t[...,2:4]==0).all()
    b[0,0,2,0]+=1
    with pytest.raises(ValueError):
        audit.decomposition(a,b)


def test_location_of_false_positive_loss_and_hit_gain_are_separate():
    a = np.zeros((4,18,18),np.int32)
    a[1,7,17] = 3
    a[2,17,7] = 2
    b = a.copy()
    b[1,7,17],b[1,7,7] = 0,3
    b[2,17,7],b[2,17,17] = 0,2
    tt,ff,t,f,gt = audit.decomposition(a,b)
    assert tt[1,7]==80. and ff[2,7]==20.
    assert t[1,7]==3 and f[2,7]==-2 and gt[:,7].sum()==3


def test_matched_timing_and_held_scene_batch():
    ds = SimpleNamespace(scenes=['a']*6+['b']*3,indices=list(range(10,19)))
    assert bench.batch_indices(ds,4,4)==[12,13,14,15]
    assert bench.batch_indices(ds,6,3)==[16,17,18]
    with pytest.raises(ValueError):
        bench.batch_indices(ds,7,4)
    rows = [dict(phase='lift',mode=m,scene='a',frame=5,trial=t,ms=v,extra_peak_mib=1.)
            for t in range(3) for m,v in [('native',2.),('top2',1.)]]
    result = bench.summarize(rows)
    assert result[1]['median_speed_ratio']==2.
    with pytest.raises(ValueError,match='Unmatched'):
        bench.summarize(rows[:-1])
