import numpy as np
import pytest

from tools.eval import lifetime_v320 as track


def rotation(a):
    c,s = np.cos(a), np.sin(a)
    return np.array([[c,-s],[s,c]])


def test_moments_match_moving_least_squares_without_fixed_frame():
    model = track.Chain(1)
    xy = np.zeros((1,2))
    t = np.zeros(1)
    for dt, theta, v in zip((.3,.4,.8,.45),(.5,.2,.1,.01),([3,5],[4,4],[2,6],[3,2])):
        r = rotation(theta)
        u = np.array([v],dtype=float)
        xy = np.concatenate([xy@r.T - u*dt, np.zeros((1,2))])
        t = np.r_[t-dt,0.]
        model, pred, _ = model.update(u,np.array([0]),r,dt)
        expected = np.linalg.lstsq(np.stack([t, np.ones(len(t))],1), xy, rcond=None)[0][0]
        np.testing.assert_allclose(pred['linear'][0], expected, atol=1.e-12)
        np.testing.assert_allclose(pred['chord'][0], xy[0]/t[0])


def test_stationary_or_constant_speed_with_changing_camera():
    model = track.Chain(2)
    v = np.array([[3.,-2.],[0.,0.]])
    for j in range(7):
        r = rotation(0.071*j)
        v = v @ r.T
        model, pred, _ = model.update(v, np.arange(2), r, .51)
        assert tuple(pred)==track.MODES
        for estimate in pred.values():
            np.testing.assert_allclose(estimate, v, atol=1.e-12)
    assert model.long.mass.tolist() == [8.,8.]


def test_dropout_and_aging():
    m = track.Chain(1)
    for u in (1.,2.,3.):
        m, _, _ = m.update(np.array([[u,0.]]),np.array([0]),np.eye(2),.5)
    assert m.count[0]==2 and m.short.mass[0]<m.long.mass[0]
    m, pred, r = m.update(np.zeros((1,2)),np.array([-1]),np.eye(2),.5)
    assert r[0] == 0. and m.count[0]==0 and not m.errors.any()
    for estimate in pred.values():
        assert not estimate.any()
    empty = track.Chain(0)
    m, pred, r = empty.update(np.zeros((1,2)),np.array([-1]),np.eye(2),.5)
    assert not r.any()
    with pytest.raises(ValueError):
        m.update(np.ones((2,2)),np.array([0,0]),np.eye(2),.5)
