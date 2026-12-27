import numpy as np
import pytest
from tools.eval import window_v322 as module


def test_anisotropic_grid_stays_equivariant():
    direct = np.array([[3.,4.]])
    long = np.array([[2.,-.5]])
    shape = np.diag([module.FLOOR,5*module.FLOOR])[None]
    speed,w = module.resolution(shape,np.array([.2]),direct,long,.5)
    np.testing.assert_allclose(w,[1.])
    np.testing.assert_allclose(speed['narrow'],long)
    np.testing.assert_allclose(speed['reverse'],direct)
    np.testing.assert_allclose(speed['tensor'],[[2.,3.1]])
    r = np.array([[.6,-.8],[.8,.6]])
    turned,_ = module.resolution(r@shape@r.T,np.array([.2]),direct@r.T,long@r.T,.5)
    for k,original in speed.items():
        np.testing.assert_allclose(turned[k],original@r.T,atol=1.e-12)


def test_ledger_only_uses_issued_forecasts_and_ages_out():
    short = np.array([[0.,1.],[2.,1.]])
    long = np.array([[2.,1.],[0.,1.]])
    true = np.array([[2.,1.],[2.,1.]])
    issued = np.ones(2,dtype=bool)
    history = module.Ledger(2)
    for j in range(7):
        history = history.update(np.arange(2),np.eye(2),true,.5,short,long,issued)
        assert np.all(history.statistics[:,2]==sum(min(k,4) for k in range(1,j+1)))
        if j==0:
            np.testing.assert_allclose(history.estimate(.3),[.3,.3])
        else:
            assert history.estimate(0.)[0]>.96
            assert history.estimate(1.)[1]<.04
    reset = history.update(np.array([-1,0]),np.eye(2),np.zeros_like(true),.5,short,long,~issued)
    assert not reset.statistics[0].any() and not reset.valid[0].any()
    assert reset.estimate(.4)[0]==pytest.approx(.4)


def test_variable_gaps_rotation_and_future_blindness():
    r = np.array([[0.,-1.],[1.,0.]])
    short = np.array([[0.,0.]])
    long = np.array([[2.,0.]])
    v = np.array([True])
    h = module.Ledger(1).update(np.array([0]),np.eye(2),short,.4,short,long,v)
    h = h.update(np.array([0]),r,long@r.T,.6,short,short,~v)
    np.testing.assert_allclose(h.statistics,[[1.44,1.44,1.]])
    h = h.update(np.array([0]),r,long@r.T@r.T,.4,short,short,~v)
    np.testing.assert_allclose(h.statistics,[[5.44,5.44,2.]])
    h = h.update(np.empty(0,dtype='i8'),r,short[:0],.4,short[:0],short[:0],v[:0])
    assert h.statistics.shape==(0,3)
