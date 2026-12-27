import numpy as np
import pytest
from tools.eval import twist_v172 as t, probe_v172 as study


def step(v,duration=.5):
    d = t.motion.integrate(np.asarray(v)*duration)
    out = np.eye(4)
    out[:2,:2] = d[:2,:2]
    out[:2,3] = d[:2,2]
    return out


def test_incidence_and_prefix():
    v = [-4.,.3,.2]
    obs = [step(v,.4),step(v,.6)]
    history = [.4,.6]
    np.testing.assert_allclose(t.log_se2(t.motion.fc.planar(obs[0])),np.array(v)*.4,atol=1.e-8)
    base,x = t.features(obs,history)
    np.testing.assert_allclose(base,t.HORIZONS[:,None]*np.array(v)[None,:])
    np.testing.assert_allclose(x,0.,atol=1.e-14)
    truth = t.motion.predict(obs,history,'rate')
    for kwargs in ({},{'decay':True},{'curvature':True}):
        np.testing.assert_allclose(t.bounded_arc(obs,history,**kwargs),truth,atol=1.e-12)
    with pytest.raises(ValueError):
        t.history(obs*2,history*2)
    with pytest.raises(ValueError):
        study.observed([None]*4)


def test_stop_and_stay():
    for decay in [False,True]:
        forecast = t.bounded_arc([step([-4.,0,0]),step([-2.,0,0])],[.5,.5],decay=decay)
        assert np.max(np.diff(forecast[:,0,2]))<=0.
        assert forecast[-1,0,2]==forecast[-2,0,2]
    np.testing.assert_allclose(t.bounded_arc([np.eye(4)]*2,[.5,.5]),np.eye(3)[None,:,:].repeat(5,0))


def test_symmetry_of_fitted_twist():
    gaps = [.5,.5]
    left = [step([-5.,.1,.2]),step([-4.,-.2,.25])]
    s = np.diag([1,-1,1,1])
    right = [s@d@s for d in left]
    x = [t.features(left,gaps)]*3
    fit = t.fit(x,[t.motion.predict(left,gaps,'rate')[1:]]*3,['a','b','c'])
    np.testing.assert_allclose(fit.coef,0.,atol=1.e-11)
    custom = t.Estimate(np.ones_like(fit.scales),np.random.default_rng(102).normal(size=fit.coef.shape))
    s = s[:3,:3]
    np.testing.assert_allclose(custom.predict(right,gaps),s@custom.predict(left,gaps)@s)
    with pytest.raises(ValueError):
        t.fit(x,[None]*3,['a']*3)


def test_missing_dense_pose_no_interpolation():
    times = np.arange(61)*50000
    poses = np.stack([step([-4,0,0],i*5.e-2) for i in range(61)])
    row = list(study.dense_rows((times,poses)))
    assert len(row)==1
    np.testing.assert_allclose(t.motion.predict(*row[0][0],'rate')[1:],row[0][1])
    assert not list(study.dense_rows((np.delete(times,10),np.delete(poses,10,axis=0))))
