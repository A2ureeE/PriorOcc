import numpy as np

from tools.eval import trajectory_v329 as poses
def frame(x, y=0., z=0.):
    m = np.eye(4)
    m[:2, [0,1,3]] = poses.base.ego.integrate(np.array([x,y,z]))[:2]
    return m


def test_rate_pose_equivalence_for_constant_velocity():
    d = np.stack([frame(-1.2,.12,.05),frame(-1.2,.12,.05)])
    data = poses.paths(d,[.5,.5])
    for m in poses.MODES:
        np.testing.assert_array_equal(data[m].delta,d[1])
        np.testing.assert_allclose(data[m].forecast,data['original'].forecast,atol=1.e-12)


def test_decay_reduces_longitudinal_displacement_and_preserves_yaw():
    d = np.stack([frame(-2.,0.,-.1),frame(-3.,0.,-.15)])
    a = poses.paths(d,[.5,.5])
    first,second = (a[k].forecast for k in ('consistent','limited'))
    np.testing.assert_allclose(first[:,:2,:2],second[:,:2,:2],atol=1.e-12)
    assert np.linalg.norm(second[-1,:2,2])<np.linalg.norm(first[-1,:2,2])
    for m in poses.paths(d,[0.,.5]).values():
        np.testing.assert_array_equal(m,d[-1])


def test_deceleration_allows_stop_but_does_not_invent_reversal():
    d = np.array([frame(-3.),frame(-1.25)])
    a = poses.paths(d,[.5,.5])['limited'].forecast
    assert (np.diff(a[:,0,2])<=0.).all()
    assert a[-1,0,2]==a[-2,0,2]
