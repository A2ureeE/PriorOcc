import numpy as np
import pytest

from tools.eval import coordinate_v328 as method


def frame(x, y=0., z=0.):
    m = np.eye(4)
    m[:2, [0, 1, 3]] = method.ego.integrate(np.array([x, y, z]))[:2]
    return m


def test_identity_and_constant_twist():
    gaps = np.array([.47, .53])
    for velocity in ([0., 0., 0.], [-7., .3, .25]):
        v = np.array(velocity)
        d = np.array([frame(*(v*s)) for s in gaps])
        expected = np.stack([method.ego.integrate(v*j*.5) for j in range(5)])
        for name in method.MODES:
            r = method.pose(d, gaps, name)
            np.testing.assert_allclose(r.forecast, expected, atol=1.e-12)
            np.testing.assert_array_equal(r.delta, d[-1])


def test_mirror_and_current_frame():
    d = np.array([frame(-3., .15, .1), frame(-2., -.25, .2)])
    reflect = np.diag([1., -1., 1., 1.])
    gaps = [.4, .6]
    for key in method.MODES:
        a = method.extrapolate(d, gaps, key)
        b = method.extrapolate(reflect@d@reflect, gaps, key)
        np.testing.assert_allclose(reflect[:3,:3] @ a @ reflect[:3,:3], b, atol=1.e-12)
        np.testing.assert_array_equal(a[0], np.eye(3))


def test_brake_uses_exact_partial_time_and_preserves_measured_yaw():
    # -6, -4 m/s with +4 m/s^2. Current speed is -3. Stops after .75 s.
    d = np.stack([frame(-3.), frame(-2.)])
    a = method.extrapolate(d, [.5, .5], 'brake')
    np.testing.assert_allclose(a[:,0,2], [0.,-1.,-1.125,-1.125,-1.125])
    d = np.stack([frame(-3., 0., .05),frame(-2., 0., .1)])
    for key,yaw in [('brake',.4),('present',.5),('full',.9)]:
        transform = method.extrapolate(d, [.5, .5], key)[4]
        np.testing.assert_allclose(transform[:2,:2], method.ego.rotation(yaw), atol=1.e-12)


def test_startup_and_invalid_inputs():
    d = np.array([frame(0.),frame(-3.)])
    np.testing.assert_array_equal(method.pose(d,[0.,.5],'present'),d[1])
    with pytest.raises(ValueError):
        method.extrapolate(d,[.3,.7],'label')
    with pytest.raises(ValueError):
        method.extrapolate(d,[.3,1.7],'resolved')
