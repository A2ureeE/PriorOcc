import numpy as np
import pytest
from tools.eval import replay_v172 as check
from tools.eval.twist_v172 import motion


def test_new_ego_uses_previous_measured_map_and_no_startup_information():
    poses = np.repeat(np.eye(4)[None,None],6,axis=0).reshape(3,2,4,4)
    poses[1:,1,0,3] = -2.
    poses[-1,0,0,3] = -1.
    data = check.train.ar.adapter.StudentInputs(('cold','one','two'),None,None,(1,2),
                 poses,np.array([[0.,0.],[0.,.5],[.5,.5]]))
    image = np.zeros((3,1))
    history = np.ones((2,1))
    for mode in check.MODES:
        it = check.Observation(data,mode).observations(image,history,motion.extrapolate)
        first,one,two = list(it)
        assert first[2] and not one[2] and not two[2]
        np.testing.assert_array_equal(first[1],np.eye(4))
        np.testing.assert_array_equal(one[1],poses[1,1])
        np.testing.assert_array_equal(two[1].delta,poses[-1,-1])
        np.testing.assert_array_equal(two[1].forecast[0],np.eye(3))
        if mode=='decay':
            # -4 m/s at the midpoint, -4 m/s^2 over the last quarter
            # second, then a half second acceleration half-life.
            dt = 2./10000
            t = (np.arange(10000)+.5)*dt
            distance = -5.*2. + dt*np.sum((2.-t)*(-4.)*np.exp2(-t/.5))
            np.testing.assert_allclose(two[1].forecast[4,0,2],distance,atol=1.e-6)
    with pytest.raises(ValueError):
        check.Observation(data,'label')


def test_identity_counts():
    assert check.compare(check.REF,'acceleration')==dict.fromkeys(range(5),0)
