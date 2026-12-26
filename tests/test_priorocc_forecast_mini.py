import numpy as np
from tools.eval import forecast_priorocc_mini as f


def test_strict_three_frame_anchors_never_cross_scenes_or_bad_timestamps():
    scenes = ['a']*8 + ['b']*7
    t = np.arange(15) * .5
    assert f.valid_anchors(scenes, t) == [2,3,10]
    t[13] += .4
    assert f.valid_anchors(scenes, t) == [2,3]


def test_ego_extrapolation_uses_inverse_sampling_and_does_not_wrap_boundaries():
    volume = np.full((12,12,2), 17, dtype=np.uint8)
    volume[9,4] = 4
    volume[1,1] = 7
    delta = np.eye(4)
    delta[0,3] = -.8
    now = f.warp(volume, f.planar(delta))
    assert (now[7,4] == 4).all() and not (now == 7).any()
    assert (now[-2:] == 17).all()
    np.testing.assert_array_equal(volume, f.warp(volume, np.eye(3)))
    rotated = f.warp(volume, np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]))
    assert (rotated[7,9] == 4).all()


def test_causal_motion_recovers_moving_object_and_static_background():
    frames = np.full((3,32,32,4), 17, dtype=np.uint8)
    frames[:, :, :, 0] = 11
    for i, x in enumerate([8,10,12]):
        frames[i, x:x+3, 10:13, 1:3] = 4
    frames[-1, 1:3, 1:3, 0] = 17
    seq = f.forecast(frames, [np.eye(4), np.eye(4)])
    assert (seq['memory'][0][1:3,1:3,0] == 11).all()
    for k in range(1,5):
        pred = seq['motion'][k]
        assert (pred[12+2*k:15+2*k,10:13,1:3] == 4).all()
        assert (pred == 4).sum() == 18
        assert (pred[:,:,0] == 11).all()
