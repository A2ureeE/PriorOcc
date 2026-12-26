"""Vehicle support is a count of distinct instances and visits, not independent voxel samples."""
import numpy as np
import pytest

from tools.eval import context_v163 as ctx
from tools.eval import support_v163 as support


def box(x=0.):
    return dict(rotation=[1., 0., 0., 0.], translation=[x, 0., 0.], size=[2., 4., 2.])


def test_width_length_padding_and_overlap():
    a = {'t': box()}
    world = np.array([[1.8, 0., 0.], [0., 1.1, 0.], [3., 0., 0.]])
    assert support.assign(world, a) == ({'t': 1}, 2, 0)
    assert support.assign(world, ctx.expanded(a)) == ({'t': 2}, 1, 0)
    assert a['t']['size'] == [2., 4., 2.]
    assert support.assign(world, {'a': box(), 'b': box(2.)}) == ({'a': 0, 'b': 1}, 1, 1)
    assert support.assign(world, {}) == ({}, 3, 0)


def test_repeat_exposure_and_incomplete_matching():
    frames = [dict(scene='a', anchor=i == 1, voxels=11, matched=7, multiple=1, unmatched=3)
              for i in range(3)]
    tracks = [dict(track='a', voxels=18, active_frames=3), dict(track='b', voxels=3, active_frames=1),
              dict(track='c', voxels=0, active_frames=0)]
    result = support.aggregate(frames, tracks)
    assert (result['boxed_tracks'], result['active_tracks'], result['visits']) == (3, 2, 4)
    assert result['top_fraction'] == pytest.approx(18/33)
    assert result['matched_fraction'] == pytest.approx(21/33)
    assert result['anchor_voxels'] == 11
    tracks[0]['voxels'] = 10
    with pytest.raises(ValueError, match='Lost or double-counted'):
        support.aggregate(frames, tracks)


def test_empty_scope_retains_frame_counts():
    frames = [dict(scene='a', anchor=True, voxels=0, matched=0, multiple=0, unmatched=0)]
    values = support.aggregate(frames, [])
    assert values['frames'] == 1 and values['active_tracks'] == values['active_scenes'] == 0
    assert values['matched_fraction'] is None and values['top_fraction'] is None


def test_coexposure_uses_same_frame():
    rows = [dict(index=i, category=c, voxels=n) for i, row in enumerate([(0, 1, 7), (3, 1, 4), (1, 2, 0)])
            for c, n in zip(('bus', 'car', 'truck'), row)]
    result = ctx.coexposure(rows)
    assert result == dict(frames=3, joint_frames=1, truck_on_joint_frames=4, bus_on_joint_frames=3)
    with pytest.raises(ValueError):
        ctx.coexposure(rows[:-1])
