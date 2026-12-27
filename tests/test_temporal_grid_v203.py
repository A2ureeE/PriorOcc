import numpy as np
import pytest

from tools.eval import coverage_v203 as study, temporal_grid_v203 as motion


def xyz_pose(x=0., y=0., angle=0.):
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    pose[:2, 3] = (x, y)
    return pose


def box(x=0., y=0., c=4, angle=0., half=(1., .9, 1.5)):
    return motion.Box(c, xyz_pose(x, y, angle), np.array(half))


def index(x, y=100, z=3):
    return np.ravel_multi_index((x, y, z), motion.SHAPE)


def frame(token, prev, ego_x, obj_x, stamp):
    return motion.Frame(token, prev, stamp, 'train', xyz_pose(ego_x),
                        np.full(motion.SIZE, 255, 'u1'), np.full(motion.SIZE, -1, 'i4'),
                        {0: box(obj_x)}, {}, {})


def test_stagger_interlaces_interior_quadrants_without_cropping():
    base = np.tile(np.arange(17, dtype=np.float64), (6, 1))
    a, b = [motion.stagger(base, sign*.125) for sign in (-1, 1)]
    for grid in (a, b):
        np.testing.assert_array_equal(grid[:, [0, 16]], base[:, [0, 16]])
    centres = np.sort([grid[0, 5]+q*(grid[0, 6]-grid[0, 5]) for grid in (a, b) for q in (.25, .75)])
    np.testing.assert_allclose(centres, 5+np.array([.125, .375, .625, .875]))
    with pytest.raises(ValueError):
        motion.stagger(base, .9)


def test_full_rigid_transport_respects_rotation_and_both_vehicle_poses():
    old, new = box(4., 2.), box(6., 2., angle=np.pi/2)
    one = xyz_pose(2., -1., angle=np.pi/2)
    two = xyz_pose(-1., 1.)
    local = np.array([.5, .4, .25, 1.])
    p = np.linalg.inv(one) @ old.pose @ local
    actual = motion.rigid_map(one, two, old, new) @ p
    np.testing.assert_allclose(actual, np.linalg.inv(two) @ new.pose @ local, atol=1.e-12)
    with pytest.raises(ValueError):
        motion.rigid_map(one, two, old, box(c=7))


def test_wrong_registration_can_still_match_label_and_instance():
    old, now = frame('a', '', 0., 12., 100), frame('b', 'a', .8, 13.6, 500100)
    old.label[index(120)] = 11
    now.label[[index(118), index(120)]] = 11
    old.label[index(130)] = 4
    old.owner[index(130)] = 0
    for i in (128, 130, 132):
        now.label[index(i)] = 4
        now.owner[index(i)] = 0
    maps, moving, stats, shift = motion.transport(old, now)
    assert shift == .8 and moving[index(132)]
    assert maps['index'][index(120)] == index(120)
    assert maps['ego'][index(120)] == maps['rigid'][index(120)] == index(118)
    assert maps['index'][index(130)] == index(130)
    assert maps['ego'][index(130)] == index(128)
    assert maps['rigid'][index(130)] == index(132)
    assert stats['index', 'static']['wrong_voxel'] == 1
    assert stats['ego', 'static']['wrong_voxel'] == 0
    assert stats['ego', 'moving']['wrong_voxel'] == 1
    assert stats['rigid', 'moving']['wrong_voxel'] == 0
    now.owner[index(132)] = 7
    assert motion.transport(old, now)[0]['rigid'][index(130)] == -1


@pytest.mark.parametrize('field,value', [('prev', 'nope'), ('scene', 'other'), ('clock', 2500000)])
def test_no_gap_crossing_or_future_frame(field, value):
    old, now = frame('a', '', 0., 3., 100), frame('b', 'a', .5, 4., 500100)
    setattr(now, field, value)
    with pytest.raises(ValueError):
        motion.transport(old, now)


def test_reject_unassigned_and_ambiguous_labels():
    ids = np.array([index(100), index(103), index(109), index(120)])
    label = np.full(motion.SIZE, 255, dtype='u1')
    label[ids] = [4, 4, 7, 4]
    boxes = {1: box(0.), 2: box(.7), 3: box(3.8)}
    owners = motion.owners(ids, label, np.eye(4), boxes)
    assert owners[ids].tolist() == [-2, 2, -1, -1]


def test_lidar_point_ids_use_nearest_valid_depth_once():
    k = np.tile(np.array([[1200., 0., 800.], [0., 1200., 450.], [0., 0., 1.]]), (6, 1, 1))
    s = np.tile(np.eye(4), (6, 1, 1))
    points = np.array([[0, 0, .8], [0, 0, 10.], [0, 0, 2.], [0, 0, 45.]])
    bounds = np.tile(np.linspace(0., 900., 17), (6, 1))
    z, ids = motion.returns(points, s, k, bounds)
    assert int((z > 0).sum()) == 6 and z.max() == 2 and ids.tolist() == [2]
    assert np.array_equal(z, motion.grid.depths(points, s, k, bounds).ravel())


def test_voxel_novelty_does_not_double_count_the_same_object():
    now = frame('a', '', 0., 4., 1000)
    ids = np.array([index(110), index(111)])
    now.label[ids] = 4
    now.owner[ids] = 0
    result = study.vector(now, now.owner >= 0, ids)
    assert result[motion.GROUPS.index('dyn8')] == 2
    assert result[motion.GROUPS.index('moving_instances')] == 1


def test_marginal_exposure_is_a_required_control():
    repeated = np.array([[4], [4], [3], [5]])
    complementary = np.array([[4], [4], [1], [7]])
    table = {('a', 'a'): repeated, ('a', 'b'): complementary, ('b', 'b'): repeated, ('b', 'a'): complementary}
    values = study.paired(table, 'a', 'b', 1)
    assert values.ravel().tolist() == [8, 8, 10, 14, 7, 7]
    table['a', 'b'] = complementary+1
    with pytest.raises(ValueError):
        study.paired(table, 'a', 'b', 0)
