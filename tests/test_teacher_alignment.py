import numpy as np
import pytest
import torch

from tools.eval import audit_teacher_alignment as audit


def test_projection_accounts_for_pixel_centres_and_time_offset():
    ref = dict(rotation=[1, 0, 0, 0], translation=[100, 100, 0])
    capture = dict(ref, translation=[101, 100, 0])
    calib = dict(rotation=ref['rotation'], translation=[0, 1, 0],
                 camera_intrinsic=[[100., 0, 799.5], [0, 100., 449.5], [0, 0, 1]])
    k, pose = audit.camera_matrices(calib, capture, ref, (1600, 900))
    np.testing.assert_allclose(pose[:3, 3], [1., 1., 0.])
    xyz = np.array([[1., 1., 2.], [3., 1., 2.]])
    error = audit.reprojection(xyz, np.array([0, 0]), k[None], pose[None],
                               np.array([[351.5, 127.5], [395.5, 127.5]]))
    np.testing.assert_allclose(error, 0., atol=1e-10)
    audit.check_resize()


def test_ignored_mass_and_equal_support_shifts():
    hard = torch.zeros(6, 19, 32, 88, dtype=torch.uint8)
    hard[:, 10] = 64  # sky
    hard[0, 10, :2, :2] = 0
    hard[0, 11, :2, 0] = 64
    hard[0, 0, :2, 1] = 64
    coarse = audit.maps(hard)[16]
    values = audit.scores(coarse[0, 0, :2], 7, 256)
    np.testing.assert_array_equal(values, [2, 1, 0, 0, .5, .5, 0])
    z = dict(x=np.array([3, 4, 83, 84]), y=np.array([4, 4, 27, 27]),
             inside=np.ones(4, bool), centre=np.ones(4, bool), lidar=np.ones(4))
    shifts = [r for r in audit.controls(z, 16, np.zeros(4, bool)) if r[0] == 'interior']
    assert len(shifts) == 25
    for _, use, dx, dy, _, _ in shifts:
        assert use.tolist() == [False, True, True, False]
        assert np.all((z['x'][use]//2 + dx >= 0) & (z['x'][use]//2 + dx < 44))
        assert np.all((z['y'][use]//2 + dy >= 0) & (z['y'][use]//2 + dy < 16))
    with pytest.raises(ValueError, match='mass'):
        audit.maps(hard*0)


def test_boxes_count_once_and_endpoint_offsets_use_physical_axes():
    box = dict(class_id=7, translation=[0., 0., 0.], rotation=[1., 0., 0., 0.],
               size=[.2, .5, .4])
    xyz = np.array([[.2, 0., 0.], [0., .2, 0.]])
    np.testing.assert_array_equal(audit.associated(xyz, np.array([7, 7]), {'x': box}), [True, False])
    counts = audit.box_offsets(xyz, np.eye(4), [box, box])
    assert counts[0] == 2 and counts[1] == 1 and counts[-2] == 2
    labels = np.full((5, 5, 5), 17, dtype=np.uint8)
    labels[2, 2, 1] = 7
    points = (np.array([[2., 2., 2.], [0., 0., 0.]]) + .5)*.4 + [-40., -40., -1.]
    np.testing.assert_array_equal(audit.endpoint_offsets(points, labels, 7), [1,0,0,0,0,0,0,1])
