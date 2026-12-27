import numpy as np
import pytest
import torch

from tools.eval import coverage_v197 as cov, registration_v197 as reg, depth_edges_v197 as edges


def camera():
    return np.tile(np.array([[1234., 0., 804.], [0., 1287., 444.], [0., 0., 1.]]), (6, 1, 1))


@pytest.mark.parametrize('mode,height,crop', [('full', 256, 0), ('center', 396, 70), ('bottom', 396, 140)])
def test_effective_intrinsic_maps_optical_centres_and_pixel_edges(mode, height, crop):
    k = camera()
    scaled = cov.camera_grid(k, mode)
    points = np.array([[.2, -.3, 3.], [1., .2, 8.], [0., 0., 5.]])
    uv = points @ k[0].T
    expected = (uv[:, :2]/uv[:, 2:] + .5)*np.array([704/1600, height/900]) - [.5, crop+.5]
    actual = points @ scaled[0].T
    np.testing.assert_allclose(expected, actual[:, :2]/actual[:, 2:])
    assert np.array_equal(k, camera())


def test_sensor_world_transform_and_visible_projection():
    m = reg.pose(dict(rotation=[.5, .5, .5, .5], translation=[11, -2, 1]))
    xyz = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    np.testing.assert_allclose(reg.transform(m, xyz), [[11, -1, 1], [11, -2, 2], [12, -2, 1]])
    with pytest.raises(ValueError):
        cov.camera_grid(camera(), 'unregistered')
    poses = np.tile(np.eye(4), (6, 1, 1))
    pts = np.array([[0., 0., .99], [0., 0., 1.], [0., 0., 45.], [0., -1., 4.]])
    assert cov.in_image(pts, poses, cov.camera_grid(camera(), 'full')).tolist() == [False, True, False, True]
    assert cov.in_image(pts, poses, cov.camera_grid(camera(), 'bottom')).tolist() == [False, True, False, False]


def test_nearest_depth_independent_of_scan_order_and_sensor_z_not_range():
    poses = np.tile(np.eye(4), (6, 1, 1))
    k = cov.camera_grid(camera(), 'full')
    pts = np.array([[.2, 0., 4.], [.1, 0., 2.], [0., 0., .99], [0., 0., 45.]])
    result = reg.nearest_depth(pts, poses, k)
    assert np.array_equal(result, reg.nearest_depth(pts[::-1], poses, k))
    assert result.max() == 2. and (result > 0).sum() == 6
    assert reg.bins(np.array([0., 1., 1.49, 1.5, 44.99])).tolist() == [-1, 0, 0, 1, 87]


def test_floating_edge_reassignment_explained():
    K = np.eye(3)
    xy = (16/.44)-.5
    equal = np.array([[xy*3, 0., 3.], [xy*5, 0., 5.]])
    a, b = equal.copy(), equal.copy()
    a[0, 0] += .000001
    b[0, 0] -= .000001
    a, b = [np.vstack([points, [0., 0., 2.]]) for points in (a, b)]
    diff = edges.changed(edges.projection(a, K), edges.projection(b, K))
    assert len(diff) == 1 and diff[0]['reason'] == 'image_cell_boundary'
    assert diff[0]['target_changed'] == 1


def test_first_invisible_hit_must_block_visible_background():
    y = torch.full(cov.SHAPE, 17, dtype=torch.uint8)
    visible = torch.zeros_like(y, dtype=torch.bool)
    y[100, 100, 2] = 4
    y[100, 100, 3] = 7
    visible[100, 100, 3] = True
    pts = torch.zeros((1, 2, 16, 44, 3))
    pts[:, 1, :, :, 2] = .4
    _, c, _, ids, _, _ = cov.first_surfaces(pts, y, visible)
    assert not len(ids) and (c == -1).all()
    visible[100, 100, 2] = True
    _, c, _, ids, _, _ = cov.first_surfaces(pts, y, visible)
    assert len(ids) == 4*16*44 and len(np.unique(ids)) == 1 and (c == 4).all()


def test_box_metric_counts_an_instance_once_and_disambiguates_by_class():
    owner = np.array([-1, 0, 0, 1, 2])
    labels = np.array([7, 7, 4])
    actual = cov.objects(owner, [0, 1, 2, 2, 3, 4], labels, (7,))
    assert actual == {0, 1}
    boxes = dict(boxes=3, visible={0, 1}, in_frame={0, 1}, first_covered={0, 1})
    reference = dict(boxes, first_covered={1, 2})
    r = cov.movement(boxes, reference)
    assert r['first_covered'] == 2 and r['lost'] == r['gained'] == 1
