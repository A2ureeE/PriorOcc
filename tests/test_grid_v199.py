from types import SimpleNamespace
import numpy as np
import pytest
import torch

from tools.eval import grid_v199 as g, coverage_v199 as cov


def synthetic():
    K = np.tile(np.array([[1250., 0., 798.5], [0., 1250., 448.5], [0., 0., 1.]]), (6, 1, 1))
    R = np.tile(np.eye(4), (6, 1, 1))
    R[:, :3, :3] = [[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]]
    R[:, 2, 3] = 1.7
    K[4, 0, 0] = K[4, 1, 1] = 801.
    return K, R


@pytest.mark.parametrize('mode', cov.EXPERIMENT)
def test_monotone_bounds_and_reprojection(mode):
    k, s2e = synthetic()
    ds = SimpleNamespace(_s2e=s2e[None].astype('f4'),
                         _k=cov.reg.intrinsics(k, 'full')[None].astype('f4'))
    raw = dict(K=k, s2e=s2e)
    edges, spec = cov.geometry(ds, 0, raw, mode)
    assert edges.shape == (6, 17) and np.all(np.diff(edges) > 0)
    if mode not in ('center', 'bottom'):
        np.testing.assert_array_equal(edges[:, [0, -1]], np.tile([0., 900.], (6, 1)))
    if mode not in g.BASELINES:
        assert np.diff(edges, axis=1).min() < 36.4
    result = cov.inverse_error(raw, edges, spec, mode.startswith('angular_'))
    assert result['row_number'] < .0001 and result['camera_z_m'] < .0001
    assert result['x_px'] < .002 and result['y_px'] < .002


def test_local_quadrants_do_not_borrow_an_adjacent_rows_pitch():
    k, s = synthetic()
    edges = g.edges(k, s, 'band')
    y = g.vertical_samples(k, edges)
    np.testing.assert_allclose(y[1]-y[0], .25*np.diff(edges))
    np.testing.assert_allclose(y[2]-y[1], .25*np.diff(edges))
    assert abs((y[1, 0, 2]-y[1, 0, 1])*.25-(y[2, 0, 1]-y[1, 0, 1])) > 3
    angular = g.vertical_samples(k, edges, True)
    assert np.max(np.abs(y-angular)) > .5
    assert (angular[0] > edges[:, :-1]).all() and (angular[2] < edges[:, 1:]).all()


def test_horizon_follows_optical_axis_in_ego_reference():
    k, s = synthetic()
    h = g.horizon(k, s)
    assert np.all(h == 449.)
    s[:, 2, 2] = -.05
    h = g.horizon(k, s)
    ray_y = (h-.5-k[:, 1, 2])/k[:, 1, 1]
    np.testing.assert_allclose(s[:, 2, 1]*ray_y+s[:, 2, 2], 0., atol=1.e-12)
    with pytest.raises(ValueError):
        g.edges(k, s, 'learned')
    s[:, 2, 1] = 0
    with pytest.raises(ValueError):
        g.horizon(k, s)


@pytest.mark.parametrize('mode', g.BASELINES)
def test_straight_grids_match_the_independent_v197_depth_projection(mode):
    k, s = synthetic()
    bounds = g.edges(k, s, mode)
    points = np.random.default_rng(197).uniform([1., -12., -2.], [46., 12., 7.], (10000, 3))
    nearest = cov.reg.nearest_depth(points, s, cov.cov.camera_grid(k, mode))
    assert np.array_equal(nearest, g.depths(points, s, k, bounds))


@pytest.mark.parametrize('mode', g.CANDIDATES)
def test_original_lidar_returns_land_in_own_nonuniform_row(mode):
    k, s = synthetic()
    edges = g.edges(k, s, mode)
    y = g.vertical_samples(k, edges)[1, 0]
    z = np.arange(16)+1.
    xyz = np.column_stack((np.zeros(16), (y-.5-k[0, 1, 2])/k[0, 1, 1]*z, z))
    world = cov.reg.transform(s[0], xyz)
    result = g.depths(world, s, k, edges)
    np.testing.assert_allclose(result[0].max(axis=1), z)
    assert np.isneginf(g.row_coordinates(edges[0], -1.))
    assert np.isposinf(g.row_coordinates(edges[0], 901.))
    np.testing.assert_allclose(g.row_coordinates(edges[0], y), np.arange(16)+.5)


def test_explicit_uniform_quadrants_match_reference_under_occlusion():
    k, s = synthetic()
    raw = dict(K=k, s2e=s)
    ds = SimpleNamespace(_s2e=s[None].astype('f4'),
                         _k=cov.reg.intrinsics(k, 'full')[None].astype('f4'))
    grid, spec = cov.geometry(ds, 0, raw, 'bottom')
    rng = np.random.default_rng(199)
    gt = torch.as_tensor(np.where(rng.random(cov.cov.SHAPE) < .9, 17, 4).astype('u1'))
    valid = torch.as_tensor(rng.random(cov.cov.SHAPE) < .8)
    previous = cov.cov.first_surfaces(spec[0], gt, valid)
    actual = cov.hits(spec, gt, valid)
    for new, old in zip(actual, previous):
        assert np.array_equal(new, old)
