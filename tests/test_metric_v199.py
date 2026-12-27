import numpy as np
import pytest

from tools.eval import metric_v199 as m


def camera():
    k = np.array([[1271., 0., 799.], [0., 1280., 481.], [0., 0., 1.]])
    R = np.array([[0., 0., 1., 1.35], [-1., 0., 0., -.24], [0., -1., 0., 1.5], [0., 0., 0., 1.]])
    return k, R


def test_depth_prefix_is_identical_to_enumerating_all_legal_distances():
    K, pose = camera()
    w = m.weights(K, pose)
    for y in (0, 75, 214, 380, 470, 566, 790, 899):
        uv = np.column_stack((m.X-.5, np.full(44, y), np.ones(44)))
        direction = (uv @ np.linalg.inv(K).T) @ pose[:3, :3].T
        points = pose[:3, 3]+direction[:, None, :]*m.DEPTH[None, :, None]
        keep = ((points >= m.LOW) & (points < m.HIGH)).all(-1)
        expected = (keep*(m.DEPTH[None]/K[1, 1])**2).sum()
        np.testing.assert_allclose(w[y], expected, atol=1.e-10)


def test_negative_slab_exit_includes_lower_edge_and_excludes_upper():
    directions = np.array([[1., 0., 0.], [-1., 0., 0.]])
    result = m.end_depth(directions, np.zeros(3))
    assert result[0] == 40. and result[1] > 40.
    with pytest.raises(ValueError):
        m.end_depth(directions, m.LOW)


def test_equal_mass_and_physical_displacement():
    k, s = camera()
    w = m.weights(k, s)
    edges = m.quantile(w)
    assert len(edges) == 17 and edges[0] == 0 and edges[-1] == 900 and np.diff(edges).min() > 0
    cumulative = np.interp(edges, np.arange(901), np.r_[0., np.cumsum(w**(1/3))])
    np.testing.assert_allclose(np.diff(cumulative), np.full(16, cumulative[-1]/16))
    uniform = np.linspace(0., 900., 17)
    actual, mass = m.squared_error(edges, w)
    before, total = m.squared_error(uniform, w)
    assert actual < before and total == mass
    assert np.allclose(m.quantile(np.ones(900)), uniform)
    with pytest.raises(ValueError):
        m.quantile(np.zeros(900))
