"""Conservation and independently indexed support for the real RGB coupling audit."""
import numpy as np
import pytest
import torch

from tools.eval import check_coupling_v151 as audit


def sample():
    # Interleave two rays with different admitted depths, plus an empty ray.
    pixel = torch.tensor([1, 0, 1, 0, 1, 2])
    depth = torch.tensor([0, 1, 2, 3, 4, 4])
    mass = torch.tensor([.05, .1, .2, .45, .25, .35])
    q = torch.zeros(6, 17)
    q[:, :2] = torch.tensor([[.9, .1], [.2, .8], [.4, .6], [.8, .2], [.1, .9], [.1, .9]])
    return q, mass, pixel, depth


def test_irregular_rays_are_normalized_and_keep_each_class_mass():
    q, mass, pixel, depth = sample()
    saved = [x.clone() for x in (q, mass, pixel)]
    result = audit.measure(q, mass, pixel, 4, torch.zeros(6, dtype=torch.long), 1, depth, 5)
    assert result['live'] == 6 and result['rays'] == 3 and result['multi_rays'] == 2
    assert result['midpoint_gap'] < 1.e-6
    for name in audit.MODES:
        assert result[name+'_norm_error'] < 1.e-6
        assert result[name+'_class_mass_error'] < 1.e-6
        assert result[name+'_min'] >= 0.
        assert result[name+'_reference_gap'] < 1.e-6
    assert 0. < result['rank_moved'] < result['reverse_moved'] < 1.
    assert result['rank_to_ray'] == pytest.approx(result['reverse_to_ray'], abs=1.e-6)
    for new, old in zip((q, mass, pixel), saved):
        assert torch.equal(new, old)


def test_broken_depth_order_is_not_silently_sorted():
    q, mass, pixel, depth = sample()
    depth[0] = 3
    with pytest.raises(ValueError, match='order'):
        audit.reference(q.numpy(), mass.numpy(), pixel.numpy(), 4, depth.numpy(), 5)


def test_singletons_and_constant_conditionals_do_not_invent_transfer():
    q, mass, pixel, depth = sample()
    q[:] = 1./17
    result = audit.measure(q, mass, pixel, 4, torch.zeros(6, dtype=torch.long), 1, depth, 5)
    for name in audit.MODES:
        assert result[name+'_moved'] < 1.e-5


def test_support_selects_argmax_on_flat_rays_and_excludes_clipped_voxels():
    depth = torch.tensor([[[[.25, .4]], [[.25, .1]], [[.25, .4]], [[.25, .1]]]])
    pts = torch.zeros(1, 4, 1, 2, 3)
    pts[0, 0, 0, 1, 2] = 10.
    pts[0, 2, 0, 1, :2] = torch.tensor([.75, 1.25])
    grid = dict(x=(0., 2., .5), y=(0., 2., .5), z=(-1., 3., .4))
    m, pid, col, d = audit.selected(pts, depth, grid)
    torch.testing.assert_close(m, torch.tensor([.25, .4]))
    np.testing.assert_array_equal(pid, [0, 1])
    np.testing.assert_array_equal(col, [0, 9])
    np.testing.assert_array_equal(d, [0, 2])
