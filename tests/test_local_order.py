"""Local class-depth inference without an external order cue."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

probe = SimpleNamespace(**runpy.run_path(str(
    Path(__file__).resolve().parents[1] / 'tools/eval/probe_local_order.py')))
ray = probe.ray


def test_two_layers_recovered_in_both_directions_and_class_equivariance():
    p = torch.zeros(1, 5, 1, 3)
    p[:, 1] = torch.tensor([1., .5, 0.])
    p[:, 3] = 1 - p[:, 1]
    q = torch.zeros(1, 17, 1, 3)
    q[:, 7], q[:, 11] = p[:, 1], p[:, 3]
    u = ray.local_order(p, q)
    assert u[0, 7, 0, 1] < -.95 and u[0, 11, 0, 1] > .95
    torch.testing.assert_close(ray.local_order(p.flip(1), q), -u)
    torch.testing.assert_close(ray.local_order(p, q.flip(1)), u.flip(1))
    torch.testing.assert_close(ray.local_order(p, q).transpose(2, 3),
                               ray.local_order(p.transpose(2, 3), q.transpose(2, 3)))
    assert not ray.local_order(p, q[..., 1:].mean(-1, keepdim=True).expand_as(q)).any()
    assert not ray.local_order(p[..., :1].expand_as(p), q).any()
    assert not ray.local_order(p[..., 1:2], q[..., 1:2]).any()


def test_no_wrap_or_cross_camera_vote_and_finite_gradients():
    torch.manual_seed(24)
    d = torch.randn(4, 88, 3, 6, requires_grad=True)
    c = torch.randn(4, 17, 3, 6, requires_grad=True)
    p, q = d.softmax(1), c.softmax(1)
    r, t = ray.local_split(p, q)
    joint = p[:, :, None] * q[:, None] * (1 + r[:, :, None] * t[:, None])
    assert joint.min() >= 0
    torch.testing.assert_close(joint.sum(1), q)
    torch.testing.assert_close(joint.sum(2), p)
    joint[0, :, :, 1, 0].square().sum().backward()
    for value in (d, c):
        assert value.grad.isfinite().all()
        assert not value.grad[1:].any() and not value.grad[..., 2:].any()
        assert value.grad[..., 1].abs().sum() > 0
    assert not ray.local_split(p, q, 0.)[1].any()


def test_scene_resampling_keeps_counts_and_denominators_matched():
    row = torch.tensor([[10, 8, 4, 3, 8, 5, 4]], dtype=torch.double)
    old = row.clone()
    old[:, -1] -= 1
    assert probe.paired(row, old, 10)['covered'] == pytest.approx([20.] * 3)
    with pytest.raises(ValueError, match='identical'):
        probe.paired(row, old*2, 10)
    s = probe.scene(773)
    assert s.y.numel() == 24 * 16 * 44
    assert torch.bincount(s.cell).eq(24).all()
    assert s.mixed.any() and not s.mixed.all()
    for prior in (s.p, s.q):
        torch.testing.assert_close(prior.sum(0), torch.ones(16, 44))


def test_placement_preserves_mass_centroid_view_independence_and_cell_bounds():
    torch.manual_seed(5)
    p = torch.randn(6, 88, 5, 9).softmax(1)
    q = torch.randn(6, 17, 5, 9).softmax(1)
    assoc, (dx, dy) = ray.subcell_split(p, q)
    torch.testing.assert_close(assoc, ray.local_split(p, q))
    for offset in (dx, dy):
        assert offset.abs().max() <= .5
        torch.testing.assert_close((offset*p).sum(1), torch.zeros_like(p[:, 0]), atol=1e-6, rtol=0)
    _, flipped = ray.subcell_split(p.flip(-1), q.flip(-1))
    torch.testing.assert_close(flipped[0], -dx.flip(-1))
    torch.testing.assert_close(flipped[1], dy.flip(-1))
    _, swapped = ray.subcell_split(p, q.flip(1))
    torch.testing.assert_close(swapped, (dx, dy))
    single = torch.zeros_like(p)
    single[:, 5] = 1.
    _, fixed = ray.subcell_split(single, q)
    assert not any(x.any() for x in fixed)


def test_calibrated_positions_match_explicit_pinhole_with_rotation_and_translation():
    torch.manual_seed(4)
    b, n, d, h, w = 2, 3, 8, 4, 7
    p = torch.randn(b*n, d, h, w).softmax(1)
    q = torch.randn(b*n, 17, h, w).softmax(1)
    _, offsets = ray.subcell_split(p, q)
    rot = torch.linalg.qr(torch.randn(b, n, 3, 3)).Q
    origin = torch.randn(b, n, 1, 1, 1, 3)
    z = (1.25 + .5 * torch.arange(d))[None, None, :, None, None]
    def camera(du, dv):
        x = (16*(torch.arange(w) + du) + 7.5 - 55.5) / 80
        y = (16*(torch.arange(h)[:, None] + dv) + 7.5 - 31.5) / 85
        xyz = torch.stack([z*x, z*y, z.expand(b, n, d, h, w)], -1)
        return torch.einsum('bnij,bndhwj->bndhwi', rot, xyz) + origin
    zeros = torch.zeros(b, n, d, h, w)
    pts = camera(zeros, zeros)
    saved = pts.clone()
    result = ray.place_within_cell(pts, offsets)
    torch.testing.assert_close(pts, saved)
    torch.testing.assert_close(result, camera(*(x.reshape_as(zeros) for x in offsets)))


def test_placement_statistics_do_not_condition_on_only_newly_covered_voxels():
    old = torch.tensor([[30, 20, 4, 3, 10, 4, 4, 5]], dtype=torch.double)
    new = torch.tensor([[30, 20, 4, 3, 10, 7, 5, 12]], dtype=torch.double)
    out = probe.paired(new, old, 8, placement=True)
    assert out['coverage'][0] == pytest.approx(30.)
    assert out['all_voxels'][0] == pytest.approx(10.)
    assert out['covered'][0] < 0 and out['correct_over_union'][0] < 0


def test_lidar_diagnostic_matches_model_and_ignores_unobserved_neighbours():
    import numpy as np
    offsets = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                 'tools/eval/probe_surface_projection.py'))['subcell_offsets']
    rng = np.random.default_rng(7)
    y, x = np.indices((16, 44))
    x, y = x.ravel().repeat(3), y.ravel().repeat(3)
    uv = np.stack((16*x, 16*y), -1) + rng.uniform(0, 15, (len(x), 2))
    bins = rng.integers(0, 88, len(x))
    p = probe.histogram(torch.tensor(y*44+x), torch.tensor(bins), 88) / 3.
    q = torch.full((1, 17, 16, 44), 1./17)
    _, xy = ray.subcell_split(p[None], q)
    expected = np.stack([z[0, bins, y, x].numpy() for z in xy], -1) * 16
    np.testing.assert_allclose(offsets(uv, bins), expected, atol=2e-6)
    np.testing.assert_array_equal(offsets(uv[:3], bins[:3]), np.zeros((3, 2)))
