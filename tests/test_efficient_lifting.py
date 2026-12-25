"""Unit tests for Pillar 1: exact convex-tile sparse ground lifting and
tail-invariant excess-nucleus adaptive depth compaction.
"""
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('_eff_lifting_tests')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
gl = importlib.import_module('_eff_lifting_tests.ground_lift')
sf = importlib.import_module('_eff_lifting_tests.semantic_footprint')
rc = importlib.import_module('_eff_lifting_tests.ray_coupling')


def _rig():
    angle = torch.arange(6) * torch.pi / 3
    c, s = angle.cos(), angle.sin()
    sensor = torch.eye(4).repeat(1, 6, 1, 1)
    sensor[0, :, 0, 0], sensor[0, :, 1, 0] = c, s
    sensor[0, :, 0, 2], sensor[0, :, 1, 2] = -s, c
    sensor[0, :, 2, 1:3] = sensor.new_tensor([-1., 0.])
    sensor[..., 2, 3] = 1.6
    poses = torch.eye(4).repeat(1, 3, 1, 1, 1)
    poses[0, :, 0, 1, 3] = sensor.new_tensor([0., -2., -4.])
    intr = sensor.new_tensor([[530., 0., 351.5], [0., 530., 81.5], [0., 0., 1.]])
    rot = torch.eye(3)
    geom = [[sensor, None, intr.expand(1, 6, 3, 3), rot.expand(1, 6, 3, 3),
             sensor.new_zeros(1, 6, 3), rot[None]]] * 3
    grid = dict(x=[-40., 40., .4], y=[-40., 40., .4], depth=[1., 45., .5])
    return geom, poses, grid


@pytest.mark.parametrize('mode', ('absolute', 'relative', 'sharp', 'rows', 'relative_rows',
                                  'partition', 'clipped', 'bregman', 'coherent'))
def test_exact_tile_culled_ground_maps_matches_dense_and_gradients(mode):
    torch.manual_seed(101)
    geom, poses, grid = _rig()
    pairs = [torch.rand(6, 2, 16, 44).softmax(1) * 0.8 for _ in range(3)]
    depths = [torch.randn(6, 88, 16, 44).softmax(1) for _ in range(3)]
    rows = [torch.randn(6, 4, 16, 44) * 0.4 for _ in range(3)]
    for r in rows:
        r.sub_(r.mean(1, True))
    need_rows = mode in ('rows', 'relative_rows', 'partition', 'clipped', 'bregman', 'coherent')
    obs_d = [(p.clone().requires_grad_(), d.clone().requires_grad_(),
              *( [r.clone().requires_grad_()] if need_rows else [] ))
             for p, d, r in zip(pairs, depths, rows)]
    obs_s = [(p.clone().requires_grad_(), d.clone().requires_grad_(),
              *( [r.clone().requires_grad_()] if need_rows else [] ))
             for p, d, r in zip(pairs, depths, rows)]
    out_d = gl.ground_maps(obs_d, geom, poses, (256, 704), grid, (200, 200), mode, sparse=False)
    out_s = gl.ground_maps(obs_s, geom, poses, (256, 704), grid, (200, 200), mode, sparse=True)
    torch.testing.assert_close(out_s, out_d, atol=1e-5, rtol=1e-5)
    out_d.sum().backward()
    out_s.sum().backward()
    for a, b in zip(obs_d, obs_s):
        torch.testing.assert_close(b[0].grad, a[0].grad, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(b[1].grad, a[1].grad, atol=1e-4, rtol=1e-4)


def test_nucleus_footprint_removes_uniform_tail_and_preserves_gradients():
    torch.manual_seed(7)
    n, d, h, w = 2, 88, 4, 6
    # Sharp peak at bin 20 plus 0.05/D uniform background tail.
    p = torch.full((n, d, h, w), 0.05 / d)
    p[:, 20] += 0.60
    p[:, 21] += 0.35
    p = p / p.sum(1, keepdim=True)
    q = torch.rand(n, 17, h, w).softmax(1)
    assoc, _ = rc.directional_split(p, q)
    sides = rc.surface_sides(p)
    pts = torch.rand(n, d, h, w, 3) * 10.
    grid = dict(x=[-10., 20., 1.], y=[-10., 20., 1.], z=[-1., 15., 16.])
    p_g = p.clone().requires_grad_()
    bev, hits, ordered, side_w, pix, view = sf.nucleus_footprint(pts, p_g, assoc, sides, grid)
    # Only the sharp peak + adjacent side bins survive (way below D=88 and 3*29=87 sites/ray).
    sites_per_ray = bev.numel() / (n * h * w)
    assert 3 <= sites_per_ray <= 3 * 12
    (hits.sum() + ordered.sum() + side_w.sum()).backward()
    assert torch.isfinite(p_g.grad).all() and p_g.grad[:, 20:22].abs().sum() > 0


def test_nucleus_pool_footprint_matches_api_and_batch():
    import runpy
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(11)
    b, n, d, h, w = 2, 2, 24, 4, 5
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([16., 16., 4.]) - torch.tensor([8., 8., 0.])
    depth = torch.randn(b, n, d, h, w).softmax(2)
    q = torch.rand(b * n, 17, h, w).softmax(1)
    vis = torch.randn(b, n, 8, h, w)
    feat = torch.cat((vis, q.view(b, n, 17, h, w)), dim=2).requires_grad_()
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    out = sf.pool_footprint(pts, depth, feat, assoc, grid, 'signed', 'nucleus', pool)
    assert out.shape == (b, 8 + 17 + 17, 20, 20)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert torch.isfinite(feat.grad).all() and feat.grad.abs().sum() > 0
