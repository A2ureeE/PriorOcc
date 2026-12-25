"""Unit tests for Pillar 3: visibility-shadow, height moments, and 3-band vertical basis."""
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('_vh_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
vh = importlib.import_module('_vh_test.visibility_height')


def test_tri_band_partition_of_unity_and_band_ordering():
    z = torch.linspace(-1.0, 5.4, 65)
    ctr = z.new_tensor([0.0, 1.2, 2.8])[None, :]
    basis = (-0.5 * ((z[:, None] - ctr) / 0.9).square()).softmax(dim=1)
    # Exact partition of unity b0 + b1 + b2 == 1 at every height
    torch.testing.assert_close(basis.sum(dim=1), torch.ones_like(z), atol=1e-6, rtol=1e-6)
    # Dominant mode matches expected physical height bands
    assert basis[(z - 0.0).abs().argmin()].argmax() == 0  # ground
    assert basis[(z - 1.2).abs().argmin()].argmax() == 1  # object/VRU
    assert basis[(z - 2.8).abs().argmin()].argmax() == 2  # tall structure


def test_visibility_and_height_moments_exactness():
    ny, nx = 4, 4
    # Pillar 0: single hit at z=2.2m (normalized: (2.2 - (-1.0)) / 6.4 = 0.5)
    # Pillar 5: two equal hits at z=0.6m and z=3.8m -> mean=(0.25+0.75)/2=0.5, std=0.25
    # Pillar 6: occluded low (rank=+1 -> vis=-1) and visible high (rank=-1 -> vis=+1)
    pts = torch.tensor([
        [0., 0., 2.2],
        [0., 0., 0.6],
        [0., 0., 3.8],
        [0., 0., 0.3],
        [0., 0., 3.0],
    ])
    hits = torch.tensor([1.0, 0.5, 0.5, 0.5, 0.5])
    rank = torch.tensor([0.0, 0.0, 0.0, 1.0, -1.0])
    bev = torch.tensor([0, 5, 5, 6, 6], dtype=torch.long)
    prior_flat = torch.zeros(5, 17)
    prior_flat[0, 4] = 1.0
    prior_flat[1, 11] = 1.0
    prior_flat[2, 16] = 1.0
    prior_flat[3, 11] = 1.0
    prior_flat[4, 15] = 1.0
    pix = torch.arange(5, dtype=torch.long)

    geo4, bmass, mid_c, high_c = vh.site_tri_band_height(
        pts, hits, rank, bev, ny, nx, prior_flat, pix)
    assert geo4.shape == (1, 4, ny, nx)
    assert bmass.shape == (1, 3, ny, nx)
    assert mid_c.shape == (1, 17, ny, nx) and high_c.shape == (1, 17, ny, nx)
    assert (geo4[:, :2].abs() <= 1.0 + 1e-6).all()

    g = geo4[0].reshape(4, -1)
    # Pillar 0: Bayesian confidence-shrunk z_mean = 0.5 * (1.0 / 1.05), z_std = 0.0
    conf1 = 1.0 / 1.05
    torch.testing.assert_close(g[2, 0], torch.tensor(0.5 * conf1), atol=1e-5, rtol=0)
    torch.testing.assert_close(g[3, 0], torch.tensor(0.0), atol=1e-5, rtol=0)
    # Pillar 5: z_mean = 0.5 * conf, z_std = 0.25 * conf
    torch.testing.assert_close(g[2, 5], torch.tensor(0.5 * conf1), atol=1e-5, rtol=0)
    torch.testing.assert_close(g[3, 5], torch.tensor(0.25 * conf1), atol=1e-4, rtol=0)
    # Pillar 6: confidence-shrunk vis_low < 0, vis_high > 0
    vis_conf = 0.5001 / 0.5501
    torch.testing.assert_close(g[0, 6], torch.tensor(-vis_conf), atol=1e-5, rtol=0)
    torch.testing.assert_close(g[1, 6], torch.tensor(vis_conf), atol=1e-5, rtol=0)
    # Band mass sum == hit_total / (hit_total + 0.05)
    bm_sum = bmass[0].reshape(3, -1).sum(0)
    torch.testing.assert_close(bm_sum[0], torch.tensor(1.0 / 1.05), atol=1e-5, rtol=0)
    torch.testing.assert_close(bm_sum[5], torch.tensor(1.0 / 1.05), atol=1e-5, rtol=0)
    # Empty pillar stays exactly zero
    assert g[:, 1].abs().max() == 0.0


def test_site_visibility_height_and_tri_band_empty_and_grads():
    ny, nx = 4, 4
    pts = torch.tensor([[0., 0., 0.1], [0., 0., 2.9]])
    hits = torch.tensor([0.6, 0.4], requires_grad=True)
    rank = torch.tensor([-0.5, 0.5])
    bev = torch.tensor([3, 3], dtype=torch.long)
    prior_flat = torch.rand(2, 17).softmax(1).requires_grad_()
    pix = torch.tensor([0, 1], dtype=torch.long)

    geo4, h_band = vh.site_visibility_height(pts, hits, rank, bev, ny, nx, prior_flat, pix)
    (geo4.sum() + h_band.sum()).backward()
    assert torch.isfinite(hits.grad).all() and torch.isfinite(prior_flat.grad).all()

    # Empty tensors must produce clean zero outputs with no NaN
    e_pts = torch.zeros(0, 3)
    e_f = torch.zeros(0)
    e_l = torch.zeros(0, dtype=torch.long)
    g_e, bm_e, mc_e, hc_e = vh.site_tri_band_height(e_pts, e_f, e_f, e_l, ny, nx, prior_flat.detach(), e_l)
    for t in (g_e, bm_e, mc_e, hc_e):
        assert torch.isfinite(t).all() and t.abs().max() == 0.0


def test_site_tri_band_vis6_shapes_and_signs():
    ny, nx = 4, 4
    pts = torch.tensor([[0., 0., 0.1], [0., 0., 1.2], [0., 0., 2.9]])
    hits = torch.tensor([0.4, 0.3, 0.3])
    rank = torch.tensor([1.0, 0.0, -1.0])
    side_w = torch.tensor([0.8, 0.0, -0.8])
    bev = torch.tensor([2, 2, 2], dtype=torch.long)
    prior_flat = torch.rand(3, 17).softmax(1)
    pix = torch.arange(3, dtype=torch.long)
    geo4, vis6, bmass, mid_c, high_c = vh.site_tri_band_vis6(
        pts, hits, rank, bev, ny, nx, prior_flat, pix, side_w=side_w)
    assert geo4.shape == (1, 4, ny, nx) and vis6.shape == (1, 6, ny, nx)
    assert bmass.shape == (1, 3, ny, nx)
    assert mid_c.shape == (1, 17, ny, nx) and high_c.shape == (1, 17, ny, nx)
    # Front-air concentrated at ground (vis6[:, 0]), shadow concentrated at high (vis6[:, 5])
    v = vis6[0].reshape(6, -1)[:, 2]
    assert v[0] > v[2] and v[5] > v[3]
    assert torch.isfinite(v).all()


def test_noise_tail_suppression_side_vis6_geo_conservation_and_cont_z():
    ny, nx = 4, 4
    # (a) Tiny noise-tail hit (0.0005 at z=5.0m) must be suppressed to z_mean < 0.01
    pts_n = torch.tensor([[0., 0., 5.0]])
    hits_n = torch.tensor([0.0005])
    rank_n = torch.tensor([-1.0])
    bev_n = torch.tensor([1], dtype=torch.long)
    prior_n = torch.zeros(1, 17)
    prior_n[0, 10] = 1.0
    pix_n = torch.tensor([0], dtype=torch.long)
    geo4_n, _, _, _, _ = vh.site_tri_band_vis6(pts_n, hits_n, rank_n, bev_n, ny, nx, prior_n, pix_n)
    assert float(geo4_n[0, 2, 0, 1]) < 0.01
    assert float(geo4_n[0, 0, 0, 1].abs()) < 0.02
    assert float(geo4_n[0, 1, 0, 1].abs()) < 0.02

    # (b) side_vis6_geo sign correctness: positive side_w (front air) > 0, negative (shadow) < 0
    pts_s = torch.tensor([[0., 0., 0.2], [0., 0., 2.8]])
    sw_s = torch.tensor([0.6, -0.6])
    bev_s = torch.tensor([3, 3], dtype=torch.long)
    v6, vlh = vh.side_vis6_geo(pts_s, sw_s, bev_s, ny, nx)
    assert v6.shape == (1, 6, ny, nx) and vlh.shape == (1, 2, ny, nx)
    assert float(vlh[0, 0, 0, 3]) > 0.9 and float(vlh[0, 1, 0, 3]) < -0.9
    torch.testing.assert_close(v6, vh.side_vis6(pts_s, sw_s, bev_s, ny, nx))

    # (c) return_low_c exact conservation: low_c + mid_c + high_c sums over classes == band_mass sum
    pts_c = torch.tensor([[0., 0., 0.0], [0., 0., 1.2], [0., 0., 2.8]])
    hits_c = torch.tensor([0.5, 0.3, 0.2])
    rank_c = torch.tensor([0.0, 0.0, 0.0])
    bev_c = torch.tensor([5, 5, 5], dtype=torch.long)
    prior_c = torch.rand(3, 17).softmax(1)
    pix_c = torch.arange(3, dtype=torch.long)
    geo4_c, vis6_c, bm_c, low_c, mid_c, high_c = vh.site_tri_band_vis6(
        pts_c, hits_c, rank_c, bev_c, ny, nx, prior_c, pix_c, return_low_c=True)
    total_norm = (low_c + mid_c + high_c).sum(dim=1, keepdim=True)
    torch.testing.assert_close(total_norm, bm_c.sum(dim=1, keepdim=True), atol=1e-5, rtol=1e-5)

    # (d) synthesize_continuous_z: exact zero invariance and z_prox peak alignment
    z_out = vh.synthesize_continuous_z(torch.zeros(7, 64), nz=16)
    assert z_out.shape == (7, 16, 23)
    assert z_out.abs().max() == 0.0
    v64 = torch.cat((geo4_c, vis6_c, bm_c, low_c, mid_c, high_c), dim=1)
    v_col = v64[0, :, 1, 1].clone()
    v_col[2] = 0.50  # z_mean = 0.5 -> voxel index 7 or 8
    v_col[3] = 0.02
    z_col = vh.synthesize_continuous_z(v_col[None], nz=16)[0]  # [16, 23]
    peak_k = int(z_col[:, 22].argmax())
    assert peak_k in (7, 8)
    assert float(z_col[0, 21]) > float(z_col[15, 21])  # z_below large at bottom
    assert float(z_col[15, 20]) > float(z_col[0, 20])  # z_above large at top


def test_ego_radial_gauge_equivariance_reflection_and_ray_head():
    # Centered odd grid so 90-degree rot90 maps cell centers exactly onto cell centers
    xb, yb = (-4.5, 4.5, 1.0), (-4.5, 4.5, 1.0)
    torch.manual_seed(7)
    x = torch.randn(2, 3, 9, 9)

    # Exact zero invariance
    z_out = vh.ego_radial_gauge_2d(torch.zeros_like(x), xb, yb)
    assert z_out.shape == (2, 15, 9, 9)
    assert z_out.abs().max() == 0.0

    # Exact 90-degree rotational equivariance around ego origin (0, 0)
    # Note: in [B, C, Y, X] with +Y up (increasing row index), rot90(k=1, dims=(-2, -1))
    # rotates (+X, +Y) -> (-Y, +X) = 90° CCW in BEV plane.
    gx = vh.ego_radial_gauge_2d(x, xb, yb)
    g_rot = vh.ego_radial_gauge_2d(torch.rot90(x, 1, dims=(-2, -1)), xb, yb)
    torch.testing.assert_close(g_rot, torch.rot90(gx, 1, dims=(-2, -1)), atol=1e-5, rtol=1e-5)

    # Exact left-right reflection invariance across the +Y ray (flip X)
    x_flip = x.flip(dims=(-1,))
    g_flip = vh.ego_radial_gauge_2d(x_flip, xb, yb)
    torch.testing.assert_close(g_flip, gx.flip(dims=(-1,)), atol=1e-5, rtol=1e-5)

    # RayGaugeHEOVVR2D zero-input null invariance, shape, and finite grads
    head = vh.RayGaugeHEOVVR2D(xb, yb, nz=8, base_dim=16)
    base_h = torch.randn(2, 16, 9, 9)
    out_zero = head(torch.zeros(2, 64, 9, 9), base_h)
    assert out_zero.shape == (2, 8 * 18, 9, 9)
    assert out_zero.abs().max() == 0.0

    v = torch.randn(2, 64, 9, 9, requires_grad=True)
    # Perturb output heads slightly from zero init so gradients flow cleanly through both streams
    with torch.no_grad():
        head.z_net[-1].weight.fill_(0.01)
        head.c_out[-1].weight.fill_(0.01)
    out = head(v, base_h)
    out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(v.grad).all()
    assert v.grad.abs().sum() > 0


def test_dual_nucleus_fg_floor_extends_only_foreground_rays():
    sf = importlib.import_module('_vh_test.semantic_footprint')
    rc = importlib.import_module('_vh_test.ray_coupling')
    n, d, h, w = 1, 20, 1, 2
    pts = torch.zeros(n, d, h, w, 3)
    pts[..., 0] = 5.0
    pts[..., 1] = torch.linspace(2.0, 20.0, d).view(1, d, 1, 1)
    depth = torch.full((n, d, h, w), 0.005)
    depth[:, 0] = 0.85
    depth[:, 1] = 0.03  # 0.03 > 0.25/20 = 0.0125, but 0.03 < 1.0/20 = 0.05!
    depth = depth / depth.sum(1, keepdim=True)
    q = torch.zeros(n, 17, h, w)
    q[:, 7, 0, 0] = 1.0   # pixel 0: pedestrian (foreground)
    q[:, 11, 0, 1] = 1.0  # pixel 1: road (background)
    assoc, _ = rc.directional_split(depth, q)
    grid = dict(x=[0., 20., 1.], y=[0., 25., 1.], z=[-1., 5.4, 6.4])
    hit_std, _ = sf.dual_nucleus_footprint(pts, depth, assoc, None, grid)
    hit_fg, _ = sf.dual_nucleus_footprint(pts, depth, assoc, None, grid, fg_prior=q, fg_floor=0.25)
    # Foreground pixel 0 gains the extra diffuse bin; background pixel 1 is unchanged
    assert hit_fg[0].numel() > hit_std[0].numel()
    p0_std = (hit_std[3] == 0).sum()
    p0_fg = (hit_fg[3] == 0).sum()
    p1_std = (hit_std[3] == 1).sum()
    p1_fg = (hit_fg[3] == 1).sum()
    assert p0_fg > p0_std and p1_fg == p1_std


def test_ego_radial_multiscale_and_side_sem_3band():
    xb, yb = (-4.5, 4.5, 1.0), (-4.5, 4.5, 1.0)
    torch.manual_seed(17)
    x = torch.randn(2, 3, 9, 9)

    # Exact zero invariance
    z_out = vh.ego_radial_multiscale_2d(torch.zeros_like(x), xb, yb)
    assert z_out.shape == (2, 27, 9, 9)
    assert z_out.abs().max() == 0.0

    # Exact 90-degree rotational equivariance around origin (including origin cell (4, 4))
    gx = vh.ego_radial_multiscale_2d(x, xb, yb)
    g_rot = vh.ego_radial_multiscale_2d(torch.rot90(x, 1, dims=(-2, -1)), xb, yb)
    torch.testing.assert_close(g_rot, torch.rot90(gx, 1, dims=(-2, -1)), atol=1e-5, rtol=1e-5)

    # Exact left-right reflection invariance across +Y ray
    g_flip = vh.ego_radial_multiscale_2d(x.flip(dims=(-1,)), xb, yb)
    torch.testing.assert_close(g_flip, gx.flip(dims=(-1,)), atol=1e-5, rtol=1e-5)

    # bfloat16 AMP safety
    with torch.autocast('cpu', dtype=torch.bfloat16):
        g_amp = vh.ego_radial_multiscale_2d(x.to(torch.bfloat16), xb, yb)
    assert g_amp.dtype == torch.bfloat16 and torch.isfinite(g_amp).all()

    # MultiScaleDecoupledGround2D zero-init & shape
    mg = vh.MultiScaleDecoupledGround2D()
    g_in = torch.randn(2, 2, 9, 9)
    assert mg(g_in).shape == (2, 1, 9, 9)
    assert mg(g_in).abs().max() == 0.0

    # side_sem_3band: positive side_w (front air) contributes 0; negative contributes > 0
    ny, nx = 4, 4
    pts_s = torch.tensor([[0., 0., 0.1], [0., 0., 2.8]])
    sw_s = torch.tensor([0.7, -0.7])
    bev_s = torch.tensor([2, 2], dtype=torch.long)
    prior_s = torch.zeros(2, 17)
    prior_s[0, 11] = 1.0  # front air on road -> must stay 0 in shadow
    prior_s[1, 10] = 1.0  # behind surface on truck -> must be > 0 in high band
    pix_s = torch.tensor([0, 1], dtype=torch.long)
    shd = vh.side_sem_3band(pts_s, sw_s, bev_s, ny, nx, prior_s, pix_s)
    assert shd.shape == (1, 51, ny, nx)
    sc = shd[0].reshape(3, 17, -1)[:, :, 2]
    assert sc[:, 11].abs().max() == 0.0
    assert float(sc[2, 10]) > float(sc[0, 10]) and float(sc[2, 10]) > 0.0


def test_factorized_ray_head_exactness_zero_d4_grads_and_amp():
    xb, yb = (-4.5, 4.5, 1.0), (-4.5, 4.5, 1.0)
    torch.manual_seed(23)
    head = vh.FactorizedRayHead2D(xb, yb, nz=8, base_dim=16)

    # Exact zero invariance
    base_h = torch.randn(2, 16, 9, 9)
    z_out = head(torch.zeros(2, 64, 9, 9), base_h)
    assert z_out.shape == (2, 8 * 18, 9, 9)
    assert z_out.abs().max() == 0.0

    # Sparse active-pillar output MUST match dense all-pillar output bit-for-bit (within fp32 tol)
    v = torch.zeros(2, 64, 9, 9)
    v[0, :, 2:4, 3:5] = torch.randn(64, 2, 2)
    v[1, :, 6, 7] = torch.randn(64)
    with torch.no_grad():
        head.z_out.weight.fill_(0.01)
        head.c_out[-1].weight.fill_(0.01)
    out_sp = head(v, base_h, dense_eval=False)
    out_dn = head(v, base_h, dense_eval=True)
    torch.testing.assert_close(out_sp, out_dn, atol=1e-5, rtol=1e-5)

    # Exact D_4 symmetry (90-deg rotation and left-right reflection)
    out_rot = head(torch.rot90(v, 1, dims=(-2, -1)), torch.rot90(base_h, 1, dims=(-2, -1)))
    torch.testing.assert_close(out_rot, torch.rot90(out_sp, 1, dims=(-2, -1)), atol=1e-5, rtol=1e-5)
    out_flip = head(v.flip(dims=(-1,)), base_h.flip(dims=(-1,)))
    torch.testing.assert_close(out_flip, out_sp.flip(dims=(-1,)), atol=1e-5, rtol=1e-5)

    # Gradient connectivity + bfloat16 AMP safety
    v_g = v.clone().requires_grad_()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out_amp = head(v_g, base_h)
        loss = out_amp.float().square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
    assert v_g.grad is not None and torch.isfinite(v_g.grad).all() and v_g.grad.abs().sum() > 0
