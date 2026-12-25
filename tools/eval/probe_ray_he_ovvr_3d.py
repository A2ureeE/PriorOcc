"""Fast Deep-Dive Confirmation: Ego-Radial O(2) Gauge-Equivariant HE-OVVR + fg_floor.

Evaluates on the exact same unseen split as HE-OVVR (413000..413047 train /
414000..414063 test, 3 seeds, 5 layouts: bend, junction, yaw, transverse, reverse).

Key speed optimization (~20-30x faster than probe_he_ovvr_3d.py):
  - Computes synthesize_continuous_z ONCE per unique column in each scene at eval
    and ONCE per unique union of {c, N, S, E, W} in each training step (zero 9x
    redundancy, < 250 MB peak RAM).
  - Reuses cached tri_base, nuc_base, ovvr_aniso, and he_ovvr weights from
    /tmp/priorocc-goal/he_ovvr/models.pt when available.

Models evaluated:
  - tri_base, nuc_base, ovvr_aniso, he_ovvr_iso  (direct references)
  - ray_he_ovvr:       O(2)/Z_2 Ego-Radial Gauge HE-OVVR on strictly frozen nuc_base
  - ray_he_ovvr_breg:  ray_he_ovvr + 576-param class-isolated Bregman ground residual
  - ray_e2e_breg:      single-stage end-to-end Ray-HE-OVVR + Bregman
  - ray_he_fg_breg:    ray_he_ovvr_breg with 2D-semantic foreground-aware dual_nucleus (fg_floor=0.25)
  - Negative controls: ray_zero (assert exact 0.000 delta), ray_swap, ray_zflip
"""
import argparse
import csv
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


he = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_he_ovvr_3d.py'))))
s, r, foot, probe, m, vh, tol, syn = he.s, he.r, he.foot, he.probe, he.m, he.vh, he.tol, he.syn
rows = tol.rows
DecoupledGroundHead = he.DecoupledGroundHead
_adam_step = he._adam_step
_perturb_vert = he._perturb_vert
_stratified_sampler = he._stratified_sampler
_base_h64_and_logits = he._base_h64_and_logits

TRAIN = he.TRAIN
TEST = he.TEST
CASES = he.CASES
ROAD, WALK = 11, 13
VERT64 = 64
XB = tuple(s.GRID['x'])
YB = tuple(s.GRID['y'])
NY, NX, NZ = s.NY, s.NX, s.NZ
STRIDE_S = (NX + 2) * (NY + 2)
STRIDE_X = NY + 2
CKPT = Path('/tmp/priorocc-goal/he_ovvr/models.pt')


def _gauge_tables(x_bound=XB, y_bound=YB):
    """Precompute ego-radial direction weights [NY, NX] matching ego_radial_gauge_2d."""
    x0, _, dx = x_bound
    y0, _, dy = y_bound
    xc = x0 + (torch.arange(NX) + 0.5) * dx
    yc = y0 + (torch.arange(NY) + 0.5) * dy
    xx = xc.view(1, NX).expand(NY, NX)
    yy = yc.view(NY, 1).expand(NY, NX)
    rnorm = (xx.square() + yy.square()).sqrt().clamp_min(1e-4)
    ux = xx / rnorm
    uy = yy / rnorm
    ax = ux.abs() / (ux.abs() + uy.abs()).clamp_min(1e-6)
    ay = 1.0 - ax
    return ux, uy, ax, ay


def _sparse_gauge_from_padded(feat_pad, cols, ux, uy, ax, ay):
    """Apply exact ego_radial_gauge_2d to sparse padded columns `cols`.

    feat_pad: [S*(NX+2)*(NY+2), C] where flat index is (s*(NX+2) + x+1)*(NY+2) + (y+1).
    cols:     [M] flat indices pointing strictly inside [0..NX-1, 0..NY-1].
    Note: N = y+1 (+1), S = y-1 (-1), E = x+1 (+STRIDE_X), W = x-1 (-STRIDE_X).
    """
    rem = cols % STRIDE_S
    ix = rem // STRIDE_X - 1
    iy = rem % STRIDE_X - 1
    f_c = feat_pad.index_select(0, cols)
    f_n = feat_pad.index_select(0, cols + 1)
    f_s = feat_pad.index_select(0, cols - 1)
    f_e = feat_pad.index_select(0, cols + STRIDE_X)
    f_w = feat_pad.index_select(0, cols - STRIDE_X)
    ux_c = ux[iy, ix].unsqueeze(-1)
    uy_c = uy[iy, ix].unsqueeze(-1)
    ax_c = ax[iy, ix].unsqueeze(-1)
    ay_c = ay[iy, ix].unsqueeze(-1)
    f_back = ax_c * torch.where(ux_c >= 0, f_e, f_w) + ay_c * torch.where(uy_c >= 0, f_n, f_s)
    f_front = ax_c * torch.where(ux_c >= 0, f_w, f_e) + ay_c * torch.where(uy_c >= 0, f_s, f_n)
    f_lat_sym = 0.5 * (ay_c * (f_e + f_w) + ax_c * (f_n + f_s))
    f_lat_abs = 0.5 * (
        ay_c * torch.where(uy_c >= 0, f_w - f_e, f_e - f_w)
        + ax_c * torch.where(ux_c >= 0, f_n - f_s, f_s - f_n)
    ).abs()
    return torch.cat((f_c, f_back, f_front, f_lat_sym, f_lat_abs), dim=-1)


def _sparse_z_gauge(vert_pad, cols, ux, uy, ax, ay, *, z_flip=False):
    """Compute continuous-Z synthesis ONCE per unique neighbor column, then gauge."""
    n_idx = torch.stack((cols, cols + 1, cols - 1, cols + STRIDE_X, cols - STRIDE_X), dim=1)  # [M, 5]
    u_cols, inv = n_idx.reshape(-1).unique(return_inverse=True)
    z_u = vh.synthesize_continuous_z(vert_pad.index_select(0, u_cols), nz=NZ)  # [U, NZ, 23]
    if z_flip:
        z_u = z_u.flip(dims=(1,))
    inv5 = inv.view(-1, 5)
    f_c, f_n, f_s, f_e, f_w = (z_u.index_select(0, inv5[:, k]) for k in range(5))
    rem = cols % STRIDE_S
    ix = rem // STRIDE_X - 1
    iy = rem % STRIDE_X - 1
    ux_c = ux[iy, ix].view(-1, 1, 1)
    uy_c = uy[iy, ix].view(-1, 1, 1)
    ax_c = ax[iy, ix].view(-1, 1, 1)
    ay_c = ay[iy, ix].view(-1, 1, 1)
    f_back = ax_c * torch.where(ux_c >= 0, f_e, f_w) + ay_c * torch.where(uy_c >= 0, f_n, f_s)
    f_front = ax_c * torch.where(ux_c >= 0, f_w, f_e) + ay_c * torch.where(uy_c >= 0, f_s, f_n)
    f_lat_sym = 0.5 * (ay_c * (f_e + f_w) + ax_c * (f_n + f_s))
    f_lat_abs = 0.5 * (
        ay_c * torch.where(uy_c >= 0, f_w - f_e, f_e - f_w)
        + ax_c * torch.where(ux_c >= 0, f_n - f_s, f_s - f_n)
    ).abs()
    return torch.cat((f_c, f_back, f_front, f_lat_sym, f_lat_abs), dim=-1)  # [M, NZ, 115]


def _self_check_gauge():
    """Verify exact equivalence between sparse gauge helper and dense ego_radial_gauge_2d."""
    ux, uy, ax, ay = _gauge_tables()
    torch.manual_seed(3)
    x = torch.randn(1, 5, NY, NX)
    dense = vh.ego_radial_gauge_2d(x, XB, YB)[0]  # [25, NY, NX]
    pad = F.pad(x[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous().flatten(0, 1)
    ix = torch.tensor([1, 35, 70, 120, 139])
    iy = torch.tensor([0, 20, 50, 80, 99])
    cols = (ix + 1) * STRIDE_X + (iy + 1)
    sp = _sparse_gauge_from_padded(pad, cols, ux, uy, ax, ay)
    dn = dense[:, iy, ix].transpose(0, 1)
    diff = (sp - dn).abs().max().item()
    assert diff < 1e-5, f'Sparse vs dense gauge mismatch: {diff}'


class SparseRayGaugeHEOVVR(nn.Module):
    """Exact sparse counterpart of RayGaugeHEOVVR2D (bias=False, zero-init)."""
    def __init__(self, vert_w=VERT64, z_hidden=32, c_hidden=48, base_dim=64):
        super().__init__()
        self.z_net = nn.Sequential(
            nn.Linear(23 * 5, z_hidden, bias=False), nn.ReLU(),
            nn.Linear(z_hidden, 18, bias=False))
        nn.init.zeros_(self.z_net[-1].weight)
        self.v_proj = nn.Linear(vert_w * 5, c_hidden, bias=False)
        self.b_gate = nn.Linear(base_dim, c_hidden)
        self.c_out = nn.Sequential(
            nn.Linear(c_hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, NZ * 18, bias=False))
        nn.init.zeros_(self.c_out[-1].weight)

    def forward_precomputed(self, v_g, z_g, base_h64):
        res_z = self.z_net(z_g)
        hv = F.relu(self.v_proj(v_g))
        gate = 1.0 + torch.tanh(self.b_gate(base_h64.detach()))
        res_c = self.c_out(hv * gate).view(-1, NZ, 18)
        return res_z + res_c

    def forward(self, vert_pad, cols, base_h64, ux, uy, ax, ay, *, z_flip=False):
        v_g = _sparse_gauge_from_padded(vert_pad, cols, ux, uy, ax, ay)
        z_g = _sparse_z_gauge(vert_pad, cols, ux, uy, ax, ay, z_flip=z_flip)
        return self.forward_precomputed(v_g, z_g, base_h64)


class SparseE2ERayHEOVVR(nn.Module):
    def __init__(self, width=36):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(width * 9, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.Softplus(),
            nn.Linear(64, NZ * 18))
        self.he = SparseRayGaugeHEOVVR()
        self.register_buffer('offsets', he._offsets())

    def forward_precomputed(self, feat, v_g, z_g, cols):
        h64 = self.base[:4](feat[cols[:, None] + self.offsets].flatten(1))
        lb = self.base[4](h64).view(-1, NZ, 18)
        return lb + self.he.forward_precomputed(v_g, z_g, h64.detach())


def lift_dual_vis64_fg(points, d, q, context, assignment, offsets, fg_floor=None):
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    sides = r.surface_sides(d)
    p = d.float()
    _, D, H, W = p.shape
    rk, tl = assignment
    peak = torch.maximum(rk * tl.amax(1, True), rk * tl.amin(1, True))
    hs = p * (1. + peak)
    cap = max(1, D // 3)
    kh = p > (1.0 / D)
    if fg_floor is not None:
        fg_mass = q[:, [2, 6, 7]].sum(dim=1, keepdim=True)
        kh = kh | ((fg_mass > 0.25) & (p > (fg_floor / D)))
    kh.scatter_(1, hs.argmax(1, keepdim=True), True)
    if kh.sum(1).max().item() > cap:
        kh = kh & torch.zeros_like(kh).scatter_(1, hs.topk(cap, dim=1, sorted=False).indices, True)
    lh = torch.where(kh.flatten())[0]
    bev_h, w_h, pix_h, _, ld_h = foot._project_live_sites(xyz, lh, D, H * W, s.GRID, True)
    hits_h = w_h * p.flatten().index_select(0, ld_h)
    rk_h = rk.flatten().index_select(0, ld_h)
    ord_h = hits_h * rk_h
    pts_h = xyz.float().reshape(-1, 3).index_select(0, ld_h)
    dr_h = torch.arange(len(bev_h), dtype=torch.int32)
    base = s.pool(hits_h.reshape(1, 1, -1, 1, 1), torch.cat((context, q), 1).permute(0, 2, 3, 1),
                  dr_h, pix_h, bev_h, (1, 1, NY, NX, 19), None, None).squeeze(2)
    col = (base[:, 2:] + s.pool(ord_h.reshape(1, 1, -1, 1, 1), (q * tl).permute(0, 2, 3, 1),
                                dr_h, pix_h, bev_h, (1, 1, NY, NX, 17), None, None).squeeze(2)).clamp_min(0)
    sa = sides.abs()
    ks = sa > (0.4 / D)
    if ks.any() and ks.sum(1).max().item() > cap:
        ks = ks & torch.zeros_like(ks).scatter_(1, sa.topk(cap, dim=1, sorted=False).indices, True)
    ls = torch.where(ks.flatten())[0]
    bev_s, w_s, pix_s, _, ld_s = foot._project_live_sites(xyz, ls, D, H * W, s.GRID, True)
    sw_s = w_s * sides.flatten().index_select(0, ld_s)
    pts_s = xyz.float().reshape(-1, 3).index_select(0, ld_s)
    dr_s = torch.arange(len(bev_s), dtype=torch.int32)
    side = r.passage_code(s.pool(sw_s.reshape(1, 1, -1, 1, 1), q.permute(0, 2, 3, 1),
                                 dr_s, pix_s, bev_s, (1, 1, NY, NX, 17), None, None).squeeze(2))
    hit = r.class_surface(col / col.sum(1, True).clamp_min(1.))
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    prior_flat = q.permute(0, 2, 3, 1).reshape(-1, 17)
    geo4_h, _, bm, lc, mc, hc = vh.site_tri_band_vis6(
        pts_h, hits_h, rk_h, bev_h.long(), NY, NX, prior_flat, pix_h.long(),
        side_w=None, return_low_c=True)
    vis6, vis_lh = vh.side_vis6_geo(pts_s, sw_s, bev_s.long(), NY, NX)
    geo4 = torch.cat((vis_lh, geo4_h[:, 2:]), 1)
    vert64 = torch.cat((geo4, vis6, bm, lc, mc, hc), 1)
    return out_base, vert64, col


def build_dual_dataset(ids, case, *, include_bregman=True, fg_floor=None):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    vert_list, breg_list = [], []

    def split(seed, depth, semantic):
        if include_bregman and not varied:
            d3, q3, labels = rows.measurements(seed, depth, semantic, layout)
            geom, poses, grid = rows.stress.calibration(seed, probe.p.speed(seed))
            obs = rows.observed(labels)
            cams = list(zip(q3[:, 11:14:2].split(1), d3.split(1), obs.split(1)))
            breg_list.append(probe.lift.ground_maps(cams, geom, poses, (256, 704), grid,
                                                    (NY, NX), 'bregman'))
        return r.directional_split(depth, semantic)

    def angular(points, depth, semantic, context, assignment, offsets):
        ob, vert64, col = lift_dual_vis64_fg(points, depth, semantic, context, assignment, offsets, fg_floor=fg_floor)
        vert_list.append(F.pad(vert64[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    return data, torch.cat(vert_list).flatten(0, 1), (torch.cat(breg_list) if breg_list else None)


def fit_ray_residual(base_net, data, vert, ux, uy, ax, ay, seed, steps=1000):
    torch.manual_seed(seed)
    head = SparseRayGaugeHEOVVR()
    with torch.no_grad():
        uniq, inv = data.col.unique(return_inverse=True)
        h64_u, base_u = _base_h64_and_logits(base_net, data.features, uniq)
    params = list(head.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sample = _stratified_sampler(data.target[:, 1])
    for step in range(1, steps + 1):
        idxs = sample(1024)
        pu, pinv = inv[idxs].unique(return_inverse=True)
        cols = uniq[pu]
        res = head(vert, cols, h64_u[pu], ux, uy, ax, ay)
        logits = (base_u[pu] + res)[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        head.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return head.eval()


def fit_ray_e2e(data, vert, ux, uy, ax, ay, seed, steps=1000):
    torch.manual_seed(seed)
    net = SparseE2ERayHEOVVR()
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sample = _stratified_sampler(data.target[:, 1])
    for step in range(1, steps + 1):
        idxs = sample(1024)
        u, inv = data.col[idxs].unique(return_inverse=True)
        v_g = _sparse_gauge_from_padded(vert, u, ux, uy, ax, ay)
        z_g = _sparse_z_gauge(vert, u, ux, uy, ax, ay)
        logits = net.forward_precomputed(data.features, v_g, z_g, u)[inv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return net.eval()


def eval_ray_chunked(fn, vert_pad, uniq, ux, uy, ax, ay, *, z_flip=False, chunk=4096):
    outs = []
    for i in range(0, len(uniq), chunk):
        c = uniq[i:i + chunk]
        v_g = _sparse_gauge_from_padded(vert_pad, c, ux, uy, ax, ay)
        z_g = _sparse_z_gauge(vert_pad, c, ux, uy, ax, ay, z_flip=z_flip)
        outs.append(fn(i, i + len(c), c, v_g, z_g))
    return torch.cat(outs, dim=0)


def eval_pack_scene_batched(data, preds_list, n_scenes, case, anchor, strata):
    return syn.eval_pack(data, preds_list, n_scenes, case, anchor, strata)


def load_or_fit_refs(tr_nuc, tr_vert):
    if CKPT.is_file():
        ck = torch.load(CKPT, map_location='cpu', weights_only=True)
        tri_m = [he.s.Readout(height=False, width=36) for _ in range(3)]
        nuc_m = [he.s.Readout(height=False, width=36) for _ in range(3)]
        aniso_m = [he.AnisoOVVRHead() for _ in range(3)]
        he_iso_m = [he.HEOVVRHead() for _ in range(3)]
        for k in range(3):
            tri_m[k].load_state_dict(ck['tri_models'][k]); tri_m[k].eval()
            nuc_m[k].load_state_dict(ck['nuc_base'][k]); nuc_m[k].eval()
            aniso_m[k].load_state_dict(ck['aniso_m'][k]); aniso_m[k].eval()
            he_iso_m[k].load_state_dict(ck['he_m'][k]); he_iso_m[k].eval()
        print(f'[ray] Loaded cached reference models from {CKPT}', flush=True)
        return tri_m, nuc_m, aniso_m, he_iso_m
    tr_tri = syn.build_tri_dataset(TRAIN, 'train')
    tri_m = [s.fit(tr_tri, k, steps=1000) for k in range(3)]
    del tr_tri
    nuc_m = [s.fit(tr_nuc, k, steps=1000) for k in range(3)]
    aniso_m = [he.fit_residual(nuc_m[k], he.AnisoOVVRHead(), tr_nuc, tr_vert, k, steps=1000) for k in range(3)]
    he_iso_m = [he.fit_residual(nuc_m[k], he.HEOVVRHead(), tr_nuc, tr_vert, k, steps=1000, is_he=True) for k in range(3)]
    return tri_m, nuc_m, aniso_m, he_iso_m


def run(out_csv):
    t_start = time.perf_counter()
    _self_check_gauge()
    ux, uy, ax, ay = _gauge_tables()
    _rh = SparseRayGaugeHEOVVR()
    print(f'[ray] Self-check passed! ray_he_ovvr params={sum(p.numel() for p in _rh.parameters()):,}', flush=True)

    tr_nuc, tr_vert, tr_breg = build_dual_dataset(TRAIN, 'train', include_bregman=True, fg_floor=None)
    tri_m, nuc_m, aniso_m, he_iso_m = load_or_fit_refs(tr_nuc, tr_vert)

    t0 = time.perf_counter()
    ray_m = [fit_ray_residual(nuc_m[k], tr_nuc, tr_vert, ux, uy, ax, ay, k, steps=1000) for k in range(3)]
    ray_e2e_m = [fit_ray_e2e(tr_nuc, tr_vert, ux, uy, ax, ay, k, steps=1000) for k in range(3)]
    g_ray = [he.fit_breg_on_logits(
        lambda u, k=k: (lambda h, l: l + eval_ray_chunked(
            lambda i0, i1, c, vg, zg: ray_m[k].forward_precomputed(vg, zg, h[i0:i1]),
            tr_vert, u, ux, uy, ax, ay))(*_base_h64_and_logits(nuc_m[k], tr_nuc.features, u)),
        tr_nuc, tr_breg, k) for k in range(3)]
    g_e2e = [he.fit_breg_on_logits(
        lambda u, k=k: eval_ray_chunked(
            lambda i0, i1, c, vg, zg: ray_e2e_m[k].forward_precomputed(tr_nuc.features, vg, zg, c),
            tr_vert, u, ux, uy, ax, ay),
        tr_nuc, tr_breg, k) for k in range(3)]
    print(f'[ray] Fitted ray_he_ovvr + ray_e2e + breg in {time.perf_counter()-t0:.1f}s', flush=True)
    del tr_nuc, tr_vert, tr_breg

    t0 = time.perf_counter()
    tr_fg, tr_vfg, tr_bfg = build_dual_dataset(TRAIN, 'train', include_bregman=True, fg_floor=0.25)
    nuc_fg = [s.fit(tr_fg, k, steps=1000) for k in range(3)]
    ray_fg = [fit_ray_residual(nuc_fg[k], tr_fg, tr_vfg, ux, uy, ax, ay, k, steps=1000) for k in range(3)]
    g_fg = [he.fit_breg_on_logits(
        lambda u, k=k: (lambda h, l: l + eval_ray_chunked(
            lambda i0, i1, c, vg, zg: ray_fg[k].forward_precomputed(vg, zg, h[i0:i1]),
            tr_vfg, u, ux, uy, ax, ay))(*_base_h64_and_logits(nuc_fg[k], tr_fg.features, u)),
        tr_fg, tr_bfg, k) for k in range(3)]
    print(f'[ray] Fitted fg_floor=0.25 models in {time.perf_counter()-t0:.1f}s', flush=True)
    del tr_fg, tr_vfg, tr_bfg

    ckpt_out = Path('/tmp/priorocc-goal/ray_he_ovvr/models.pt')
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'ray_m': [x.state_dict() for x in ray_m],
        'ray_e2e_m': [x.state_dict() for x in ray_e2e_m],
        'g_ray': [x.state_dict() for x in g_ray],
        'g_e2e': [x.state_dict() for x in g_e2e],
        'nuc_fg': [x.state_dict() for x in nuc_fg],
        'ray_fg': [x.state_dict() for x in ray_fg],
        'g_fg': [x.state_dict() for x in g_fg],
    }, ckpt_out)

    names = (
        'tri_base', 'nuc_base', 'ovvr_aniso', 'he_ovvr_iso',
        'ray_he_ovvr', 'ray_he_ovvr_breg', 'ray_e2e', 'ray_e2e_breg',
        'ray_he_fg', 'ray_he_fg_breg', 'ray_zero', 'ray_swap', 'ray_zflip',
    )
    results = {n: {} for n in names}
    anchors = {n: {} for n in names}

    for case in CASES:
        te_tri = syn.build_tri_dataset(TEST, case)
        te_nuc, te_vert, te_breg = build_dual_dataset(TEST, case, include_bregman=(case != 'yaw'), fg_floor=None)
        te_fg, te_vfg, te_bfg = build_dual_dataset(TEST, case, include_bregman=(case != 'yaw'), fg_floor=0.25)
        strata = tol.voxel_strata(te_nuc, TEST) if case == 'bend' else None
        uniq_t, inv_t = te_tri.col.unique(return_inverse=True)
        uniq_n, inv_n = te_nuc.col.unique(return_inverse=True)
        uniq_f, inv_f = te_fg.col.unique(return_inverse=True)

        v_zero = _perturb_vert(te_vert, 'zero')
        v_swap = _perturb_vert(te_vert, 'swap')
        v_zflp = _perturb_vert(te_vert, 'zflip')
        g_feat = F.pad(te_breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if te_breg is not None else None
        g_feat_fg = F.pad(te_bfg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if te_bfg is not None else None

        # Precompute gauge tensors ONCE per unique column for ALL 3 seeds!
        def pre_gz(vpad, u, z_flip=False):
            v_g_list, z_g_list = [], []
            for i in range(0, len(u), 4096):
                c = u[i:i + 4096]
                v_g_list.append(_sparse_gauge_from_padded(vpad, c, ux, uy, ax, ay))
                z_g_list.append(_sparse_z_gauge(vpad, c, ux, uy, ax, ay, z_flip=z_flip))
            return v_g_list, z_g_list

        vg_n, zg_n = pre_gz(te_vert, uniq_n, False)
        vg_sw, zg_sw = pre_gz(v_swap, uniq_n, False)
        vg_zf, zg_zf = pre_gz(v_zflp, uniq_n, True)
        vg_fg, zg_fg = pre_gz(te_vfg, uniq_f, False)

        def apply_breg(scores, pred, gm, col, gf):
            if gf is None:
                return pred
            is_g = (pred == ROAD) | (pred == WALK)
            if is_g.any():
                delta = gm(gf, col[is_g])
                margin = scores[is_g, WALK] - scores[is_g, ROAD] + delta
                pred = pred.clone()
                pred[is_g] = torch.where(margin > 0, WALK, ROAD)
            return pred

        preds = {n: [] for n in names}
        with torch.no_grad():
            for k in range(3):
                _, lt = _base_h64_and_logits(tri_m[k], te_tri.features, uniq_t)
                preds['tri_base'].append(lt[inv_t, te_tri.target[:, 0]].argmax(-1))

                hb, lb = _base_h64_and_logits(nuc_m[k], te_nuc.features, uniq_n)
                p_nb = lb[inv_n, te_nuc.target[:, 0]].argmax(-1)
                preds['nuc_base'].append(p_nb)
                preds['ovvr_aniso'].append((lb + aniso_m[k](te_vert, uniq_n))[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['he_ovvr_iso'].append((lb + he_iso_m[k](te_vert, uniq_n, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))

                def run_head(head_k, vg_l, zg_l, h_u):
                    out = []
                    off = 0
                    for vg_c, zg_c in zip(vg_l, zg_l):
                        n_c = len(vg_c)
                        out.append(head_k.forward_precomputed(vg_c, zg_c, h_u[off:off + n_c]))
                        off += n_c
                    return torch.cat(out, dim=0)

                def run_e2e(e2e_k, feat, u, vg_l, zg_l):
                    out = []
                    off = 0
                    for vg_c, zg_c in zip(vg_l, zg_l):
                        n_c = len(vg_c)
                        out.append(e2e_k.forward_precomputed(feat, vg_c, zg_c, u[off:off + n_c]))
                        off += n_c
                    return torch.cat(out, dim=0)

                sc_r = (lb + run_head(ray_m[k], vg_n, zg_n, hb))[inv_n, te_nuc.target[:, 0]]
                p_r = sc_r.argmax(-1)
                preds['ray_he_ovvr'].append(p_r)
                preds['ray_he_ovvr_breg'].append(apply_breg(sc_r, p_r, g_ray[k], te_nuc.col, g_feat))

                sc_e = run_e2e(ray_e2e_m[k], te_nuc.features, uniq_n, vg_n, zg_n)[inv_n, te_nuc.target[:, 0]]
                p_e = sc_e.argmax(-1)
                preds['ray_e2e'].append(p_e)
                preds['ray_e2e_breg'].append(apply_breg(sc_e, p_e, g_e2e[k], te_nuc.col, g_feat))

                hfg, lfg = _base_h64_and_logits(nuc_fg[k], te_fg.features, uniq_f)
                sc_fg = (lfg + run_head(ray_fg[k], vg_fg, zg_fg, hfg))[inv_f, te_fg.target[:, 0]]
                p_fg = sc_fg.argmax(-1)
                preds['ray_he_fg'].append(p_fg)
                preds['ray_he_fg_breg'].append(apply_breg(sc_fg, p_fg, g_fg[k], te_fg.col, g_feat_fg))

                # Exact zero control (assert bit-equal to nuc_base!)
                z_res = torch.cat([
                    ray_m[k].forward_precomputed(
                        torch.zeros(len(vg_c), VERT64 * 5), torch.zeros(len(zg_c), NZ, 115),
                        hb[off:off + len(vg_c)])
                    for off, (vg_c, zg_c) in zip(range(0, len(uniq_n), 4096), zip(vg_n, zg_n))
                ], dim=0)
                p_z = (lb + z_res)[inv_n, te_nuc.target[:, 0]].argmax(-1)
                assert torch.equal(p_z, p_nb), f'ray_zero deviated from nuc_base on {case} seed {k}!'
                preds['ray_zero'].append(p_z)
                preds['ray_swap'].append((lb + run_head(ray_m[k], vg_sw, zg_sw, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['ray_zflip'].append((lb + run_head(ray_m[k], vg_zf, zg_zf, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))

        del vg_n, zg_n, vg_sw, zg_sw, vg_zf, zg_zf, vg_fg, zg_fg
        for name in names:
            if name.endswith('_breg') and g_feat is None:
                continue
            d_obj = te_tri if name == 'tri_base' else (te_fg if 'fg' in name else te_nuc)
            st_obj = None if name == 'tri_base' else (tol.voxel_strata(te_fg, TEST) if ('fg' in name and case == 'bend') else strata)
            res = eval_pack_scene_batched(d_obj, preds[name], len(TEST), case, anchors[name], st_obj)
            results[name].update(res)
            sc = s.metrics(res[case].sum(1))
            occ_s = ''
            if case == 'bend' and 'bend_occ_road' in res:
                oc = res['bend_occ_road'].mean(0)
                occ_s = f' occ_road={100*oc[0]/max(oc[1],1):.2f}'
            ex = ''
            if case in ('transverse', 'reverse'):
                b = 100 * res[f'{case}_both_correct_paired'].sum(1).mean() / res[f'{case}_both_correct_total'].sum()
                sp = 100 * res[f'{case}_spill_paired'].sum(1).mean() / res[f'{case}_spill_total'].sum()
                ex = f' b={b:.1f} sp={sp:.2f}'
            print(f'[ray] {case:10s} {name:16s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f} '
                  f'veg={sc["vegetation"].mean():.2f}{occ_s}{ex}', flush=True)
        del te_tri, te_nuc, te_vert, te_breg, te_fg, te_vfg, te_bfg

    pairs = [
        ('tri_base', 'ray_he_ovvr_breg'),
        ('tri_base', 'ray_e2e_breg'),
        ('tri_base', 'ray_he_fg_breg'),
        ('nuc_base', 'ray_he_ovvr'),
        ('nuc_base', 'ray_zero'),
        ('he_ovvr_iso', 'ray_he_ovvr'),
        ('ovvr_aniso', 'ray_he_ovvr'),
        ('ray_he_ovvr_breg', 'ray_e2e_breg'),
        ('ray_he_ovvr_breg', 'ray_he_fg_breg'),
        ('ray_swap', 'ray_he_ovvr'),
        ('ray_zflip', 'ray_he_ovvr'),
    ]
    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after',
                    'delta', 'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        for case in CASES:
            for ref, alt in pairs:
                if case not in results[ref] or case not in results[alt]:
                    continue
                st = s.paired_metrics(results[ref][case], results[alt][case])
                if case in ('transverse', 'reverse'):
                    st['both_correct'] = tol.c.suite.paired_change(results[ref], results[alt], f'{case}_both_correct')
                    st['spill'] = tol.c.suite.paired_change(results[ref], results[alt], f'{case}_spill')
                for metric in ('miou', 'geometry', 'recall', 'precision', 'road', 'sidewalk',
                               'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation',
                               'barrier', 'both_correct', 'spill'):
                    if metric not in st or st[metric]['interval'] is None:
                        continue
                    v = st[metric]
                    w.writerow([case, ref, alt, metric,
                                f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                *[f'{x:.5f}' for x in v['seeds']]])
    print(f'[ray] DONE in {time.perf_counter()-t_start:.1f}s -> {out_csv}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/ray_he_ovvr_3d_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
