"""Deep-Dive Study: Height-Equivariant SO(2)-Isotropic OVVR (HE-OVVR) on clean vis_v2.

Brand-new unseen split: 413000..413047 train / 414000..414063 test (3 seeds, 5 layouts).
Fixes two verified defects from Track E/F:
  1. Bayesian confidence shrinkage (tau=0.05) + side_vis6_geo signed vis_low/vis_high
     (eliminates 1e-5 frustum-edge noise-tail z_mean amplification and vis_low sign flip).
  2. SO(2)-isotropic [center, ring4_mean, diag4_mean] pooling + analytical continuous-Z
     basis synthesis Phi(z_k) + cross-gated frozen-base residual (bias=False, zero-init),
     directly fixing yaw pedestrian W/E anisotropy regression while preserving exact 0.000
     null invariance.

Models evaluated:
  - tri_base:          full 29-depth baseline (36*9 -> 32 -> 64 -> NZ*18)
  - nuc_base:          dual-budget h10 baseline (frozen reference)
  - wide_base:         parameter-matched 2D-only control (36*9 -> 64 -> 96 -> NZ*18)
  - ovvr_aniso:        anisotropic 3x3 OVVRHead on frozen nuc_base (vis_v2 ref)
  - ovvr_iso:          SO(2)-isotropic OVVRHead on frozen nuc_base
  - he_ovvr:           Height-Equivariant Continuous-Z + Isotropic Cross-Gated OVVR
  - he_ovvr_breg:      he_ovvr + 576-param class-isolated Bregman ground residual
  - e2e_he_ovvr_breg:  single-stage end-to-end joint base + detached-gate HE-OVVR + Bregman
  - he_geo_vis_only:   causal ablation (semantic bands masked to 0)
  - he_sem_only:       causal ablation (geo4 + vis6 masked to 0)
  - he_zero:           frozen negative control (vert=0 => exact 0.000 delta vs nuc_base)
  - he_swap:           frozen negative control (low<->high & front<->shadow swapped)
  - he_zflip:          frozen negative control (Phi(z_k) reversed along Z & low<->high swapped)
"""
import argparse
import copy
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


syn = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_unified_synergy_3d.py'))))
s, r, foot, probe, m, vh, tol = syn.s, syn.r, syn.foot, syn.probe, syn.m, syn.vh, syn.tol
rows = tol.rows
DecoupledGroundHead = syn.DecoupledGroundHead
_adam_step = syn._adam_step

TRAIN = range(413000, 413048)
TEST = range(414000, 414064)
CASES = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
ROAD, WALK = 11, 13
VERT64 = 64  # geo4(4) + vis6(6) + bm(3) + low_c(17) + mid_c(17) + high_c(17)
RING4_IDX = (1, 3, 5, 7)
DIAG4_IDX = (0, 2, 6, 8)


def lift_dual_vis64(points, d, q, context, assignment, offsets):
    """Dual-budget h10 lifting + clean vis_v2 64-ch vertical-visibility features."""
    xyz = r.place_within_cell(points, offsets).flatten(0, 1)
    sides = r.surface_sides(d)
    p = d.float()
    _, D, H, W = p.shape
    rk, tl = assignment
    peak = torch.maximum(rk * tl.amax(1, True), rk * tl.amin(1, True))
    hs = p * (1. + peak)
    cap = max(1, D // 3)
    kh = p > (1.0 / D)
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
                  dr_h, pix_h, bev_h, (1, 1, s.NY, s.NX, 19), None, None).squeeze(2)
    col = (base[:, 2:] + s.pool(ord_h.reshape(1, 1, -1, 1, 1), (q * tl).permute(0, 2, 3, 1),
                                dr_h, pix_h, bev_h, (1, 1, s.NY, s.NX, 17), None, None).squeeze(2)).clamp_min(0)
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
                                 dr_s, pix_s, bev_s, (1, 1, s.NY, s.NX, 17), None, None).squeeze(2))
    hit = r.class_surface(col / col.sum(1, True).clamp_min(1.))
    out_base = torch.cat((base[:, :2], hit + side, hit - side), 1)
    prior_flat = q.permute(0, 2, 3, 1).reshape(-1, 17)
    geo4_h, _, bm, lc, mc, hc = vh.site_tri_band_vis6(
        pts_h, hits_h, rk_h, bev_h.long(), s.NY, s.NX, prior_flat, pix_h.long(),
        side_w=None, return_low_c=True)
    vis6, vis_lh = vh.side_vis6_geo(pts_s, sw_s, bev_s.long(), s.NY, s.NX)
    geo4 = torch.cat((vis_lh, geo4_h[:, 2:]), 1)
    vert64 = torch.cat((geo4, vis6, bm, lc, mc, hc), 1)
    return out_base, vert64, col


def build_dual_dataset(ids, case, *, include_bregman=True):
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
                                                    (s.NY, s.NX), 'bregman'))
        return r.directional_split(depth, semantic)

    def angular(points, depth, semantic, context, assignment, offsets):
        ob, vert64, col = lift_dual_vis64(points, depth, semantic, context, assignment, offsets)
        vert_list.append(F.pad(vert64[0], (1, 1, 1, 1)).permute(2, 1, 0).contiguous())
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    return data, torch.cat(vert_list).flatten(0, 1), (torch.cat(breg_list) if breg_list else None)


def _offsets():
    return torch.tensor([i * (s.NY + 2) + j for i in (-1, 0, 1) for j in (-1, 0, 1)])


def _iso_stats(patch_9):
    """Collapse [M, 9, ...] into SO(2)-isotropic [center, ring4_mean, diag4_mean]."""
    c = patch_9[:, 4]
    ring = patch_9[:, RING4_IDX].mean(dim=1)
    diag = patch_9[:, DIAG4_IDX].mean(dim=1)
    return torch.cat((c, ring, diag), dim=-1)


def _base_h64_and_logits(net, feat, cols):
    patch = feat[cols[:, None] + net.offsets].flatten(1)
    h64 = net.layers[:4](patch)
    logits = net.layers[4](h64).view(-1, s.NZ, 18)
    return h64, logits


class Wide2DReadout(nn.Module):
    """Parameter-matched 2D-only control (36*9 -> 64 -> 96 -> NZ*18)."""
    def __init__(self, width=36):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 9, 64), nn.ReLU(),
            nn.Linear(64, 96), nn.Softplus(),
            nn.Linear(96, s.NZ * 18))
        self.register_buffer('offsets', _offsets())

    def forward(self, feat, cols, chunk=8192):
        if len(cols) <= chunk:
            return self.layers(feat[cols[:, None] + self.offsets].flatten(1)).view(-1, s.NZ, 18)
        return torch.cat([
            self.layers(feat[cols[i:i + chunk, None] + self.offsets].flatten(1)).view(-1, s.NZ, 18)
            for i in range(0, len(cols), chunk)
        ], dim=0)


class AnisoOVVRHead(nn.Module):
    def __init__(self, width=VERT64, hidden=48):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 9, hidden, bias=False), nn.ReLU(),
            nn.Linear(hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, s.NZ * 18, bias=False))
        nn.init.zeros_(self.layers[-1].weight)
        self.register_buffer('offsets', _offsets())

    def forward(self, vert, cols, chunk=8192):
        if len(cols) <= chunk:
            return self.layers(vert[cols[:, None] + self.offsets].flatten(1)).view(-1, s.NZ, 18)
        return torch.cat([
            self.layers(vert[cols[i:i + chunk, None] + self.offsets].flatten(1)).view(-1, s.NZ, 18)
            for i in range(0, len(cols), chunk)
        ], dim=0)


class IsoOVVRHead(nn.Module):
    """SO(2)-isotropic bias-free zero-init OVVR residual."""
    def __init__(self, width=VERT64, hidden=48):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width * 3, hidden, bias=False), nn.ReLU(),
            nn.Linear(hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, s.NZ * 18, bias=False))
        nn.init.zeros_(self.layers[-1].weight)
        self.register_buffer('offsets', _offsets())

    def forward(self, vert, cols, chunk=8192):
        if len(cols) <= chunk:
            patch = vert[cols[:, None] + self.offsets]  # [M, 9, C]
            return self.layers(_iso_stats(patch)).view(-1, s.NZ, 18)
        return torch.cat([
            self.layers(_iso_stats(vert[cols[i:i + chunk, None] + self.offsets])).view(-1, s.NZ, 18)
            for i in range(0, len(cols), chunk)
        ], dim=0)


class HEOVVRHead(nn.Module):
    """Height-Equivariant Continuous-Z Basis + SO(2)-Isotropic Cross-Gated OVVR.

    Both streams are strictly bias=False on vertical features and zero-initialized
    at their output layers, guaranteeing exact 0.000 residual when vert == 0.
    """
    def __init__(self, width=VERT64, z_hidden=32, c_hidden=48, base_dim=64):
        super().__init__()
        # Stream A: Per-Z shared physics decoder across all NZ heights
        self.z_net = nn.Sequential(
            nn.Linear(23 * 3, z_hidden, bias=False), nn.ReLU(),
            nn.Linear(z_hidden, 18, bias=False))
        nn.init.zeros_(self.z_net[-1].weight)
        # Stream B: Isotropic cross-gated column residual
        self.v_proj = nn.Linear(width * 3, c_hidden, bias=False)
        self.b_gate = nn.Linear(base_dim, c_hidden)
        self.c_out = nn.Sequential(
            nn.Linear(c_hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, s.NZ * 18, bias=False))
        nn.init.zeros_(self.c_out[-1].weight)
        self.register_buffer('offsets', _offsets())

    def _forward_chunk(self, vert, cols, base_h64, z_flip):
        patch = vert[cols[:, None] + self.offsets]  # [M, 9, 64]
        # Per-Z physics features computed identically on each neighbor, then isotropically pooled
        z_all = vh.synthesize_continuous_z(patch, nz=s.NZ)  # [M, 9, NZ, 23]
        if z_flip:
            z_all = z_all.flip(dims=(2,))
        z_iso = torch.cat((z_all[:, 4], z_all[:, RING4_IDX].mean(1), z_all[:, DIAG4_IDX].mean(1)), dim=-1)
        res_z = self.z_net(z_iso)  # [M, NZ, 18]

        iso_v = _iso_stats(patch)  # [M, 64*3]
        hv = F.relu(self.v_proj(iso_v))
        gate = 1.0 + torch.tanh(self.b_gate(base_h64.detach()))
        res_c = self.c_out(hv * gate).view(-1, s.NZ, 18)
        return res_z + res_c

    def forward(self, vert, cols, base_h64, *, z_flip=False, chunk=4096):
        if len(cols) <= chunk:
            return self._forward_chunk(vert, cols, base_h64, z_flip)
        return torch.cat([
            self._forward_chunk(vert, cols[i:i + chunk], base_h64[i:i + chunk], z_flip)
            for i in range(0, len(cols), chunk)
        ], dim=0)


class E2EHEOVVR(nn.Module):
    """Single-stage end-to-end unified base + detached-gate HE-OVVR."""
    def __init__(self, width=36):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(width * 9, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.Softplus(),
            nn.Linear(64, s.NZ * 18))
        self.he = HEOVVRHead()
        self.register_buffer('offsets', _offsets())

    def _forward_chunk(self, feat, vert, cols, z_flip):
        h64 = self.base[:4](feat[cols[:, None] + self.offsets].flatten(1))
        base_logits = self.base[4](h64).view(-1, s.NZ, 18)
        return base_logits + self.he._forward_chunk(vert, cols, h64.detach(), z_flip)

    def forward(self, feat, vert, cols, *, z_flip=False, chunk=4096):
        if len(cols) <= chunk:
            return self._forward_chunk(feat, vert, cols, z_flip)
        return torch.cat([
            self._forward_chunk(feat, vert, cols[i:i + chunk], z_flip)
            for i in range(0, len(cols), chunk)
        ], dim=0)


def _perturb_vert(vert, mode):
    v = vert.clone()
    if mode == 'zero':
        return torch.zeros_like(v)
    if mode == 'geo_vis_only':
        v[:, 13:] = 0.0
        return v
    if mode == 'sem_only':
        v[:, :10] = 0.0
        return v
    if mode == 'swap':
        # Swap vis_low <-> vis_high, front3 <-> shadow3, m_low <-> m_high, low_c <-> high_c
        v[:, 0], v[:, 1] = vert[:, 1].clone(), vert[:, 0].clone()
        v[:, 4:7], v[:, 7:10] = vert[:, 7:10].clone(), vert[:, 4:7].clone()
        v[:, 10], v[:, 12] = vert[:, 12].clone(), vert[:, 10].clone()
        v[:, 13:30], v[:, 47:64] = vert[:, 47:64].clone(), vert[:, 13:30].clone()
        return v
    if mode == 'zflip':
        # Swap low <-> high bands in column features alongside flipping Phi(z_k)
        v[:, 10], v[:, 12] = vert[:, 12].clone(), vert[:, 10].clone()
        v[:, 13:30], v[:, 47:64] = vert[:, 47:64].clone(), vert[:, 13:30].clone()
        return v
    return v


def _stratified_sampler(target_cls):
    sizes = torch.bincount(target_cls, minlength=18)
    counts = sizes.float()
    pool = target_cls.argsort()
    start = sizes.cumsum(0) - sizes

    def sample(batch=1024):
        cls = torch.multinomial(counts.sqrt(), batch, replacement=True)
        return pool[start[cls] + (torch.rand(batch) * counts[cls]).long().minimum(sizes[cls] - 1)]

    return sample


def fit_wide(data, seed, steps=1000):
    torch.manual_seed(seed)
    net = Wide2DReadout()
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sample = _stratified_sampler(data.target[:, 1])
    for step in range(1, steps + 1):
        idxs = sample(1024)
        u, inv = data.col[idxs].unique(return_inverse=True)
        logits = net(data.features, u)[inv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return net.eval()


def fit_residual(base_net, head, data, vert, seed, steps=1000, *, is_he=False, lr=0.004):
    torch.manual_seed(seed)
    with torch.no_grad():
        uniq, inv = data.col.unique(return_inverse=True)
        h64_u, base_u = _base_h64_and_logits(base_net, data.features, uniq)
    params = list(head.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sample = _stratified_sampler(data.target[:, 1])
    for step in range(1, steps + 1):
        idxs = sample(1024)
        pu, pinv = inv[idxs].unique(return_inverse=True)
        res = head(vert, uniq[pu], h64_u[pu]) if is_he else head(vert, uniq[pu])
        logits = (base_u[pu] + res)[pinv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        head.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, lr)
    return head.eval()


def fit_e2e(data, vert, seed, steps=1000):
    torch.manual_seed(seed)
    net = E2EHEOVVR()
    params = list(net.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sample = _stratified_sampler(data.target[:, 1])
    for step in range(1, steps + 1):
        idxs = sample(1024)
        u, inv = data.col[idxs].unique(return_inverse=True)
        logits = net(data.features, vert, u)[inv, data.target[idxs, 0]]
        loss = F.cross_entropy(logits, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.004)
    return net.eval()


def fit_breg_on_logits(fn_logits, data, breg, seed, steps=600):
    torch.manual_seed(seed)
    g_head = DecoupledGroundHead()
    g_feat = F.pad(breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2)
    ground_rows = torch.where((data.target[:, 1] == ROAD) | (data.target[:, 1] == WALK))[0]
    y_g = (data.target[ground_rows, 1] == WALK).float()
    with torch.no_grad():
        uniq, inv_g = data.col[ground_rows].unique(return_inverse=True)
        pred_u = fn_logits(uniq)
        margin_g = (pred_u[inv_g, data.target[ground_rows, 0], WALK]
                    - pred_u[inv_g, data.target[ground_rows, 0], ROAD])
    cols_g = data.col[ground_rows]
    params = list(g_head.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    for step in range(1, steps + 1):
        sel = torch.randint(0, len(ground_rows), (1024,))
        delta = g_head(g_feat, cols_g[sel])
        loss = F.binary_cross_entropy_with_logits(margin_g[sel] + delta, y_g[sel])
        g_head.zero_grad()
        loss.backward()
        _adam_step(params, moments, step, 0.008)
    return g_head.eval()


def count_params(mod):
    return sum(p.numel() for p in mod.parameters())


def run(out_csv):
    # Print exact parameter counts for transparent matched-capacity reporting
    _tb = Wide2DReadout()
    _he = HEOVVRHead()
    _an = AnisoOVVRHead()
    _is = IsoOVVRHead()
    _e2e = E2EHEOVVR()
    print(f'[he] params: wide_2d={count_params(_tb):,} | aniso_ovvr={count_params(_an):,} | '
          f'iso_ovvr={count_params(_is):,} | he_ovvr={count_params(_he):,} | '
          f'e2e_he_ovvr={count_params(_e2e):,} (base+he)', flush=True)

    tr_tri = syn.build_tri_dataset(TRAIN, 'train')
    tri_models = [s.fit(tr_tri, k, steps=1000) for k in range(3)]
    print(f'[he] params: tri/nuc_base={count_params(tri_models[0]):,} | '
          f'base+he_ovvr={count_params(tri_models[0])+count_params(_he):,}', flush=True)
    del tr_tri

    tr_nuc, tr_vert, tr_breg = build_dual_dataset(TRAIN, 'train', include_bregman=True)
    tr_gv = _perturb_vert(tr_vert, 'geo_vis_only')
    tr_sm = _perturb_vert(tr_vert, 'sem_only')

    nuc_base = [s.fit(tr_nuc, k, steps=1000) for k in range(3)]
    wide_m = [fit_wide(tr_nuc, k, steps=1000) for k in range(3)]
    aniso_m = [fit_residual(nuc_base[k], AnisoOVVRHead(), tr_nuc, tr_vert, k, steps=1000) for k in range(3)]
    iso_m = [fit_residual(nuc_base[k], IsoOVVRHead(), tr_nuc, tr_vert, k, steps=1000) for k in range(3)]
    he_m = [fit_residual(nuc_base[k], HEOVVRHead(), tr_nuc, tr_vert, k, steps=1000, is_he=True) for k in range(3)]
    he_gv_m = [fit_residual(nuc_base[k], HEOVVRHead(), tr_nuc, tr_gv, k, steps=1000, is_he=True) for k in range(3)]
    he_sm_m = [fit_residual(nuc_base[k], HEOVVRHead(), tr_nuc, tr_sm, k, steps=1000, is_he=True) for k in range(3)]
    e2e_m = [fit_e2e(tr_nuc, tr_vert, k, steps=1000) for k in range(3)]

    g_he = [fit_breg_on_logits(
        lambda u, k=k: (lambda h, l: l + he_m[k](tr_vert, u, h))(*_base_h64_and_logits(nuc_base[k], tr_nuc.features, u)),
        tr_nuc, tr_breg, k) for k in range(3)]
    g_e2e = [fit_breg_on_logits(
        lambda u, k=k: e2e_m[k](tr_nuc.features, tr_vert, u),
        tr_nuc, tr_breg, k) for k in range(3)]
    ckpt_dir = Path('/tmp/priorocc-goal/he_ovvr')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        'tri_models': [m_.state_dict() for m_ in tri_models],
        'nuc_base': [m_.state_dict() for m_ in nuc_base],
        'wide_m': [m_.state_dict() for m_ in wide_m],
        'aniso_m': [m_.state_dict() for m_ in aniso_m],
        'iso_m': [m_.state_dict() for m_ in iso_m],
        'he_m': [m_.state_dict() for m_ in he_m],
        'he_gv_m': [m_.state_dict() for m_ in he_gv_m],
        'he_sm_m': [m_.state_dict() for m_ in he_sm_m],
        'e2e_m': [m_.state_dict() for m_ in e2e_m],
        'g_he': [m_.state_dict() for m_ in g_he],
        'g_e2e': [m_.state_dict() for m_ in g_e2e],
    }, ckpt_dir / 'models.pt')
    del tr_nuc, tr_vert, tr_gv, tr_sm, tr_breg
    print('[he] Fitted all 10 model families on 413000..413047', flush=True)

    names = (
        'tri_base', 'nuc_base', 'wide_base', 'ovvr_aniso', 'ovvr_iso',
        'he_ovvr', 'he_ovvr_breg', 'e2e_he_ovvr', 'e2e_he_ovvr_breg',
        'he_geo_vis_only', 'he_sem_only', 'he_zero', 'he_swap', 'he_zflip',
    )
    results = {n: {} for n in names}
    anchors = {n: {} for n in names}

    for case in CASES:
        te_tri = syn.build_tri_dataset(TEST, case)
        te_nuc, te_vert, te_breg = build_dual_dataset(TEST, case, include_bregman=(case != 'yaw'))
        strata = tol.voxel_strata(te_nuc, TEST) if case == 'bend' else None
        uniq_t, inv_t = te_tri.col.unique(return_inverse=True)
        uniq_n, inv_n = te_nuc.col.unique(return_inverse=True)
        v_zero = _perturb_vert(te_vert, 'zero')
        v_swap = _perturb_vert(te_vert, 'swap')
        v_zflp = _perturb_vert(te_vert, 'zflip')
        v_gv = _perturb_vert(te_vert, 'geo_vis_only')
        v_sm = _perturb_vert(te_vert, 'sem_only')
        g_feat = F.pad(te_breg, (1, 1, 1, 1)).permute(0, 3, 2, 1).reshape(-1, 2) if te_breg is not None else None

        def apply_breg(scores, pred, gm, col):
            if g_feat is None:
                return pred
            is_g = (pred == ROAD) | (pred == WALK)
            if is_g.any():
                delta = gm(g_feat, col[is_g])
                margin = scores[is_g, WALK] - scores[is_g, ROAD] + delta
                pred = pred.clone()
                pred[is_g] = torch.where(margin > 0, WALK, ROAD)
            return pred

        preds = {n: [] for n in names}
        with torch.no_grad():
            for k in range(3):
                _, lt = _base_h64_and_logits(tri_models[k], te_tri.features, uniq_t)
                preds['tri_base'].append(lt[inv_t, te_tri.target[:, 0]].argmax(-1))

                hb, lb = _base_h64_and_logits(nuc_base[k], te_nuc.features, uniq_n)
                p_nb = lb[inv_n, te_nuc.target[:, 0]].argmax(-1)
                preds['nuc_base'].append(p_nb)
                preds['wide_base'].append(wide_m[k](te_nuc.features, uniq_n)[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['ovvr_aniso'].append((lb + aniso_m[k](te_vert, uniq_n))[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['ovvr_iso'].append((lb + iso_m[k](te_vert, uniq_n))[inv_n, te_nuc.target[:, 0]].argmax(-1))

                sc_he = (lb + he_m[k](te_vert, uniq_n, hb))[inv_n, te_nuc.target[:, 0]]
                p_he = sc_he.argmax(-1)
                preds['he_ovvr'].append(p_he)
                preds['he_ovvr_breg'].append(apply_breg(sc_he, p_he, g_he[k], te_nuc.col))

                sc_e2e = e2e_m[k](te_nuc.features, te_vert, uniq_n)[inv_n, te_nuc.target[:, 0]]
                p_e2e = sc_e2e.argmax(-1)
                preds['e2e_he_ovvr'].append(p_e2e)
                preds['e2e_he_ovvr_breg'].append(apply_breg(sc_e2e, p_e2e, g_e2e[k], te_nuc.col))

                preds['he_geo_vis_only'].append((lb + he_gv_m[k](v_gv, uniq_n, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['he_sem_only'].append((lb + he_sm_m[k](v_sm, uniq_n, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))

                sc_z = (lb + he_m[k](v_zero, uniq_n, hb))[inv_n, te_nuc.target[:, 0]]
                p_z = sc_z.argmax(-1)
                assert torch.equal(p_z, p_nb), f'he_zero deviated from nuc_base on {case} seed {k}!'
                preds['he_zero'].append(p_z)
                preds['he_swap'].append((lb + he_m[k](v_swap, uniq_n, hb))[inv_n, te_nuc.target[:, 0]].argmax(-1))
                preds['he_zflip'].append((lb + he_m[k](v_zflp, uniq_n, hb, z_flip=True))[inv_n, te_nuc.target[:, 0]].argmax(-1))

        for name in names:
            if name.endswith('_breg') and g_feat is None:
                continue
            d_obj = te_tri if name == 'tri_base' else te_nuc
            res = syn.eval_pack(d_obj, preds[name], len(TEST), case, anchors[name],
                                strata if d_obj is te_nuc else None)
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
            print(f'[he] {case:10s} {name:16s} miou={sc["miou"].mean():.3f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                  f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} '
                  f'truck={sc["truck"].mean():.2f} wall={sc["wall"].mean():.2f} '
                  f'veg={sc["vegetation"].mean():.2f}{occ_s}{ex}', flush=True)
        del te_tri, te_nuc, te_vert, te_breg

    pairs = [
        ('tri_base', 'nuc_base'),
        ('tri_base', 'he_ovvr'),
        ('tri_base', 'he_ovvr_breg'),
        ('tri_base', 'e2e_he_ovvr'),
        ('tri_base', 'e2e_he_ovvr_breg'),
        ('nuc_base', 'wide_base'),
        ('nuc_base', 'ovvr_aniso'),
        ('nuc_base', 'ovvr_iso'),
        ('nuc_base', 'he_ovvr'),
        ('nuc_base', 'he_ovvr_breg'),
        ('nuc_base', 'he_geo_vis_only'),
        ('nuc_base', 'he_sem_only'),
        ('nuc_base', 'he_zero'),
        ('wide_base', 'he_ovvr'),
        ('ovvr_aniso', 'ovvr_iso'),
        ('ovvr_aniso', 'he_ovvr'),
        ('ovvr_iso', 'he_ovvr'),
        ('he_ovvr_breg', 'e2e_he_ovvr_breg'),
        ('he_swap', 'he_ovvr'),
        ('he_zflip', 'he_ovvr'),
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


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/he_ovvr_3d_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.csv)
