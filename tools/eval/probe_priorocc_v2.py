"""PriorOcc-v2: Bold Unified End-to-End Layered Spatial Representation Prototype.

Directly implements the clean, non-stacked PriorOcc-v2 architecture blueprint while
keeping the 2D semantic prior strictly at the front of the pipeline:
  1. Native K-layer lifting directly from DualLift's Hit-Nucleus + Side-Support sites
     (zero extra ray projection!), supporting K=3, K=4, K=6.
  2. Semantic-Adaptive Height Allocation (`adaptive_z`): per-class physical vertical
     centering offsets (tight ground band, separated VRU band, tall structure band).
  3. Per-Layer Continuous Height Moments: Bayesian-shrunk [m_k, z_mean_k, z_std_k,
     v_free_k, v_occ_k] INSIDE every layer k (retains continuous Z, zero fixed-bin loss).
  4. Small-Object Peak-Preserving Dual Pooling (`peak_pool`): alongside mass-normalized
     mean semantics `sem_mean_k`, stores per-layer peak semantic evidence
     `sem_peak_k = scatter_reduce('amax', hit_w * q)` so tiny VRUs (ped/moto/bike/cone)
     never vanish when diluted by dominant road/wall rays.
  5. ONE single unified spatial network + ONE single primary Occ decoder (ZERO RayHead,
     ZERO GroundHead, ZERO occ_head+delta double prediction, ONE CE loss):
       - Tri/K-Layer FPN (1x/2x/4x batched 2D convs, per-layer BN2d)
       - Zero-init depthwise-vertical LayerMix ([K, K, c])
       - Visibility-Gated Top-Down Fusion (g_vis from [m_k, z_m_k, z_s_k, v_free_k, v_occ_k])
       - Zero-blur 1x1 Sharp Peak-Preserving Skip from stem to fused output
       - Error-Correcting Visual-Semantic Agreement Gate (`error_gate`) on the direct
         2D-prior anchor so the network can actively suppress wrong/confused SegFormer priors!
  6. 100% isolated per-seed RNG (`sample_rng` + `init_rng`, zero confound possible).
"""
import argparse
import csv
import math
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


fair = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_fair_and_robust_3d.py'))))
s, r, foot, probe, vh, tol, syn, ray = (
    fair.s, fair.r, fair.foot, fair.probe, fair.vh, fair.tol, fair.syn, fair.ray
)
TRAIN = fair.TRAIN
TEST = fair.TEST
NY, NX, NZ = fair.NY, fair.NX, fair.NZ
STRIDE_S, STRIDE_X = fair.STRIDE_S, fair.STRIDE_X
Z0, Z1 = -1.0, 5.4

# Physical layer presets (centers & sigmas in meters)
LAYER_SPECS = {
    3: ((0.0, 1.2, 2.8), (0.40, 0.70, 1.10)),
    4: ((0.0, 0.7, 1.6, 3.0), (0.32, 0.48, 0.70, 1.10)),
    6: ((0.0, 0.5, 1.1, 1.8, 2.6, 3.8), (0.28, 0.36, 0.45, 0.55, 0.70, 0.95)),
}

# Semantic-adaptive vertical sharpness & height prior offsets (meters) per nuScenes 17 classes:
# ground (11=road, 13=sidewalk, 14=terrain) tighten strongly around low z;
# VRUs (2=bike, 6=moto, 7=ped, 8=cone) sharpen around mid height to separate from road!
_ADAPT_Z_SHIFT = torch.tensor([
    0.0,   # 0 others
    0.0,   # 1 barrier
    -0.05, # 2 bicycle
    0.0,   # 3 bus
    0.0,   # 4 car
    0.0,   # 5 construction
    -0.05, # 6 motorcycle
    0.0,   # 7 pedestrian
    -0.10, # 8 traffic_cone
    0.0,   # 9 trailer
    0.0,   # 10 truck
    -0.20, # 11 driveable_surface (pull tight to ground)
    0.0,   # 12 other_flat
    -0.18, # 13 sidewalk
    -0.15, # 14 terrain
    0.15,  # 15 manmade / wall
    0.10,  # 16 vegetation
], dtype=torch.float32)

_ADAPT_Z_SHARP = torch.tensor([
    1.0, 1.1, 1.3, 0.9, 1.0, 0.9, 1.3, 1.3, 1.4, 0.9, 0.9,
    1.6, 1.2, 1.5, 1.3, 0.9, 0.9,
], dtype=torch.float32)


def _make_phi_k(k_layers, nz=NZ, z0=Z0, z1=Z1):
    ctrs, sigs = LAYER_SPECS[k_layers]
    dz = (z1 - z0) / nz
    z_k = torch.tensor([z0 + (i + 0.5) * dz for i in range(nz)], dtype=torch.float32)
    ctr = torch.tensor(ctrs, dtype=torch.float32)[None, :]
    sig = torch.tensor(sigs, dtype=torch.float32)[None, :]
    return (-0.5 * ((z_k[:, None] - ctr) / sig).square()).softmax(dim=1)  # [NZ, K]


def _scatter_max_2d(bev_idx, vals, n_bev):
    """Exact per-pillar max over [S, C] into [n_bev, C], safe for empty bev_idx."""
    out = vals.new_zeros((n_bev, vals.shape[1]))
    if bev_idx.numel() == 0:
        return out
    idx = bev_idx[:, None].expand(-1, vals.shape[1])
    return out.scatter_reduce(0, idx, vals, reduce='amax', include_self=True)


def lift_semantic_layered(points, d, q, context, assignment, offsets, *,
                          k_layers=4, adaptive_z=True, peak_pool=True, tau=0.05):
    """Native K-layer lifting directly on DualLift Hit-Nucleus + Side-Support sites.

    Produces:
      - ob36:   [1, 36, NY, NX] standard BEV features (same as DualLift)
      - phys_k: [1, K, 5, NY, NX] = [mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k]
      - sem_m:  [1, K, 17, NY, NX] mass-normalized mean semantic per layer
      - sem_p:  [1, K, 17, NY, NX] peak-preserving max semantic per layer (or zeros if !peak_pool)
      - col:    [1, 17, NY, NX]
    """
    ctrs, sigs = LAYER_SPECS[k_layers]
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
    ob36 = torch.cat((base[:, :2], hit + side, hit - side), 1)

    # ---- Native K-Layer Lifting (Hit-Nucleus + Side-Support, ZERO extra ray projection!) ----
    n_bev = NY * NX
    dev = pts_h.device
    ctr_t = torch.tensor(ctrs, device=dev, dtype=torch.float32)[None, :]
    sig_t = torch.tensor(sigs, device=dev, dtype=torch.float32)[None, :]
    prior_flat = q.permute(0, 2, 3, 1).reshape(-1, 17).float()

    w_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    wz_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    wz2_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    sem_sum = torch.zeros((n_bev, k_layers * 17), device=dev, dtype=torch.float32)
    sem_max = torch.zeros((n_bev, k_layers * 17), device=dev, dtype=torch.float32)

    if bev_h.numel() > 0:
        bev_hl = bev_h.long()
        z_h = pts_h[:, 2]
        z_norm_h = ((z_h - Z0) / (Z1 - Z0)).clamp(0., 1.)
        q_h = prior_flat.index_select(0, pix_h.long())  # [S, 17]
        if adaptive_z:
            dz_c = _ADAPT_Z_SHIFT.to(dev)
            sh_c = _ADAPT_Z_SHARP.to(dev)
            z_eff = z_h + (q_h * dz_c[None, :]).sum(dim=1)
            sharp_eff = (q_h * sh_c[None, :]).sum(dim=1).clamp(0.7, 1.8)
            logits_b = -0.5 * (((z_eff[:, None] - ctr_t) / sig_t) * sharp_eff[:, None]).square()
        else:
            logits_b = -0.5 * ((z_h[:, None] - ctr_t) / sig_t).square()
        basis_h = logits_b.softmax(dim=1)  # [S, K]
        wb = hits_h.float()[:, None] * basis_h  # [S, K]
        w_acc.index_add_(0, bev_hl, wb)
        wz_acc.index_add_(0, bev_hl, wb * z_norm_h[:, None])
        wz2_acc.index_add_(0, bev_hl, wb * z_norm_h.square()[:, None])
        wq = (wb[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
        sem_sum.index_add_(0, bev_hl, wq)
        if peak_pool:
            # Peak-preserving pooling (confidence-bounded hit weight * semantic prob)
            # Notice: uses basis_h * q_h * min(1, 4*hits_h) so single strong VRU hit stays bright!
            hit_conf = (hits_h.float() * 4.0).clamp(0., 1.)
            pk_vals = ((hit_conf[:, None] * basis_h)[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
            sem_max = _scatter_max_2d(bev_hl, pk_vals, n_bev)

    # Free-air / shadow visibility per layer on existing Side-Support sites
    vf_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    vo_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    if bev_s.numel() > 0:
        bev_sl = bev_s.long()
        z_s = pts_s[:, 2]
        basis_s = (-0.5 * ((z_s[:, None] - ctr_t) / sig_t).square()).softmax(dim=1)
        sw = sw_s.float()
        vf_acc.index_add_(0, bev_sl, sw.clamp_min(0.)[:, None] * basis_s)
        vo_acc.index_add_(0, bev_sl, (-sw).clamp_min(0.)[:, None] * basis_s)

    w_tot = w_acc.sum(dim=1, keepdim=True) + tau
    denom_k = w_acc + tau
    mass_k = w_acc / w_tot
    conf_k = w_acc / denom_k
    z_mean_k = wz_acc / denom_k
    raw_var = (wz2_acc / denom_k - z_mean_k.square()).clamp_min(0.)
    z_std_k = conf_k * raw_var.sqrt()
    v_free_k = torch.log1p(vf_acc * 2.0)
    v_occ_k = torch.log1p(vo_acc * 2.0)
    phys_k = torch.stack((mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k), dim=-1)  # [n_bev, K, 5]
    sem_m = sem_sum.view(n_bev, k_layers, 17) / denom_k.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, k_layers, 17)
    # Return packed [1, K*(5+17+17), NY, NX] for easy caching
    packed = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(NY, NX, k_layers, 39)
    packed = packed.permute(2, 3, 0, 1).contiguous().view(1, k_layers * 39, NY, NX)
    return ob36, packed, col


def build_layered_dataset(ids, case, *, k_layers=4, adaptive_z=True, peak_pool=True, q_mode='clean'):
    layout = tol.thin.layout_for(case) if case in tol.CASES else probe.g.bend
    varied = case == 'yaw'
    l_list = []
    counter = [0]

    def split(seed, depth, semantic):
        q_use = fair._perturb_q(semantic, q_mode, seed)
        counter[0] += 1
        return r.directional_split(depth, q_use)

    def angular(points, depth, semantic, context, assignment, offsets):
        q_use = fair._perturb_q(semantic, q_mode, ids[counter[0] - 1]) if q_mode != 'clean' else semantic
        ob, pk, col = lift_semantic_layered(
            points, depth, q_use, context, assignment, offsets,
            k_layers=k_layers, adaptive_z=adaptive_z, peak_pool=peak_pool)
        l_list.append(pk)
        return ob, col

    data = s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=angular)
    n = len(ids)
    f_grid = data.features.view(n, NX + 2, NY + 2, 36)[:, 1:-1, 1:-1, :].permute(0, 3, 2, 1).contiguous()
    l_grid = torch.cat(l_list, dim=0).view(n, k_layers, 39, NY, NX).contiguous()
    col = data.col
    si = torch.div(col, STRIDE_S, rounding_mode='floor')
    rem = col - si * STRIDE_S
    xp = torch.div(rem, STRIDE_X, rounding_mode='floor') - 1
    yp = (rem % STRIDE_X) - 1
    return data, f_grid, l_grid, si, yp, xp


class BEV2DBaseline(nn.Module):
    """Height-collapsed pure-2D FPN baseline (ob36 only, matched ~116k params)."""
    def __init__(self, c=36, out_c=72, nz=NZ, num_classes=18):
        super().__init__()
        self.nz = nz
        self.num_classes = num_classes
        self.stem = nn.Sequential(nn.Conv2d(36, c, 1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU())
        def blk():
            return nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU(),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05),
            )
        self.b1, self.b2, self.b3 = blk(), blk(), blk()
        self.fuse = nn.Sequential(nn.Conv2d(c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c, momentum=0.05), nn.SiLU())
        self.head = nn.Linear(out_c, nz * num_classes)

    def encode(self, f_grid, _l_grid):
        p1 = F.silu((h := self.stem(f_grid)) + self.b1(h))
        p2_in = F.avg_pool2d(p1, 2, ceil_mode=True)
        p2 = F.silu(p2_in + self.b2(p2_in))
        p3_in = F.avg_pool2d(p2, 2, ceil_mode=True)
        p3 = F.silu(p3_in + self.b3(p3_in))
        u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + F.interpolate(u2, size=p1.shape[-2:], mode='bilinear', align_corners=False)
        return self.fuse(u1)

    def decode(self, enc, _l_grid, si, yp, xp):
        return self.head(enc[si, :, yp, xp]).view(-1, self.nz, self.num_classes)


class LayerBlock(nn.Module):
    def __init__(self, k_layers, c):
        super().__init__()
        self.conv_sp = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn_sp = nn.BatchNorm2d(k_layers * c, momentum=0.05)
        self.conv_ch = nn.Conv2d(c, c, 1, bias=False)
        self.bn_ch = nn.BatchNorm2d(k_layers * c, momentum=0.05)
        self.layer_w = nn.Parameter(torch.zeros(k_layers, k_layers, c))

    def forward(self, x_k):
        b, k, c, h, w = x_k.shape
        hs = self.conv_sp(x_k.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        hs = F.silu(self.bn_sp(hs)).reshape(b, k, c, h, w)
        hc = self.conv_ch(hs.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        out = x_k + self.bn_ch(hc).reshape(b, k, c, h, w)
        out = out + torch.einsum('ijc,bjchw->bichw', self.layer_w, hs)
        return F.silu(out)


class PriorOccV2Net(nn.Module):
    """Single Unified Network + Single Primary Occ Decoder (zero stacked residual heads)."""
    def __init__(self, k_layers=4, c=20, nz=NZ, num_classes=18,
                 use_peak=True, use_vis_gate=True, use_sharp_skip=True, use_error_gate=True):
        super().__init__()
        self.k_layers = k_layers
        self.c = c
        self.nz = nz
        self.num_classes = num_classes
        self.use_peak = use_peak
        self.use_vis_gate = use_vis_gate
        self.use_sharp_skip = use_sharp_skip
        self.use_error_gate = use_error_gate
        self.register_buffer('phi', _make_phi_k(k_layers, nz=nz), persistent=False)

        in_k = 5 + 17 + (17 if use_peak else 0)
        self.stem_ob = nn.Conv2d(36, c, 1, bias=False)
        self.stem_k = nn.Conv2d(in_k, c, 1, bias=False)
        self.layer_emb = nn.Parameter(torch.zeros(1, k_layers, c, 1, 1))
        self.stem_bn = nn.BatchNorm2d(k_layers * c, momentum=0.05)

        self.enc1 = LayerBlock(k_layers, c)
        self.enc2 = LayerBlock(k_layers, c)
        self.enc3 = LayerBlock(k_layers, c)
        self.fuse = LayerBlock(k_layers, c)

        if use_vis_gate:
            self.vis_g2 = nn.Conv2d(5, c, 1, bias=True)
            self.vis_g1 = nn.Conv2d(5, c, 1, bias=True)
            nn.init.zeros_(self.vis_g2.weight); nn.init.zeros_(self.vis_g2.bias)
            nn.init.zeros_(self.vis_g1.weight); nn.init.zeros_(self.vis_g1.bias)
        if use_sharp_skip:
            self.sharp_skip = nn.Conv2d(c, c, 1, bias=False)

        # Single Primary Occ Decoder (zero occ_head + delta double prediction!)
        self.head = nn.Linear(k_layers * c, nz * num_classes)
        self.prior_gain = nn.Parameter(torch.full((17,), 0.5))
        if use_error_gate:
            # Visual-semantic agreement gate: actively suppresses wrong/confused 2D priors!
            self.agree_gate = nn.Sequential(
                nn.Linear(c + 5 + 17, 16),
                nn.SiLU(),
                nn.Linear(16, 1),
            )
            nn.init.zeros_(self.agree_gate[-1].weight)
            nn.init.constant_(self.agree_gate[-1].bias, 1.0)

    def _pool(self, x_k):
        b, k, c, h, w = x_k.shape
        return F.avg_pool2d(x_k.reshape(b * k, c, h, w), 2, ceil_mode=True).reshape(
            b, k, c, (h + 1) // 2, (w + 1) // 2)

    def _up(self, hi, hw):
        b, k, c, _, _ = hi.shape
        return F.interpolate(hi.reshape(b * k, c, hi.shape[-2], hi.shape[-1]),
                             size=hw, mode='bilinear', align_corners=False).reshape(b, k, c, hw[0], hw[1])

    def encode(self, f_grid, l_grid):
        b, k, _, ny, nx = l_grid.shape
        phys = l_grid[:, :, :5]
        sem_m = l_grid[:, :, 5:22]
        if self.use_peak:
            sem_in = torch.cat((phys, sem_m, l_grid[:, :, 22:39]), dim=2)
        else:
            sem_in = torch.cat((phys, sem_m), dim=2)
        h_ob = self.stem_ob(f_grid).unsqueeze(1)
        h_k = self.stem_k(sem_in.reshape(b * k, -1, ny, nx)).reshape(b, k, self.c, ny, nx)
        h = h_ob + h_k + self.layer_emb
        x = F.silu(self.stem_bn(h.reshape(b, k * self.c, ny, nx))).reshape(b, k, self.c, ny, nx)
        p1 = self.enc1(x)
        p2 = self.enc2(self._pool(p1))
        p3 = self.enc3(self._pool(p2))
        up2 = self._up(p3, p2.shape[-2:])
        if self.use_vis_gate:
            pv1 = phys.reshape(b * k, 5, ny, nx)
            pv2 = F.avg_pool2d(pv1, 2, ceil_mode=True)
            g2 = torch.sigmoid(self.vis_g2(pv2)).reshape(b, k, self.c, p2.shape[-2], p2.shape[-1])
            u2 = p2 + g2 * up2
            up1 = self._up(u2, (ny, nx))
            g1 = torch.sigmoid(self.vis_g1(pv1)).reshape(b, k, self.c, ny, nx)
            u1 = p1 + g1 * up1
        else:
            u2 = p2 + up2
            u1 = p1 + self._up(u2, (ny, nx))
        fused = self.fuse(u1)
        if self.use_sharp_skip:
            fused = fused + self.sharp_skip(x.reshape(b * k, self.c, ny, nx)).reshape(b, k, self.c, ny, nx)
        return fused  # [B, K, c, Y, X]

    def decode(self, enc, l_grid, si, yp, xp):
        hp = enc[si, :, :, yp, xp]  # [M, K, c]
        logits = self.head(hp.reshape(hp.shape[0], -1)).view(-1, self.nz, self.num_classes)
        phys_p = l_grid[si, :, :5, yp, xp]  # [M, K, 5]
        sem_src = l_grid[si, :, 22:39, yp, xp] if self.use_peak else l_grid[si, :, 5:22, yp, xp]
        sem_log = torch.log1p(sem_src.clamp_min(0.) * 4.0)  # [M, K, 17]
        if self.use_error_gate:
            g_a = torch.sigmoid(self.agree_gate(torch.cat((hp, phys_p, sem_src), dim=-1)))  # [M, K, 1]
            sem_log = sem_log * g_a
        sem_z = torch.einsum('kb,mbc->mkc', self.phi, sem_log)
        out = logits.clone()
        out[..., :17] = out[..., :17] + sem_z * self.prior_gain.view(1, 1, 17)
        return out


def _nparams(m):
    return sum(p.numel() for p in m.parameters())


def _adamw_step(params, moments, step, lr, wd=1e-4, beta1=0.9, beta2=0.999, eps=1e-8):
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    with torch.no_grad():
        for p, (m, v) in zip(params, moments):
            if p.grad is None:
                continue
            g = p.grad
            if wd and p.ndim >= 2:
                p.mul_(1.0 - lr * wd)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            p.addcdiv_(m / bc1, (v / bc2).sqrt().add_(eps), value=-lr)


def _build_pools(si, y_cls, n_scenes):
    cw = torch.bincount(y_cls, minlength=18).float().sqrt()
    pools = []
    for sc in range(n_scenes):
        m_sc = (si == sc).nonzero(as_tuple=False).squeeze(-1)
        ys = y_cls.index_select(0, m_sc)
        pools.append({int(c): m_sc[ys == c] for c in ys.unique().tolist()})
    return pools, cw


def _sample_batch(pools, scene_ids, n_vox, cw, rng):
    buckets = {}
    for sc in scene_ids:
        for c, idx in pools[sc].items():
            buckets.setdefault(c, []).append(idx)
    wm = torch.zeros_like(cw)
    cats = {}
    for c, lst in buckets.items():
        cat = lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)
        cats[c] = cat
        wm[c] = cw[c]
    dc = torch.multinomial(wm, n_vox, replacement=True, generator=rng)
    out = torch.empty(n_vox, dtype=torch.long)
    for c, cat in cats.items():
        m = (dc == c).nonzero(as_tuple=False).squeeze(-1)
        if m.numel() > 0:
            out.index_copy_(0, m, cat.index_select(0, torch.randint(0, len(cat), (m.numel(),), generator=rng)))
    return out


def fit_net(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps, batch_sc=4, n_vox=2048):
    # Strictly isolated RNG per run so ALL models draw identical scene/voxel batches!
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    net.train()
    for step in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        sc_ids = torch.randperm(n_sc, generator=sample_rng)[:min(batch_sc, n_sc)].tolist()
        lmap = {sc: li for li, sc in enumerate(sc_ids)}
        v_idx = _sample_batch(pools, sc_ids, n_vox, cw, sample_rng)
        s_loc = torch.tensor([lmap[int(x)] for x in si.index_select(0, v_idx).tolist()], dtype=torch.long)
        y_b = y_cls.index_select(0, v_idx)
        z_b = z_idx.index_select(0, v_idx)
        yp_b = yp.index_select(0, v_idx)
        xp_b = xp.index_select(0, v_idx)
        pkey = (s_loc * NY + yp_b) * NX + xp_b
        ukey, inv = pkey.unique(return_inverse=True)
        u_sl = torch.div(ukey, NY * NX, rounding_mode='floor')
        u_rem = ukey - u_sl * (NY * NX)
        u_yp = torch.div(u_rem, NX, rounding_mode='floor')
        u_xp = u_rem - u_yp * NX

        enc = net.encode(f_grid[sc_ids], l_grid[sc_ids])
        logits_u = net.decode(enc, l_grid[sc_ids], u_sl, u_yp, u_xp)
        loss = F.cross_entropy(logits_u[inv, z_b], y_b)
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_net(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    for st in range(0, n_sc, chunk_sc):
        en = min(n_sc, st + chunk_sc)
        idx = ((si >= st) & (si < en)).nonzero(as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        sl = si.index_select(0, idx) - st
        ypl = yp.index_select(0, idx)
        xpl = xp.index_select(0, idx)
        zl = z_idx.index_select(0, idx)
        pkey = (sl * NY + ypl) * NX + xpl
        ukey, inv = pkey.unique(return_inverse=True)
        u_sl = torch.div(ukey, NY * NX, rounding_mode='floor')
        u_rem = ukey - u_sl * (NY * NX)
        u_yp = torch.div(u_rem, NX, rounding_mode='floor')
        u_xp = u_rem - u_yp * NX
        enc = net.encode(f_grid[st:en], l_grid[st:en])
        raw_u = net.decode(enc, l_grid[st:en], u_sl, u_yp, u_xp)
        preds.index_copy_(0, idx, raw_u[inv, zl].argmax(dim=-1))
    return preds


@torch.no_grad()
def bench_200(specs):
    f = torch.randn(1, 36, 200, 200)
    si = torch.zeros(22000, dtype=torch.long)
    yp = torch.randint(0, 200, (22000,))
    xp = torch.randint(0, 200, (22000,))
    for label, net, k in specs:
        l_g = torch.randn(1, k, 39, 200, 200).abs()
        net.eval()
        for _ in range(2):
            enc = net.encode(f, l_g)
            _ = net.decode(enc, l_g, si, yp, xp)
        ts = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            enc = net.encode(f, l_g)
            _ = net.decode(enc, l_g, si, yp, xp)
            ts.append((time.perf_counter_ns() - t0) * 1e-6)
        c_dim = 36 if isinstance(net, BEV2DBaseline) else k * net.c
        mib = (c_dim * 200 * 200 * 4) / (1024 ** 2)
        print(f'[bench200] {label:14s} params={_nparams(net):7,}  200x200x16_med={float(np.median(ts)):6.2f} ms  feat_mib={mib:5.1f} MiB', flush=True)


def run(args):
    t0 = time.perf_counter()
    # (name, k_layers, adaptive_z, peak_pool, builder)
    model_cfg = [
        ('bev2d_fpn',   3, False, False, lambda: BEV2DBaseline(c=36, out_c=72)),
        ('v2_k3_base',  3, False, False, lambda: PriorOccV2Net(k_layers=3, c=24, use_peak=False, use_vis_gate=False, use_sharp_skip=False, use_error_gate=False)),
        ('v2_k4_base',  4, False, False, lambda: PriorOccV2Net(k_layers=4, c=20, use_peak=False, use_vis_gate=False, use_sharp_skip=False, use_error_gate=False)),
        ('v2_k4_peak',  4, False, True,  lambda: PriorOccV2Net(k_layers=4, c=20, use_peak=True,  use_vis_gate=False, use_sharp_skip=False, use_error_gate=False)),
        ('v2_k4_full',  4, True,  True,  lambda: PriorOccV2Net(k_layers=4, c=20, use_peak=True,  use_vis_gate=True,  use_sharp_skip=True,  use_error_gate=True)),
        ('v2_k6_full',  6, True,  True,  lambda: PriorOccV2Net(k_layers=6, c=16, use_peak=True,  use_vis_gate=True,  use_sharp_skip=True,  use_error_gate=True)),
    ]
    print('[v2] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, k, _, _, fn in model_cfg:
        print(f'  {name:14s} K={k}  TOTAL={_nparams(fn()):7,}', flush=True)

    train_ids = range(415000, 415004) if args.smoke else TRAIN
    test_ids = range(416000, 416004) if args.smoke else (range(416000, 416016) if args.quick else TEST)
    steps = 10 if args.smoke else args.steps
    seeds = (0,) if (args.smoke or args.quick) else (0, 1, 2)
    cases = ('bend',) if args.smoke else (('bend', 'yaw') if args.quick else ('bend', 'junction', 'yaw', 'transverse', 'reverse'))
    q_modes = ('clean',) if args.smoke else ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')

    if not args.smoke:
        bench_200([
            ('bev2d_fpn',  model_cfg[0][4](), 3),
            ('v2_k3_base', model_cfg[1][4](), 3),
            ('v2_k4_full', model_cfg[4][4](), 4),
            ('v2_k6_full', model_cfg[5][4](), 6),
        ])

    # Build only unique dataset variants (k, adaptive_z, peak_pool)
    ds_keys = sorted(set((k, ad, pk) for _, k, ad, pk, _ in model_cfg))
    tr_cache = {}
    for dk in ds_keys:
        tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_layered_dataset(
            train_ids, 'train', k_layers=dk[0], adaptive_z=dk[1], peak_pool=dk[2], q_mode='clean')
        pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(train_ids))
        tr_cache[dk] = (f_tr, l_tr, si_tr, yp_tr, xp_tr, tr_d.target[:, 0], tr_d.target[:, 1], pools, cw)
        if args.smoke and dk[2]:
            pk_nonzero = (l_tr[:, :, 22:39].abs().sum() > 0).item()
            print(f'[v2-smoke] dk={dk} l_grid={tuple(l_tr.shape)} peak_nonzero={pk_nonzero}', flush=True)

    trained = {}
    for name, k, ad, pk, fn in model_cfg:
        tm = time.perf_counter()
        f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw = tr_cache[(k, ad, pk)]
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            net = fn()
            trained[name].append(fit_net(net, f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, steps))
        print(f'[v2] Fitted {name:14s} ({len(seeds)}s x {steps}) in {time.perf_counter()-tm:.1f}s', flush=True)
    del tr_cache

    rows = []
    for case in cases:
        te_cache = {}
        for dk in ds_keys:
            te_cache[dk] = build_layered_dataset(
                test_ids, case, k_layers=dk[0], adaptive_z=dk[1], peak_pool=dk[2], q_mode='clean')
        for name, k, ad, pk, _ in model_cfg:
            te_d, f_te, l_te, si_te, yp_te, xp_te = te_cache[(k, ad, pk)]
            preds = [predict_net(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0]) for i in range(len(seeds))]
            h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
            sc = s.metrics(h.sum(1))
            print(f'[v2] {case:10s} {name:12s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
                  f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f}', flush=True)
            rows.append([case, 'clean', name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                         f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                         f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                         f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                         f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}'])
        del te_cache

    if not args.smoke:
        print(f'\n=== PriorOcc-v2 Robustness & Error-Semantic Ablation (bend, q_modes={q_modes[1:]}) ===', flush=True)
        for qm in q_modes[1:]:
            te_cache = {}
            for dk in ds_keys:
                te_cache[dk] = build_layered_dataset(
                    test_ids, 'bend', k_layers=dk[0], adaptive_z=dk[1], peak_pool=dk[2], q_mode=qm)
            for name, k, ad, pk, _ in model_cfg:
                te_d, f_te, l_te, si_te, yp_te, xp_te = te_cache[(k, ad, pk)]
                preds = [predict_net(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0]) for i in range(len(seeds))]
                h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
                sc = s.metrics(h.sum(1))
                print(f'[v2-rob] {qm:13s} {name:12s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                      f'road={sc["road"].mean():.2f} ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                      f'car={sc["car"].mean():.2f} wall={sc["wall"].mean():.2f}', flush=True)
                rows.append(['bend', qm, name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                             f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                             f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                             f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                             f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}'])
            del te_cache

        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation'])
            w.writerows(rows)

    print(f'[v2] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=400)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v2_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
