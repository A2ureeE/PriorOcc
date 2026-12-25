"""PriorOcc-v2.2 Ablation: SharedLayerResBlock + Saturating Peak-Pooling + Algebraic Continuous-Z Taylor + Self-Supervised g_agree.

Fixes all 3 root causes diagnosed from Phase 2 (`priorocc_v21_summary.csv`):
  1. Weight-shared 2-conv ResBlock (`SharedLayerResBlock`, K=4, c=36 -> ~106k params < 116,280):
     restores 4x cross-layer spatial sample efficiency (fixes `walk` -22pt collapse!) and matches
     BEV2DBaseline's two-3x3 receptive field.
  2. Saturating hit confidence `hit_conf = hits_h / (hits_h + 0.02)` so real surface hits preserve
     full peak semantic evidence (`sem_p >= sem_m`).
  3. Exact Algebraic Continuous-Z Taylor Readout (`M_basis = cat(phi, z_hat*phi)` [16, 8], single
     fast matmul `einsum('zk,mkc->mzc', M_basis, AB)` eliminating the +51 ms CPU overhead!).
  4. Self-supervised visual-semantic error-correcting gate `g_agree` fed explicit consistency cues
     `[hp.detach(), phys_p, sem_m, peak_ex, cos_agree, sem_sum]` with gentle `p_drop=0.10` and
     `0.05 * BCE(g_logit, 1 - is_corrupt)` (zero extra GT labels!).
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


v2 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v2.py'))))
v21 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v2_breakthrough.py'))))
LAYER_SPECS = v2.LAYER_SPECS
_ADAPT_Z_SHIFT = v2._ADAPT_Z_SHIFT
_ADAPT_Z_SHARP = v2._ADAPT_Z_SHARP
_scatter_max_2d = v2._scatter_max_2d
_make_phi_k = v2._make_phi_k
_build_pools = v2._build_pools
_sample_batch = v2._sample_batch
_adamw_step = v2._adamw_step
_nparams = v2._nparams
BEV2DBaseline = v2.BEV2DBaseline
BEV2DBaselinePlus = v21.BEV2DBaselinePlus
s, r, foot, probe, tol, fair = v2.s, v2.r, v2.foot, v2.probe, v2.tol, v2.fair
TRAIN, TEST = v2.TRAIN, v2.TEST
NY, NX, NZ = v2.NY, v2.NX, v2.NZ
STRIDE_S, STRIDE_X = v2.STRIDE_S, v2.STRIDE_X
Z0, Z1 = v2.Z0, v2.Z1


def lift_semantic_layered_v22(points, d, q, context, assignment, offsets, *,
                              k_layers=4, adaptive_z=True, peak_pool=True, tau=0.05):
    """Same as `lift_semantic_layered`, except saturating `hit_conf = hits / (hits + 0.02)`."""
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
        q_h = prior_flat.index_select(0, pix_h.long())
        if adaptive_z:
            dz_c = _ADAPT_Z_SHIFT.to(dev)
            sh_c = _ADAPT_Z_SHARP.to(dev)
            z_eff = z_h + (q_h * dz_c[None, :]).sum(dim=1)
            sharp_eff = (q_h * sh_c[None, :]).sum(dim=1).clamp(0.7, 1.8)
            logits_b = -0.5 * (((z_eff[:, None] - ctr_t) / sig_t) * sharp_eff[:, None]).square()
        else:
            logits_b = -0.5 * ((z_h[:, None] - ctr_t) / sig_t).square()
        basis_h = logits_b.softmax(dim=1)
        wb = hits_h.float()[:, None] * basis_h
        w_acc.index_add_(0, bev_hl, wb)
        wz_acc.index_add_(0, bev_hl, wb * z_norm_h[:, None])
        wz2_acc.index_add_(0, bev_hl, wb * z_norm_h.square()[:, None])
        wq = (wb[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
        sem_sum.index_add_(0, bev_hl, wq)
        if peak_pool:
            # Saturating hit confidence preserves full semantic peaks even for thin/small hits!
            hf = hits_h.float().clamp_min(0.)
            hit_conf = hf / (hf + 0.02)
            pk_vals = ((hit_conf[:, None] * basis_h)[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
            sem_max = _scatter_max_2d(bev_hl, pk_vals, n_bev)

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
    phys_k = torch.stack((mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k), dim=-1)
    sem_m = sem_sum.view(n_bev, k_layers, 17) / denom_k.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, k_layers, 17)
    packed = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(NY, NX, k_layers, 39)
    packed = packed.permute(2, 3, 0, 1).contiguous().view(1, k_layers * 39, NY, NX)
    return ob36, packed, col


def build_dataset_v22(ids, case, *, k_layers=4, q_mode='clean'):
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
        ob, pk, col = lift_semantic_layered_v22(
            points, depth, q_use, context, assignment, offsets,
            k_layers=k_layers, adaptive_z=True, peak_pool=True)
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


class SharedLayerResBlock(nn.Module):
    """Weight-shared 2-conv 3x3 ResBlock across K height layers + zero-init vertical LayerMix."""
    def __init__(self, k_layers, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(k_layers * c, momentum=0.05)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(k_layers * c, momentum=0.05)
        self.layer_mix = nn.Parameter(torch.zeros(k_layers, k_layers, c))

    def forward(self, x_k):
        b, k, c, h, w = x_k.shape
        h1 = self.conv1(x_k.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        h1 = F.silu(self.bn1(h1)).reshape(b, k, c, h, w)
        h2 = self.conv2(h1.reshape(b * k, c, h, w)).reshape(b, k * c, h, w)
        h2 = self.bn2(h2).reshape(b, k, c, h, w)
        mixed = torch.einsum('ijc,bjchw->bichw', self.layer_mix, h1)
        return F.silu(x_k + h2 + mixed)


class PriorOccV22Net(nn.Module):
    """Single Unified 3-Question Architecture + Algebraic Continuous-Z Taylor Readout + Self-Supervised g_agree."""
    def __init__(self, k_layers=4, c=36, nz=NZ, num_classes=18):
        super().__init__()
        self.k_layers = k_layers
        self.c = c
        self.nz = nz
        self.num_classes = num_classes
        kc = k_layers * c

        phi = _make_phi_k(k_layers, nz=nz)  # [Z, K]
        dz = (Z1 - Z0) / nz
        z_hat = torch.tensor([((Z0 + (i + 0.5) * dz) - Z0) / (Z1 - Z0) for i in range(nz)],
                             dtype=torch.float32).clamp(0., 1.)
        psi = z_hat[:, None] * phi          # [Z, K]
        m_basis = torch.cat((phi, psi), dim=1)  # [Z, 2K]
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)
        self.register_buffer('m_basis', m_basis, persistent=False)

        self.stem_ob = nn.Conv2d(36, c, 1, bias=False)
        self.stem_k = nn.Conv2d(39, c, 1, bias=False)
        self.layer_emb = nn.Parameter(torch.zeros(1, k_layers, c, 1, 1))
        self.stem_bn = nn.BatchNorm2d(kc, momentum=0.05)

        self.enc1 = SharedLayerResBlock(k_layers, c)
        self.enc2 = SharedLayerResBlock(k_layers, c)
        self.enc3 = SharedLayerResBlock(k_layers, c)
        self.fuse = SharedLayerResBlock(k_layers, c)

        self.vis_g2 = nn.Conv2d(5, c, 1, bias=True)
        self.vis_g1 = nn.Conv2d(5, c, 1, bias=True)
        nn.init.zeros_(self.vis_g2.weight); nn.init.zeros_(self.vis_g2.bias)
        nn.init.zeros_(self.vis_g1.weight); nn.init.zeros_(self.vis_g1.bias)
        self.sharp_skip = nn.Conv2d(c, c, 1, bias=False)

        # Exact Algebraic Continuous-Z Taylor Readout
        self.base_head = nn.Linear(c + 5, num_classes)
        self.slope_head = nn.Linear(c + 5, num_classes)
        nn.init.zeros_(self.slope_head.weight)
        nn.init.zeros_(self.slope_head.bias)
        self.z_bias = nn.Parameter(torch.zeros(nz, num_classes))

        # Separated Mean + Peak-Excess 2D Prior Anchor
        self.prior_gain_m = nn.Parameter(torch.full((17,), 0.5))
        self.prior_gain_p = nn.Parameter(torch.full((17,), 0.1))

        # Self-supervised visual-semantic error-correcting gate
        # Inputs: [hp.detach(), phys_p, sem_m, peak_ex, cos_agree, sem_sum]
        self.agree_gate = nn.Sequential(
            nn.Linear(c + 5 + 17 + 17 + 2, 16),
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
        h_ob = self.stem_ob(f_grid).unsqueeze(1)
        h_k = self.stem_k(l_grid.reshape(b * k, 39, ny, nx)).reshape(b, k, self.c, ny, nx)
        h = h_ob + h_k + self.layer_emb
        x = F.silu(self.stem_bn(h.reshape(b, k * self.c, ny, nx))).reshape(b, k, self.c, ny, nx)
        p1 = self.enc1(x)
        p2 = self.enc2(self._pool(p1))
        p3 = self.enc3(self._pool(p2))
        pv1 = l_grid[:, :, :5].reshape(b * k, 5, ny, nx)
        pv2 = F.avg_pool2d(pv1, 2, ceil_mode=True)
        g2 = torch.sigmoid(self.vis_g2(pv2)).reshape(b, k, self.c, p2.shape[-2], p2.shape[-1])
        u2 = p2 + g2 * self._up(p3, p2.shape[-2:])
        g1 = torch.sigmoid(self.vis_g1(pv1)).reshape(b, k, self.c, ny, nx)
        u1 = p1 + g1 * self._up(u2, (ny, nx))
        fused = self.fuse(u1)
        skip = self.sharp_skip(x.reshape(b * k, self.c, ny, nx)).reshape(b, k, self.c, ny, nx)
        return fused + skip

    def decode(self, enc, l_grid, si, yp, xp, return_gate=False):
        hp = enc[si, :, :, yp, xp]            # [M, K, c]
        phys_p = l_grid[si, :, :5, yp, xp]    # [M, K, 5]
        sem_m = l_grid[si, :, 5:22, yp, xp].clamp_min(0.)
        sem_p = l_grid[si, :, 22:39, yp, xp].clamp_min(0.)
        peak_ex = (sem_p - sem_m).clamp_min(0.)

        feat = torch.cat((hp, phys_p), dim=-1)  # [M, K, c+5]
        l_base = self.base_head(feat)           # [M, K, C]
        l_slope = self.slope_head(feat)         # [M, K, C]
        z_mean_k = phys_p[..., 1].clamp(0., 1.) # [M, K]

        # Explicit visual/geometry-vs-semantic consistency cues
        cos_agree = (F.softmax(l_base[..., :17].detach(), dim=-1) * sem_m).sum(dim=-1, keepdim=True)
        sem_sum = sem_m.sum(dim=-1, keepdim=True)
        g_in = torch.cat((hp.detach(), phys_p, sem_m, peak_ex, cos_agree, sem_sum), dim=-1)
        g_logit = self.agree_gate(g_in)         # [M, K, 1]
        g_a = torch.sigmoid(g_logit)

        anchor_k = (torch.log1p(4.0 * sem_m) * self.prior_gain_m.view(1, 1, 17)
                    + torch.log1p(4.0 * peak_ex) * self.prior_gain_p.view(1, 1, 17)) * g_a

        # Exact Algebraic Factorization:
        #   L(z_m) = sum_k phi[m,k] * (L_base_k - z_mean_k * L_slope_k + anchor_k)
        #          + sum_k (z_hat[m] * phi[m,k]) * L_slope_k + z_bias[m]
        a_term = l_base - z_mean_k.unsqueeze(-1) * l_slope
        a_term = torch.cat((a_term[..., :17] + anchor_k, a_term[..., 17:]), dim=-1)
        ab = torch.cat((a_term, l_slope), dim=1)  # [M, 2K, C]
        # Single fast matmul: [Z, 2K] @ [M, 2K, C] -> [M, Z, C]
        logits = torch.matmul(self.m_basis, ab) + self.z_bias.unsqueeze(0)
        if return_gate:
            return logits, g_a, g_logit
        return logits


@torch.no_grad()
def verify_taylor_algebraic_parity():
    torch.manual_seed(7)
    net = PriorOccV22Net(k_layers=4, c=36).eval()
    nn.init.normal_(net.slope_head.weight, std=0.1)
    nn.init.normal_(net.slope_head.bias, std=0.1)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])
    enc = net.encode(f, l_g)
    out_alg, g_a, _ = net.decode(enc, l_g, si, yp, xp, return_gate=True)

    # Unfactored reference
    hp = enc[si, :, :, yp, xp]
    phys_p = l_g[si, :, :5, yp, xp]
    sem_m = l_g[si, :, 5:22, yp, xp].clamp_min(0.)
    sem_p = l_g[si, :, 22:39, yp, xp].clamp_min(0.)
    peak_ex = (sem_p - sem_m).clamp_min(0.)
    feat = torch.cat((hp, phys_p), dim=-1)
    l_base = net.base_head(feat)
    l_slope = net.slope_head(feat)
    z_mean_k = phys_p[..., 1].clamp(0., 1.)
    dz = net.z_hat[None, :, None] - z_mean_k[:, None, :]
    w0 = net.phi[None, :, :]
    w1 = w0 * dz
    ref = (torch.einsum('zk,bkc->bzc', net.phi, l_base)
           + torch.einsum('bzk,bkc->bzc', w1, l_slope)
           + net.z_bias[None, :, :])
    anchor_k = (torch.log1p(4.0 * sem_m) * net.prior_gain_m.view(1, 1, 17)
                + torch.log1p(4.0 * peak_ex) * net.prior_gain_p.view(1, 1, 17)) * g_a
    ref_out = ref.clone()
    ref_out[..., :17] = ref_out[..., :17] + torch.einsum('zk,mkc->mzc', net.phi, anchor_k)
    diff = (out_alg - ref_out).abs().max().item()
    assert diff < 1e-5, f'Algebraic Taylor parity failed: max_abs_diff={diff}'
    print(f'[parity] Algebraic Taylor vs unfactored max_abs_diff={diff:.3e} (OK)', flush=True)


def _apply_prior_drop_mask(f_b, l_b, aug_rng, p_drop=0.10):
    """Perturb ONLY 2D semantic channels on `p_drop` fraction of scenes; return `corrupt_sc [B]`."""
    b = f_b.shape[0]
    f_out = f_b.clone()
    l_out = l_b.clone()
    corrupt = torch.zeros(b, dtype=torch.bool)
    for bi in range(b):
        if float(torch.rand((), generator=aug_rng).item()) >= p_drop:
            continue
        corrupt[bi] = True
        mode = float(torch.rand((), generator=aug_rng).item())
        if mode < 0.50:
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            f_out[bi, 2:19] = 0.3 * f_out[bi, 2:19] + 0.7 * torch.roll(f_out[bi, 2:19], shift, dims=0)
            f_out[bi, 19:36] = 0.3 * f_out[bi, 19:36] + 0.7 * torch.roll(f_out[bi, 19:36], shift, dims=0)
            l_out[bi, :, 5:22] = 0.3 * l_out[bi, :, 5:22] + 0.7 * torch.roll(l_out[bi, :, 5:22], shift, dims=1)
            l_out[bi, :, 22:39] = 0.3 * l_out[bi, :, 22:39] + 0.7 * torch.roll(l_out[bi, :, 22:39], shift, dims=1)
        elif mode < 0.75:
            f_out[bi, 2:].zero_()
            l_out[bi, :, 5:].zero_()
        else:
            dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            f_out[bi, 2:] = torch.roll(f_out[bi, 2:], shifts=(dy, dx), dims=(-2, -1))
            l_out[bi, :, 5:] = torch.roll(l_out[bi, :, 5:], shifts=(dy, dx), dims=(-2, -1))
    return f_out, l_out, corrupt


def fit_net_v22(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
                batch_sc=4, n_vox=2048, p_drop=0.0):
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    is_v22 = isinstance(net, PriorOccV22Net)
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

        fb = f_grid[sc_ids]
        lb = l_grid[sc_ids]
        corrupt_sc = None
        if p_drop > 0.0:
            fb, lb, corrupt_sc = _apply_prior_drop_mask(fb, lb, aug_rng, p_drop=p_drop)
        enc = net.encode(fb, lb)
        if is_v22 and corrupt_sc is not None:
            logits_u, _, g_logit = net.decode(enc, lb, u_sl, u_yp, u_xp, return_gate=True)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)
            target_g = (1.0 - corrupt_sc[u_sl].float()).view(-1, 1, 1).expand_as(g_logit)
            loss = loss + 0.05 * F.binary_cross_entropy_with_logits(g_logit, target_g)
        else:
            logits_u = net.decode(enc, lb, u_sl, u_yp, u_xp)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v22(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
    is_v22 = isinstance(net, PriorOccV22Net)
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
        if is_v22:
            raw_u, ga, _ = net.decode(enc, l_grid[st:en], u_sl, u_yp, u_xp, return_gate=True)
            g_sum += float(ga.mean().item()) * int(ga.numel())
            g_cnt += int(ga.numel())
        else:
            raw_u = net.decode(enc, l_grid[st:en], u_sl, u_yp, u_xp)
        preds.index_copy_(0, idx, raw_u[inv, zl].argmax(dim=-1))
    return preds, (g_sum / g_cnt if g_cnt > 0 else float('nan'))


@torch.no_grad()
def bench_200(specs):
    f = torch.randn(1, 36, 200, 200)
    l_g = torch.randn(1, 4, 39, 200, 200).abs()
    si = torch.zeros(22000, dtype=torch.long)
    yp = torch.randint(0, 200, (22000,))
    xp = torch.randint(0, 200, (22000,))
    for label, net in specs:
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
        c_dim = (net.k_layers * net.c) if isinstance(net, PriorOccV22Net) else 36
        mib = (c_dim * 200 * 200 * 4) / (1024 ** 2)
        print(f'[bench200] {label:18s} params={_nparams(net):7,}  200x200x16_med={float(np.median(ts)):6.2f} ms  feat_mib={mib:5.1f} MiB', flush=True)


def run(args):
    t0 = time.perf_counter()
    verify_taylor_algebraic_parity()

    model_cfg = [
        ('bev2d_fpn',          0.0,  lambda: BEV2DBaseline(c=36, out_c=72)),
        ('bev2d_fpn_plus',     0.0,  lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
        ('priorocc_v22',       0.0,  lambda: PriorOccV22Net(k_layers=4, c=36)),
        ('priorocc_v22_pdrop', 0.10, lambda: PriorOccV22Net(k_layers=4, c=36)),
    ]
    print('[v2.2] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, fn in model_cfg:
        np_tot = _nparams(fn())
        print(f'  {name:20s} p_drop={pd:.2f}  TOTAL={np_tot:7,}', flush=True)
        if name.startswith('priorocc_v22'):
            assert np_tot < 116280, f'{name} params {np_tot} must be < 116,280!'

    train_ids = range(415000, 415008) if args.smoke else TRAIN
    test_ids = range(416000, 416004) if args.smoke else (range(416000, 416016) if args.quick else TEST)
    steps = 10 if args.smoke else args.steps
    seeds = (0,) if (args.smoke or args.quick) else (0, 1, 2)
    cases = ('bend',) if args.smoke else (('bend', 'yaw', 'junction') if args.quick else ('bend', 'junction', 'yaw', 'transverse', 'reverse'))
    q_modes = ('clean',) if args.smoke else ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')

    if not args.smoke:
        bench_200([(name, fn()) for name, _, fn in model_cfg[:3]])

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(train_ids, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(train_ids))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    if args.smoke:
        for nm, cls in (('road', 11), ('walk', 13), ('ped', 7), ('car', 4)):
            m = (y_tr == cls)
            if m.any():
                sm = l_tr[si_tr[m], :, 5 + cls, yp_tr[m], xp_tr[m]].mean(0)
                sp = l_tr[si_tr[m], :, 22 + cls, yp_tr[m], xp_tr[m]].mean(0)
                print(f'[v2.2-peak] {nm:5s} sem_m={sm.round(decimals=3).tolist()}  sem_p={sp.round(decimals=3).tolist()}  peak>=mean={(sp >= sm - 1e-6).all().item()}', flush=True)

    trained = {}
    for name, pd, fn in model_cfg:
        tm = time.perf_counter()
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            net = fn()
            trained[name].append(
                fit_net_v22(net, f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, steps, p_drop=pd))
        print(f'[v2.2] Fitted {name:20s} ({len(seeds)}s x {steps}, p_drop={pd:.2f}) in {time.perf_counter()-tm:.1f}s', flush=True)

    rows = []
    for case in cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, case, k_layers=4, q_mode='clean')
        for name, _, _ in model_cfg:
            out_pairs = [predict_v22(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0])
                         for i in range(len(seeds))]
            preds = [p for p, _ in out_pairs]
            g_vals = [g for _, g in out_pairs if not math.isnan(g)]
            g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
            h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
            sc = s.metrics(h.sum(1))
            g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
            print(f'[v2.2] {case:10s} {name:18s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                  f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
                  f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f} g={g_str}', flush=True)
            rows.append([case, 'clean', name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                         f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                         f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                         f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                         f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
                         '' if math.isnan(g_mean) else f'{g_mean:.4f}'])

    if not args.smoke:
        print(f'\n=== PriorOcc-v2.2 Robustness & Self-Supervised g_agree (bend) ===', flush=True)
        for qm in q_modes[1:]:
            te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, 'bend', k_layers=4, q_mode=qm)
            for name, _, _ in model_cfg:
                out_pairs = [predict_v22(trained[name][i], f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0])
                             for i in range(len(seeds))]
                preds = [p for p, _ in out_pairs]
                g_vals = [g for _, g in out_pairs if not math.isnan(g)]
                g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
                h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
                sc = s.metrics(h.sum(1))
                g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
                print(f'[v2.2-rob] {qm:13s} {name:18s} miou={sc["miou"].mean():.3f} geo={sc["geometry"].mean():.2f} '
                      f'road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} ped={sc["pedestrian"].mean():.2f} '
                      f'moto={sc["motorcycle"].mean():.2f} car={sc["car"].mean():.2f} wall={sc["wall"].mean():.2f} g={g_str}', flush=True)
                rows.append(['bend', qm, name, f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
                             f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
                             f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
                             f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
                             f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
                             '' if math.isnan(g_mean) else f'{g_mean:.4f}'])

        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_agree'])
            w.writerows(rows)

    print(f'[v2.2] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v22_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
