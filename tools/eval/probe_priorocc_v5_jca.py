"""Stage 1 (/goal): PriorOcc-v5 (PriorOccUniNet-JCA) Controlled Ablation & 3-Seed Confirmation.

Unifies three architectural advances inside a SINGLE shared spatial network (< 110k params,
exact `g=0` semantic invariance `diff == 0.0`, 2-pass clean DualBN training):
  1. 3-Regime Unified Global+Local Belief Revision (`v5_3reg`):
     Reuses `diag_pil [B, 6, hy, hx]` from `compute_gates` with 7-param `local_gate`.
     Fixes `v34_locgate`'s `-1.049` `class_confuse` dip by adding a *soft confusion* training regime
     (`is_glob=0, loc_t=0.85`), separating mild confusion (keep!) from hard local patch / VRU
     overwrites (`loc_t=0.0`, suppress!) and global failure (`is_glob=1, g_scene=0`).
  2. Complexity-Gated High-Res VRU Detail Pathway (`v5_3reg_hi`):
     Analytical complexity field from existing lifted moments (zero extra backbone!):
       - `kappa_geo`: semantic-free `z_std` + multi-layer spread (exact `diff == 0.0` at `g=0`)
       - `kappa_sem`: semantic peak-vs-mean excess on elevated layers `k=1..3` (spikes on ped/moto/cone)
     Gates a tiny depthwise-separable `3x3 + 1x1` high-res refinement block on `s0` fused into `u1`.
  3. Complexity-Adaptive Sparse Continuous-Z Taylor Decoding (`v5_jca`):
     At inference, evaluates `k_proj + k_mlp + matmul(m_basis_lin)` ONLY on active/complex pillars
     `(w_pil > 0.01) | (kappa_geo > 0.05)` while skipping empty air (exact parity `< 1e-5`).
     Benchmarked on 22k, realistic 35%-active 40k, and worst-case 100%-dense 40k `200x200x16`.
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


v34 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v34_local.py'))))
v33 = v34.v33
v32 = v34.v32
v4 = v34.v4
_polar_cached = v34._polar_cached
_zn_batched = v34._zn_batched
_make_phi_k = v34._make_phi_k
_balanced_bce = v34._balanced_bce
_build_pools = v34._build_pools
_sample_batch = v34._sample_batch
_nparams = v34._nparams
_adamw_step_fast = v34._adamw_step_fast
_paired_ci = v34._paired_ci
_STRUCT_GROUPS = v34._STRUCT_GROUPS
build_dataset_v22 = v34.build_dataset_v22
build_local_degraded = v34.build_local_degraded
BEV2DBaseline = v34.BEV2DBaseline
PriorOccV4Net = v34.PriorOccV4Net
PriorOccUniNetV2 = v34.PriorOccUniNetV2
DualBN2dFast = v34.DualBN2dFast
DualBNBlockFast = v34.DualBNBlockFast
probe = v34.probe
s = v34.s
TRAIN, TEST = v34.TRAIN, v34.TEST
NY, NX, NZ = v34.NY, v34.NX, v34.NZ
Z0, Z1 = v34.Z0, v34.Z1


def _corrupt_3regime_train(sem_m, y_v, sl_v, yp_v, xp_v, aug_rng):
    """3-regime supervision for unified global + local belief revision:
      - Global failure (`is_glob=1, loc_t=0.0`): class roll or drop/uniform
      - Hard local failure (`is_glob=0, loc_t=0.0` locally): patch roll or VRU overwrite
      - Soft class confusion / small shift (`is_glob=0, loc_t=0.85`): preserve trust!
    """
    b, k, c, ny, nx = sem_m.shape
    sem_corr = sem_m.clone()
    is_glob = torch.zeros((b, 1), dtype=torch.float32, device=sem_m.device)
    loc_t = torch.full((b, 1, ny, nx), 0.95, dtype=torch.float32, device=sem_m.device)

    for bi in range(b):
        r = float(torch.rand((), generator=aug_rng).item())
        if r < 0.25:
            # Global wrong semantics
            shift = int(torch.randint(1, c, (), generator=aug_rng).item())
            sem_corr[bi] = 0.25 * sem_corr[bi] + 0.75 * torch.roll(sem_corr[bi], shift, dims=1)
            is_glob[bi] = 1.0
            loc_t[bi].zero_()
        elif r < 0.42:
            # Global drop / uniform
            if float(torch.rand((), generator=aug_rng).item()) < 0.5:
                sem_corr[bi].zero_()
            else:
                sem_corr[bi] = sem_corr[bi].sum(dim=1, keepdim=True) / float(c)
            is_glob[bi] = 1.0
            loc_t[bi].zero_()
        elif r < 0.62:
            # SOFT class confusion regime -> KEEP TRUST (fixes v34_locgate class_confuse dip!)
            if float(torch.rand((), generator=aug_rng).item()) < 0.6:
                shift = int(torch.randint(1, c, (), generator=aug_rng).item())
                sem_corr[bi] = 0.55 * sem_corr[bi] + 0.45 * torch.roll(sem_corr[bi], shift, dims=1)
            else:
                mc = sem_corr[bi].sum(dim=1, keepdim=True)
                sr = (sem_corr[bi] + 1e-6).pow(0.45)
                sem_corr[bi] = sr / sr.sum(dim=1, keepdim=True).clamp_min(1e-6) * mc
            loc_t[bi].fill_(0.85)
        elif r < 0.74:
            # Small spatial shift (jitter) -> keep trust
            dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            sem_corr[bi] = torch.roll(sem_corr[bi], shifts=(dy, dx), dims=(-2, -1))
            loc_t[bi].fill_(0.85)
        elif r < 0.88:
            # Hard local patch class confusion -> local gate off ONLY inside patch
            ph = max(2, ny // 3)
            pw = max(2, nx // 3)
            y0 = int(torch.randint(0, max(1, ny - ph + 1), (), generator=aug_rng).item())
            x0 = int(torch.randint(0, max(1, nx - pw + 1), (), generator=aug_rng).item())
            shift = int(torch.randint(1, c, (), generator=aug_rng).item())
            sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
            loc_t[bi, 0, y0:y0 + ph, x0:x0 + pw] = 0.0
        else:
            # Hard local VRU overwrite -> local gate off ONLY at overwritten VRU pillars
            bm = (sl_v == bi) & ((y_v == 7) | (y_v == 6) | (y_v == 2) | (y_v == 8) | (y_v == 1))
            if bool(bm.any().item()):
                ys = yp_v[bm]
                xs = xp_v[bm]
                mass_p = sem_corr[bi, :, :, ys, xs].sum(dim=1)
                sem_corr[bi, :, :, ys, xs] = 0.0
                sem_corr[bi, :, 11, ys, xs] = mass_p
                loc_t[bi, 0, ys, xs] = 0.0
    return sem_corr, is_glob, loc_t


class PriorOccUniNetJCA(nn.Module):
    """PriorOcc-v5: 3-regime unified belief revision + complexity-gated VRU detail + sparse Taylor."""

    def __init__(self, k_layers=4, c_gp=12, c=32, out_c=64, nz=NZ, num_classes=18,
                 use_local_gate=True, use_diag_stem=True, use_hi_detail=True,
                 use_sparse_taylor=True, active_thresh=0.01):
        super().__init__()
        self.k_layers = k_layers
        self.c_gp = c_gp
        self.c = c
        self.out_c = out_c
        self.nz = nz
        self.num_classes = num_classes
        self.use_local_gate = use_local_gate
        self.use_diag_stem = use_diag_stem
        self.use_hi_detail = use_hi_detail
        self.use_sparse_taylor = use_sparse_taylor
        self.active_thresh = float(active_thresh)
        self.log17 = math.log(17.0)

        p_grp = torch.zeros((17, 4), dtype=torch.float32)
        cls_to_grp = torch.full((num_classes,), 4, dtype=torch.long)
        for gi, cids in enumerate(_STRUCT_GROUPS):
            for cid in cids:
                p_grp[cid, gi] = 1.0
                cls_to_grp[cid] = gi
        self.register_buffer('p_grp', p_grp, persistent=False)
        self.register_buffer('cls_to_grp', cls_to_grp, persistent=False)

        phi = _make_phi_k(k_layers, nz=nz)
        dz = (Z1 - Z0) / nz
        z_hat = torch.tensor(
            [((Z0 + (i + 0.5) * dz) - Z0) / (Z1 - Z0) for i in range(nz)],
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)
        self.register_buffer('m_basis_lin', torch.cat((phi, z_hat[:, None] * phi), dim=1), persistent=False)

        # 1. Fast 1/2x Semantic-Free GeoProbe (exact diff == 0.0)
        geo_in = k_layers * 5 + 2 + 3  # 25
        self.gp_stem = nn.Sequential(
            nn.Conv2d(geo_in, c_gp, 1, bias=False), nn.BatchNorm2d(c_gp, momentum=0.05), nn.SiLU(),
        )
        self.gp_b1 = nn.Sequential(
            nn.Conv2d(c_gp, c_gp, 3, padding=1, groups=c_gp, bias=False), nn.BatchNorm2d(c_gp, momentum=0.05), nn.SiLU(),
            nn.Conv2d(c_gp, c_gp, 1, bias=False), nn.BatchNorm2d(c_gp, momentum=0.05),
        )
        self.gp_b2 = nn.Sequential(
            nn.Conv2d(c_gp, c_gp, 3, padding=1, bias=False), nn.BatchNorm2d(c_gp, momentum=0.05), nn.SiLU(),
        )
        self.gp_head = nn.Conv2d(c_gp, k_layers * 5, 1)

        # 2. Unified Global + Local Belief Revision Gates (7 extra params for local_gate)
        self.scene_gate = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.scene_gate[-1].weight)
        nn.init.constant_(self.scene_gate[-1].bias, 2.5)
        if use_local_gate:
            self.local_gate = nn.Conv2d(6, 1, 1)
            nn.init.zeros_(self.local_gate.weight)
            nn.init.constant_(self.local_gate.bias, 2.5)

        # 3. Single Unified DualBN2d Spatial FPN
        self.stem_geo_c = nn.Conv2d(geo_in, c, 1, bias=False)
        self.stem_geo_n = DualBN2dFast(c)
        sem_in = 34 + 34 + 17 + 17 + (6 if use_diag_stem else 0)
        self.stem_sem_c = nn.Conv2d(sem_in, c, 1, bias=False)
        self.stem_sem_n = nn.BatchNorm2d(c, momentum=0.05)

        self.b1 = DualBNBlockFast(c)
        self.b2 = DualBNBlockFast(c)
        self.b3 = DualBNBlockFast(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)

        # 4. Complexity-Gated High-Res VRU Detail Pathway (only ~1,500 params)
        if use_hi_detail:
            self.hi_gate = nn.Conv2d(2, 1, 1)
            nn.init.zeros_(self.hi_gate.weight)
            nn.init.constant_(self.hi_gate.bias, -1.0)  # gentle start; learns to open on complex VRU pillars
            self.hi_dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
            self.hi_pw = nn.Conv2d(c, c, 1, bias=False)
            self.hi_n = DualBN2dFast(c)

        self.fuse_c = nn.Conv2d(c, out_c, 3, padding=1, bias=False)
        self.fuse_n = DualBN2dFast(out_c)

        # 5. Single Primary 3D Occ Decoder (Full-Rank Per-Z + Adaptive Sparse O(K) Taylor Residual)
        self.head = nn.Linear(out_c, nz * num_classes)
        self.k_proj = nn.Linear(out_c, k_layers * 8)
        self.k_mlp = nn.Sequential(nn.Linear(8 + 5, 16), nn.SiLU(), nn.Linear(16, 2 * num_classes))
        nn.init.zeros_(self.k_mlp[-1].weight)
        nn.init.zeros_(self.k_mlp[-1].bias)

    def forward_geo_probe(self, f_grid, l_grid):
        b, k, _, ny, nx = l_grid.shape
        phys_h = F.avg_pool2d(l_grid[:, :, :5].reshape(b, k * 5, ny, nx), 2, ceil_mode=True)
        v_h = F.avg_pool2d(f_grid[:, :2], 2, ceil_mode=True)
        hy, hx = phys_h.shape[-2:]
        polar_h = _polar_cached(hy, hx, f_grid.device, f_grid.dtype).expand(b, -1, -1, -1)
        gs = self.gp_stem(torch.cat((phys_h, v_h, polar_h), dim=1))
        g1 = F.silu(gs + self.gp_b1(gs))
        g2 = self.gp_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        h_geo = g1 + F.interpolate(g2, size=(hy, hx), mode='bilinear', align_corners=False)
        grp = self.gp_head(h_geo).view(b, k, 5, hy, hx)
        return grp, phys_h.view(b, k, 5, hy, hx)

    def compute_gates(self, phys_g, grp_g, sem_m_full):
        b, k, _, hy, hx = phys_g.shape
        sem_m = F.avg_pool2d(
            sem_m_full.reshape(b * k, 17, sem_m_full.shape[-2], sem_m_full.shape[-1]),
            2, ceil_mode=True,
        ).view(b, k, 17, hy, hx)
        q_geo_occ = F.softmax(grp_g.detach(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)

        w_k = phys_g[:, :, 0:1].clamp_min(0.0)
        sem_m_c = sem_m.clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)
        sem_mass_ratio = (sem_mass / (w_k + 0.05)).clamp(0.0, 2.0)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
        p2 = sem_prob.square()
        sem_sharp = p2 / p2.sum(dim=2, keepdim=True).clamp_min(1e-8)
        sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_sharp, self.p_grp)
        sem_ent = -(sem_prob * sem_prob.clamp_min(1e-6).log()).sum(dim=2, keepdim=True) / self.log17

        diag_k = torch.cat((
            sem_mass_ratio, sem_ent,
            (q_geo_grp * sem_grp).sum(dim=2, keepdim=True),
            (q_geo_grp - sem_grp).abs().sum(dim=2, keepdim=True),
            sem_grp.gather(2, q_geo_grp.argmax(dim=2, keepdim=True)),
            q_geo_grp.gather(2, sem_grp.argmax(dim=2, keepdim=True)),
        ), dim=2)

        w_pil = w_k.sum(dim=1)
        diag_pil = (diag_k * w_k).sum(dim=1) / w_pil.clamp_min(1e-4)
        sem_pil = sem_mass.sum(dim=1)
        w_sc = w_pil.sum(dim=(2, 3))
        diag_scene = (diag_pil * w_pil).sum(dim=(2, 3)) / w_sc.clamp_min(1e-4)
        sem_sc_r = (sem_pil.sum(dim=(2, 3)) / (w_sc + 1e-3)).clamp(0.0, 2.0)
        sem_cov = ((sem_pil > 0.02) & (w_pil > 0.05)).float().sum(dim=(2, 3)) / (w_pil > 0.05).float().sum(dim=(2, 3)).clamp_min(1.0)
        gs_logit = self.scene_gate(torch.cat((diag_scene, sem_sc_r, sem_cov), dim=1))
        g_loc_logit = self.local_gate(diag_pil) if self.use_local_gate else None
        return gs_logit, torch.sigmoid(3.0 * gs_logit).view(b, 1, 1, 1), g_loc_logit, diag_pil, w_pil

    def encode_fpn(self, f_grid, l_grid, g_use, fb=None, g_loc_full=None, diag_full=None):
        b, k, _, ny, nx = l_grid.shape
        phys_k = l_grid[:, :, :5]
        phys = phys_k.reshape(b, k * 5, ny, nx)
        polar = _polar_cached(ny, nx, f_grid.device, f_grid.dtype).expand(b, -1, -1, -1)
        g_term = self.stem_geo_n(self.stem_geo_c(torch.cat((phys, f_grid[:, :2], polar), dim=1)), g_use, fb)
        is_geo = (fb == 'geo') or (isinstance(g_use, float) and g_use == 0.0)
        if is_geo:
            s0 = F.silu(g_term)
        else:
            s_2d = f_grid[:, 2:]
            w_pil = phys_k[:, :, 0].sum(dim=1, keepdim=True)
            w_sc = 0.25 + 0.75 * (w_pil / (w_pil + 0.08))
            gnd_raw = l_grid[:, 0, 5:22].clamp_min(0.0)
            t_stack = torch.cat((s_2d[:, :17], s_2d[:, 17:34], gnd_raw), dim=0)
            w_stack = torch.cat((w_sc, w_sc, torch.ones_like(w_sc)), dim=0)
            e_stack = torch.cat((
                w_sc.new_full((b, 1, 1, 1), 0.12),
                w_sc.new_full((b, 1, 1, 1), 0.12),
                w_sc.new_full((b, 1, 1, 1), 0.05),
            ), dim=0)
            cn1, cn2, gnd = _zn_batched(t_stack, w_stack, e_stack).chunk(3, dim=0)
            epk = l_grid[:, 1:, 22:39].clamp_min(0.0).amax(dim=1)
            pieces = [s_2d, cn1, cn2, gnd, epk]
            if self.use_diag_stem and diag_full is not None:
                pieces.append(diag_full)
            s_cat = torch.cat(pieces, dim=1)
            g_spatial = g_use if (g_loc_full is None) else (g_use * g_loc_full)
            s0 = F.silu(g_term + g_spatial * self.stem_sem_n(self.stem_sem_c(s_cat)))
        p1 = self.b1(s0, g_use, fb)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True), g_use, fb)
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True), g_use, fb)
        vg2 = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1 = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2 * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1 * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        if self.use_hi_detail:
            # Semantic-free geometric complexity (z_std + multi-layer mass spread)
            m_k = phys_k[:, :, 0].clamp(0.0, 1.0)
            k_geo = (phys_k[:, :, 2].sum(dim=1, keepdim=True) * 2.5
                     + (m_k * (1.0 - m_k)).sum(dim=1, keepdim=True) * 2.0).clamp(0.0, 1.0)
            if is_geo:
                k_sem = torch.zeros_like(k_geo)
            else:
                k_ex = (l_grid[:, 1:, 22:39].clamp_min(0.0) - l_grid[:, 1:, 5:22].clamp_min(0.0)).clamp_min(0.0)
                k_sem_raw = k_ex.amax(dim=(1, 2), keepdim=False).unsqueeze(1).clamp(0.0, 1.0)
                k_sem = (g_use if g_loc_full is None else g_use * g_loc_full) * k_sem_raw
            a_hi = torch.sigmoid(self.hi_gate(torch.cat((k_geo, k_sem), dim=1)))
            hi_feat = F.silu(self.hi_n(self.hi_pw(self.hi_dw(s0)), g_use, fb))
            u1 = u1 + a_hi * hi_feat
        return F.silu(self.fuse_n(self.fuse_c(u1), g_use, fb))

    def encode(self, f_grid, l_grid, mode='moe'):
        grp_g, phys_g = self.forward_geo_probe(f_grid, l_grid)
        gs_logit, g_trust, g_loc_logit, diag_pil, _ = self.compute_gates(phys_g, grp_g, l_grid[:, :, 5:22])
        ny, nx = l_grid.shape[-2:]
        g_loc_full = None
        diag_full = None
        if mode == 'g1':
            g_use, fb = 1.0, 'full'
            if self.use_diag_stem:
                diag_full = F.interpolate(diag_pil, size=(ny, nx), mode='bilinear', align_corners=False)
        elif mode == 'g0':
            g_use, fb = 0.0, 'geo'
        else:
            g_use, fb = g_trust, None
            if self.use_local_gate:
                g_loc_full = F.interpolate(torch.sigmoid(2.0 * g_loc_logit), size=(ny, nx), mode='bilinear', align_corners=False)
            if self.use_diag_stem:
                diag_full = F.interpolate(diag_pil, size=(ny, nx), mode='bilinear', align_corners=False)
            if (not self.training) and g_trust.shape[0] == 1:
                gv = float(g_trust[0, 0, 0, 0].item())
                if gv >= 0.99:
                    fb = 'full'
                elif gv <= 0.01:
                    fb = 'geo'
        h_bev = self.encode_fpn(f_grid, l_grid, g_use, fb, g_loc_full=g_loc_full, diag_full=diag_full)
        return (h_bev, g_trust, gs_logit, grp_g, g_loc_full)

    def decode(self, enc, l_grid, si, yp, xp, z_flip=False, return_aux=False):
        hb = enc[0][si, :, yp, xp]
        pp = l_grid[si, :, :5, yp, xp]
        out = self.head(hb).view(-1, self.nz, self.num_classes)
        if z_flip:
            out = out.flip(dims=(1,))
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
        if self.use_sparse_taylor:
            w_pil = pp[:, :, 0].sum(dim=1)
            k_geo = pp[:, :, 2].sum(dim=1)
            act = ((w_pil > self.active_thresh) | (k_geo > 0.05)).nonzero(as_tuple=False).squeeze(-1)
            if act.numel() > 0:
                hb_a = hb.index_select(0, act)
                pp_a = pp.index_select(0, act)
                kf = self.k_proj(hb_a).view(-1, self.k_layers, 8)
                k0, k1 = self.k_mlp(torch.cat((kf, pp_a), dim=-1)).chunk(2, dim=-1)
                zm = pp_a[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
                z_res = torch.matmul(basis, torch.cat((k0 - zm * k1, k1), dim=1))
                out = out.index_add(0, act, z_res)
        else:
            kf = self.k_proj(hb).view(-1, self.k_layers, 8)
            k0, k1 = self.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
            zm = pp[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
            out = out + torch.matmul(basis, torch.cat((k0 - zm * k1, k1), dim=1))
        if return_aux:
            gt_u = enc[1][si, 0, 0, 0]
            return out, gt_u
        return out


@torch.no_grad()
def verify_v5_invariances_and_sparse_parity():
    torch.manual_seed(55)
    net = PriorOccUniNetJCA(use_sparse_taylor=True, active_thresh=0.01).eval()
    nn.init.normal_(net.k_mlp[-1].weight, std=0.05)
    nn.init.normal_(net.k_mlp[-1].bias, std=0.05)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    # Zero out half of the pillars to verify exact sparse skipping
    l_g[:, :, :5, :6, :] = 0.0
    f_bad = f.clone(); f_bad[:, 2:] = torch.randn_like(f_bad[:, 2:]) * 10.0
    l_bad = l_g.clone(); l_bad[:, :, 5:] = torch.rand_like(l_bad[:, :, 5:]) * 5.0
    si = torch.tensor([0, 0, 0, 1, 1])
    yp = torch.tensor([1, 7, 9, 2, 8])  # 1, 2 empty; 7, 8, 9 active
    xp = torch.tensor([3, 4, 5, 6, 7])
    o1 = net.decode(net.encode(f, l_g, mode='g0'), l_g, si, yp, xp)
    o2 = net.decode(net.encode(f_bad, l_bad, mode='g0'), l_bad, si, yp, xp)
    d_g0 = (o1 - o2).abs().max().item()
    assert d_g0 == 0.0, f'v5 g=0 leaked semantics: {d_g0}'

    # Sparse vs dense Taylor parity on active pillars
    net.use_sparse_taylor = False
    o_dense = net.decode(net.encode(f, l_g, mode='g0'), l_g, si, yp, xp)
    net.use_sparse_taylor = True
    act_mask = torch.tensor([False, True, True, False, True])
    d_par = (o1[act_mask] - o_dense[act_mask]).abs().max().item()
    assert d_par < 1e-5, f'Sparse vs dense Taylor mismatch on active pillars: {d_par}'
    print(f'[verify-v5] full_g0={d_g0:.1f}  sparse_active_diff={d_par:.2e}  params={_nparams(net):,} (OK)', flush=True)


def fit_net_v5(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
               batch_sc=4, n_vox=2048, p_drop=0.0, w_geo=0.45, w_kl=0.15, w_loc=0.25, device='cpu'):
    if not isinstance(net, PriorOccUniNetJCA):
        return v33.fit_net_v33(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw,
                               seed, steps, batch_sc=batch_sc, n_vox=n_vox, p_drop=p_drop,
                               w_geo=w_geo, w_kl=w_kl, device=device)

    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    net = net.to(device)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    k_of_z = net.phi.argmax(dim=-1)

    net.train()
    for step in range(1, steps + 1):
        lr = 3e-4 + 0.5 * (3e-3 - 3e-4) * (1.0 + math.cos(math.pi * (step - 1) / max(steps, 1)))
        sc_ids = torch.randperm(n_sc, generator=sample_rng)[:min(batch_sc, n_sc)].tolist()
        lmap = {sc: li for li, sc in enumerate(sc_ids)}
        v_idx = _sample_batch(pools, sc_ids, n_vox, cw, sample_rng)
        s_loc_cpu = torch.tensor([lmap[int(x)] for x in si.index_select(0, v_idx).tolist()], dtype=torch.long)
        y_b_cpu = y_cls.index_select(0, v_idx)
        z_b_cpu = z_idx.index_select(0, v_idx)
        yp_b_cpu = yp.index_select(0, v_idx)
        xp_b_cpu = xp.index_select(0, v_idx)
        pkey = (s_loc_cpu * NY + yp_b_cpu) * NX + xp_b_cpu
        ukey, inv_cpu = pkey.unique(return_inverse=True)
        u_sl_cpu = torch.div(ukey, NY * NX, rounding_mode='floor')
        u_rem = ukey - u_sl_cpu * (NY * NX)
        u_yp_cpu = torch.div(u_rem, NX, rounding_mode='floor')
        u_xp_cpu = u_rem - u_yp_cpu * NX

        fb = f_grid[sc_ids].to(device)
        lb = l_grid[sc_ids].to(device)
        u_sl, u_yp, u_xp = u_sl_cpu.to(device), u_yp_cpu.to(device), u_xp_cpu.to(device)
        inv, z_b, y_b = inv_cpu.to(device), z_b_cpu.to(device), y_b_cpu.to(device)
        s_loc_d, yp_b_d, xp_b_d = s_loc_cpu.to(device), yp_b_cpu.to(device), xp_b_cpu.to(device)

        grp_g, phys_g = net.forward_geo_probe(fb, lb)
        grp_full = F.interpolate(
            grp_g.reshape(len(sc_ids), net.k_layers * 5, grp_g.shape[-2], grp_g.shape[-1]),
            size=(NY, NX), mode='nearest',
        ).view(len(sc_ids), net.k_layers, 5, NY, NX)

        sem_m_c = lb[:, :, 5:22].clamp_min(0.0)
        gs_c, _, gloc_c, diag_c, w_pil_h = net.compute_gates(phys_g, grp_g, sem_m_c)
        diag_full_c = F.interpolate(diag_c.detach(), size=(NY, NX), mode='bilinear', align_corners=False) if net.use_diag_stem else None

        v1 = net.decode((net.encode_fpn(fb, lb, 1.0, 'full', diag_full=diag_full_c),), lb, u_sl, u_yp, u_xp)[inv, z_b]
        v0 = net.decode((net.encode_fpn(fb, lb, 0.0, 'geo'),), lb, u_sl, u_yp, u_xp)[inv, z_b]
        k_star = k_of_z.index_select(0, z_b)
        y_grp = net.cls_to_grp.index_select(0, y_b)
        loss = (
            F.cross_entropy(v1, y_b)
            + w_geo * F.cross_entropy(v0, y_b)
            + 0.25 * F.cross_entropy(grp_full[u_sl, :, :, u_yp, u_xp][inv, k_star], y_grp)
        )
        if w_kl > 0.0:
            loss = loss + w_kl * 4.0 * F.kl_div(
                F.log_softmax(v0 * 0.5, dim=-1),
                F.softmax(v1.detach() * 0.5, dim=-1),
                reduction='batchmean',
            )

        if float(torch.rand((), generator=aug_rng).item()) < 0.35:
            mc = sem_m_c.sum(dim=2, keepdim=True)
            sr = (sem_m_c + 1e-6).pow(0.45)
            gs_p, _, gloc_p, _, _ = net.compute_gates(phys_g, grp_g, sr / sr.sum(dim=2, keepdim=True).clamp_min(1e-6) * mc)
            bce_c = F.binary_cross_entropy_with_logits(gs_p, torch.full_like(gs_p, 0.95))
            gl_clean = gloc_p
        else:
            bce_c = F.binary_cross_entropy_with_logits(gs_c, torch.ones_like(gs_c))
            gl_clean = gloc_c

        sem_corr, is_glob, loc_t_full = _corrupt_3regime_train(sem_m_c, y_b, s_loc_d, yp_b_d, xp_b_d, aug_rng)
        gs_x, _, gloc_x, _, _ = net.compute_gates(phys_g, grp_g, sem_corr)
        t_x = torch.where(is_glob > 0.5, torch.zeros_like(gs_x), torch.full_like(gs_x, 0.95))
        bce_x = _balanced_bce(gs_x, t_x, torch.ones_like(gs_x, dtype=torch.bool))
        ramp = min(1.0, step / max(1.0, 0.20 * steps))
        loss = loss + ramp * 0.40 * (bce_c + bce_x)

        if net.use_local_gate:
            act_m = w_pil_h > 0.05
            loc_t_h = F.avg_pool2d(loc_t_full, 2, ceil_mode=True)
            bce_lc = _balanced_bce(gl_clean, torch.full_like(gl_clean, 0.95), act_m)
            # Continuous soft target preserves trust under soft confusion while suppressing hard local failure
            bce_lx = _balanced_bce(gloc_x, loc_t_h, act_m)
            loss = loss + ramp * w_loc * (bce_lc + bce_lx)

        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v5(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cpu', mode='moe'):
    if not isinstance(net, PriorOccUniNetJCA):
        return v33.predict_v33(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=chunk_sc, device=device, mode=mode)
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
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

        fb = f_grid[st:en].to(device)
        lb = l_grid[st:en].to(device)
        enc = net.encode(fb, lb, mode=mode)
        raw_u, gt_u = net.decode(enc, lb, u_sl.to(device), u_yp.to(device), u_xp.to(device), return_aux=True)
        g_sum += float(gt_u.mean().item()) * int(gt_u.numel())
        g_cnt += int(gt_u.numel())
        preds.index_copy_(0, idx, raw_u[inv.to(device), zl.to(device)].argmax(dim=-1).cpu())
    return preds, (g_sum / g_cnt if g_cnt > 0 else float('nan'))


@torch.no_grad()
def bench_200_realistic(specs, active_frac=0.35, device='cpu', tag='40k-sp35'):
    f_cpu = torch.randn(1, 36, 200, 200)
    l_cpu = torch.zeros(1, 4, 39, 200, 200)
    if active_frac >= 0.999:
        l_cpu = torch.randn(1, 4, 39, 200, 200).abs()
    else:
        mask = torch.rand(1, 1, 200, 200) < active_frac
        l_cpu = torch.randn(1, 4, 39, 200, 200).abs() * mask.unsqueeze(1).float()
    yy, xx = torch.meshgrid(torch.arange(200), torch.arange(200), indexing='ij')
    si_cpu = torch.zeros(40000, dtype=torch.long)
    yp_cpu, xp_cpu = yy.reshape(-1), xx.reshape(-1)
    has_cuda = (device == 'cuda') and torch.cuda.is_available()
    if has_cuda:
        f_g, l_g = f_cpu.cuda(), l_cpu.cuda()
        si_g, yp_g, xp_g = si_cpu.cuda(), yp_cpu.cuda(), xp_cpu.cuda()
    print(f'\n--- 200x200x16 Benchmark ({tag}, active_frac={active_frac:.0%}) ---', flush=True)
    for label, net, mode_arg in specs:
        net = net.cpu().eval()
        def _run_c():
            enc = net.encode(f_cpu, l_cpu, mode=mode_arg) if mode_arg else net.encode(f_cpu, l_cpu)
            return net.decode(enc, l_cpu, si_cpu, yp_cpu, xp_cpu)
        for _ in range(2):
            _run_c()
        ts_c = []
        for _ in range(5):
            t0 = time.perf_counter_ns()
            _run_c()
            ts_c.append((time.perf_counter_ns() - t0) * 1e-6)
        cpu_ms = float(np.median(ts_c))
        gpu_ms, vram_mib = float('nan'), float('nan')
        if has_cuda:
            net_g = net.cuda().eval()
            def _run_g():
                enc = net_g.encode(f_g, l_g, mode=mode_arg) if mode_arg else net_g.encode(f_g, l_g)
                return net_g.decode(enc, l_g, si_g, yp_g, xp_g)
            for _ in range(5):
                _run_g()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts_g = []
            for _ in range(20):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _run_g()
                torch.cuda.synchronize()
                ts_g.append((time.perf_counter_ns() - t0) * 1e-6)
            gpu_ms = float(np.median(ts_g))
            vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            net.cpu()
            torch.cuda.empty_cache()
        print(f'[{tag}] {label:18s} params={_nparams(net):7,}  cpu1t={cpu_ms:6.2f} ms  cuda={gpu_ms:5.2f} ms  vram={vram_mib:5.1f} MiB', flush=True)


def _eval_row(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, case, qm, label, nets, device, mode='moe', tag='v5'):
    out_pairs = [
        predict_v5(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0], device=device, mode=mode)
        for net in nets
    ]
    preds = [p[0] for p in out_pairs]
    g_vals = [p[1] for p in out_pairs if not math.isnan(p[1])]
    g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
    h = np.stack([probe.g.histograms(te_d, y, len(TEST)) for y in preds])
    sc = s.metrics(h.sum(1))
    g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
    print(
        f'[{tag}] {case:10s} {qm:16s} {label:16s} miou={sc["miou"].mean():.3f} '
        f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
        f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
        f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
        f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f} g={g_str}',
        flush=True,
    )
    rows.append([
        case, qm, label,
        f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
        f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
        f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
        f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
        f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
        '' if math.isnan(g_mean) else f'{g_mean:.4f}',
    ])
    return h


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device if (args.device != 'cuda' or torch.cuda.is_available()) else 'cpu'
    print(f'[v5-jca] mode={args.mode} device={device} (tf32=False)', flush=True)
    verify_v5_invariances_and_sparse_parity()

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(TRAIN, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(TRAIN))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    if args.mode == 'ablate':
        configs = [
            ('v33_orig',    0.0, lambda: PriorOccUniNetV2()),
            ('v5_hi_sp',    0.0, lambda: PriorOccUniNetJCA(use_local_gate=False, use_diag_stem=False, use_hi_detail=True,  use_sparse_taylor=True)),
            ('v5_jca',      0.0, lambda: PriorOccUniNetJCA(use_local_gate=True,  use_diag_stem=True,  use_hi_detail=True,  use_sparse_taylor=True)),
        ]
        seeds = (0,)
    else:
        configs = [
            ('bev2d_fpn',   0.0, lambda: BEV2DBaseline(c=36, out_c=72)),
            ('v4_moe',      0.0, lambda: PriorOccV4Net()),
            ('v33_orig',    0.0, lambda: PriorOccUniNetV2()),
            (args.cand,     0.0, lambda: PriorOccUniNetJCA(
                use_local_gate=(args.cand != 'v5_hi_sp'),
                use_diag_stem=(args.cand != 'v5_hi_sp'),
                use_hi_detail=(args.cand != 'v5_3reg'),
                use_sparse_taylor=True,
            )),
        ]
        seeds = (0, 1, 2)

    trained = {}
    for name, pd, fn in configs:
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            trained[name].append(
                fit_net_v5(fn(), f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw,
                           sd, args.steps, p_drop=pd, device=device)
            )
        print(f'[v5-jca] Fitted {name:14s} ({len(seeds)}s) params={_nparams(trained[name][0]):,}', flush=True)

    bench_specs = [
        (name, trained[name][0], ('moe' if name.startswith(('v33', 'v5')) else None))
        for name, _, _ in configs
    ]
    bench_200_realistic(bench_specs, active_frac=0.35, device=device, tag='40k-sp35')
    bench_200_realistic(bench_specs, active_frac=1.00, device=device, tag='40k-dense')
    if device == 'cuda':
        for name, _, _ in configs:
            trained[name][0].to(device)

    rows, ci_rows = [], []
    clean_cases = ('bend',) if args.mode == 'ablate' else ('bend', 'junction', 'yaw', 'transverse', 'reverse')
    local_modes = ('local_ped_miss', 'local_moto_misid', 'local_walk_bleed')
    global_modes = ('pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')
    cand_name = args.cand if args.mode == 'confirm' else None
    refs = ('bev2d_fpn', 'v4_moe', 'v33_orig')

    def _ci(h_map, case, qm):
        if cand_name is None:
            return
        ha = h_map[cand_name]
        for ref in refs:
            dm, mlo, mhi, dg, glo, ghi, cp, cn = _paired_ci(ha, h_map[ref], n_boot=args.n_boot, seed=0)
            print(f'[v5-CI] {case:10s} {qm:16s} {cand_name} vs {ref:10s} dmIoU={dm:+.3f} [{mlo:+.3f},{mhi:+.3f}] CI+={cp}/9 CI-={cn}/9', flush=True)
            ci_rows.append([case, qm, ref, f'{dm:+.3f}', f'{mlo:+.3f}', f'{mhi:+.3f}',
                            f'{dg:+.2f}', f'{glo:+.2f}', f'{ghi:+.2f}', f'{cp}/9', f'{cn}/9'])

    for case in clean_cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(TEST, case, k_layers=4, q_mode='clean')
        h_map = {n: _eval_row(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, case, 'clean', n, trained[n], device)
                 for n, _, _ in configs}
        _ci(h_map, case, 'clean')

    print('\n=== Local Semantic Error Stress Test ===', flush=True)
    for qm in local_modes:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_local_degraded('bend', qm)
        h_map = {n: _eval_row(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, 'bend', qm, n, trained[n], device, tag='v5-loc')
                 for n, _, _ in configs}
        _ci(h_map, 'bend', qm)

    print('\n=== Global Semantic Error Robustness ===', flush=True)
    for qm in global_modes:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(TEST, 'bend', k_layers=4, q_mode=qm)
        h_map = {n: _eval_row(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, 'bend', qm, n, trained[n], device, tag='v5-glb')
                 for n, _, _ in configs}
        _ci(h_map, 'bend', qm)

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_trust'])
            w.writerows(rows)
    if args.ci_csv and ci_rows:
        args.ci_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.ci_csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'ref', 'd_miou', 'miou_lo', 'miou_hi',
                        'd_geo', 'geo_lo', 'geo_hi', 'ci_pos', 'ci_neg'])
            w.writerows(ci_rows)
    print(f'[v5-jca] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', choices=('ablate', 'confirm'), default='ablate')
    ap.add_argument('--cand', type=str, default='v5_jca', choices=('v5_3reg', 'v5_hi_sp', 'v5_jca'))
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    ap.add_argument('--csv', type=Path, default=None)
    ap.add_argument('--ci-csv', type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
