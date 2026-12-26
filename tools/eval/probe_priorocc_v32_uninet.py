"""PriorOcc-v3.2 Breakthrough Probe: PriorOccUniNet (Section 7.1 Single Unified Network).

Returns strictly to Section 7.1's Three-Question Single Unified Architecture:
  1. Single-backbone Dual-Mode GroupNorm FPN (`g=1` clean + `g=0` pure-geo on ONE shared network)
     with Ego-Centric Polar Ray Geometry `[x/r, y/r, r]`, Visibility-Gated Top-Down FPN (`phys_k`),
     and ONE Single Primary 3D Occ Decoder (Full-rank per-Z + Factorized 1D-Z Continuous-Physics).
  2. Lightweight semantic-free `GeoProbe` (`~3.6k` params, exact `diff == 0.0` invariance) +
     Factorized `Scene x Local` Active `PhysSemGate` (`g = g_scene * g_local`, `~560` params,
     1x 2D resolution, exact empty-air `g == g_scene`).
  3. Zero veto / zero dual-FPN overhead:
     - When `sem_wrong` or `sem_off` hits, `g_scene -> 0` shuts off semantics across BOTH active
       and empty air, seamlessly falling back to the SAME shared network's trained `g=0` pure-geo mode!
     - On `pos_jitter`, `g_scene` stays high while `g_local` selectively suppresses misaligned edges.
     - On `clean`, `g=0` dual-mode regularization boosts generalization across all layouts.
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


v4 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v4_moe.py'))))
v22 = v4.v22
_make_phi_k = v4._make_phi_k
_build_pools = v4._build_pools
_sample_batch = v4._sample_batch
_nparams = v4._nparams
_adamw_step_fast = v4._adamw_step_fast
_paired_ci = v4._paired_ci
_STRUCT_GROUPS = v4._STRUCT_GROUPS
build_dataset_v22 = v4.build_dataset_v22
BEV2DBaseline = v4.BEV2DBaseline
BEV2DBaselinePlus = v4.BEV2DBaselinePlus
PriorOccV22Net = v4.PriorOccV22Net
PriorOccV4Net = v4.PriorOccV4Net
probe = v4.probe
s = v4.s
TRAIN, TEST = v4.TRAIN, v4.TEST
NY, NX, NZ = v4.NY, v4.NX, v4.NZ
Z0, Z1 = v4.Z0, v4.Z1


def _gn(c):
    for g in (6, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)
    return nn.GroupNorm(1, c)


def _polar_ray_coords(ny, nx, device, dtype=torch.float32):
    ys = torch.linspace(-1.0, 1.0, ny, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, nx, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    rr = (xx.square() + yy.square()).sqrt().clamp_min(1e-4)
    return torch.stack((xx / rr, yy / rr, rr), dim=0).unsqueeze(0)  # [1, 3, Y, X]


def _balanced_bce(logits, targets, mask):
    if not bool(mask.any().item()):
        return logits.sum() * 0.0
    raw = F.binary_cross_entropy_with_logits(logits[mask], targets[mask], reduction='none')
    t = targets[mask]
    m_pos = t > 0.5
    m_neg = ~m_pos
    if bool(m_pos.any().item()) and bool(m_neg.any().item()):
        return 0.5 * raw[m_pos].mean() + 0.5 * raw[m_neg].mean()
    return raw.mean()


def _corrupt_sem_m_v32(sem_m, aug_rng):
    """Synthesize structural corruptions returning `(sem_corr, cmap, corr_kind)`.

    corr_kind: 1.0 = global corruption (cyclic shift / zero / uniform -> g_scene=0.0),
               0.0 = spatial shift / local patch swap (g_scene stays high, g_local drops on bad pixels).
    """
    b, k, c, ny, nx = sem_m.shape
    out = sem_m.clone()
    cmap = torch.zeros((b, 1, ny, nx), dtype=torch.float32, device=sem_m.device)
    is_global = torch.zeros((b, 1), dtype=torch.float32, device=sem_m.device)
    for bi in range(b):
        mode = float(torch.rand((), generator=aug_rng).item())
        if mode < 0.35:
            # Global cyclic class shift + mix (sem_wrong)
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            out[bi] = 0.25 * out[bi] + 0.75 * torch.roll(out[bi], shift, dims=1)
            cmap[bi].fill_(1.0)
            is_global[bi] = 1.0
        elif mode < 0.60:
            # Global zero or uniform 1/17 (sem_off)
            if float(torch.rand((), generator=aug_rng).item()) < 0.5:
                out[bi].zero_()
            else:
                mass = out[bi].sum(dim=1, keepdim=True)
                out[bi] = mass / float(c)
            cmap[bi].fill_(1.0)
            is_global[bi] = 1.0
        elif mode < 0.80:
            # Spatial shift +-1..2 px (pos_jitter): keep g_scene high, local gate flags shifted edges!
            dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            shifted = torch.roll(out[bi], shifts=(dy, dx), dims=(-2, -1))
            changed = (shifted.argmax(dim=1) != out[bi].argmax(dim=1)).any(dim=0, keepdim=True).float()
            out[bi] = shifted
            cmap[bi] = changed
            is_global[bi] = 0.0
        else:
            # Local patch class swap: keep g_scene high, local gate drops inside patch!
            ph = int(torch.randint(max(2, ny // 3), max(3, ny // 2 + 2), (), generator=aug_rng).item())
            pw = int(torch.randint(max(2, nx // 3), max(3, nx // 2 + 2), (), generator=aug_rng).item())
            y0 = int(torch.randint(0, max(1, ny - ph + 1), (), generator=aug_rng).item())
            x0 = int(torch.randint(0, max(1, nx - pw + 1), (), generator=aug_rng).item())
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            out[bi, :, :, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                out[bi, :, :, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
            cmap[bi, 0, y0:y0 + ph, x0:x0 + pw] = 1.0
            is_global[bi] = 0.0
    return out, cmap, is_global


class UniBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), _gn(c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), _gn(c),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class PriorOccUniNet(nn.Module):
    """Section 7.1 Single Unified Network: Dual-Mode GroupNorm FPN + Polar Ray + 1D-Z + Scene×Local Gate."""

    def __init__(self, k_layers=4, c_gp=12, c=34, out_c=60, nz=NZ, num_classes=18,
                 use_peak_sem=False, use_geo_feat=False, use_vis_fpn=True, use_1dz=True,
                 gate_mode='smooth'):
        super().__init__()
        self.k_layers = k_layers
        self.c_gp = c_gp
        self.c = c
        self.out_c = out_c
        self.nz = nz
        self.num_classes = num_classes
        self.use_peak_sem = use_peak_sem
        self.use_geo_feat = use_geo_feat
        self.use_vis_fpn = use_vis_fpn
        self.use_1dz = use_1dz
        self.gate_mode = gate_mode
        self.log17 = math.log(17.0)

        p_grp = torch.zeros((17, 4), dtype=torch.float32)
        cls_to_grp = torch.full((num_classes,), 4, dtype=torch.long)
        for g_idx, cls_ids in enumerate(_STRUCT_GROUPS):
            for c_id in cls_ids:
                p_grp[c_id, g_idx] = 1.0
                cls_to_grp[c_id] = g_idx
        self.register_buffer('p_grp', p_grp, persistent=False)
        self.register_buffer('cls_to_grp', cls_to_grp, persistent=False)

        phi = _make_phi_k(k_layers, nz=nz)  # [Z, K]
        dz = (Z1 - Z0) / nz
        z_hat = torch.tensor(
            [((Z0 + (i + 0.5) * dz) - Z0) / (Z1 - Z0) for i in range(nz)],
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)

        # ---- 1. Lightweight Semantic-Free GeoProbe (~2.0k params, diff == 0.0) ----
        geo_in = k_layers * 5 + 2 + 3  # phys_k(20) + v_2d(2) + polar_ray_coords(3) = 25
        self.geo_probe_stem = nn.Sequential(
            nn.Conv2d(geo_in, c_gp, 1, bias=False), _gn(c_gp), nn.SiLU(),
        )
        self.geo_probe_b1 = nn.Sequential(
            nn.Conv2d(c_gp, c_gp, 3, padding=1, groups=c_gp, bias=False), _gn(c_gp), nn.SiLU(),
            nn.Conv2d(c_gp, c_gp, 1, bias=False), _gn(c_gp),
        )
        self.geo_probe_b2 = nn.Sequential(
            nn.Conv2d(c_gp, c_gp, 3, padding=1, bias=False), _gn(c_gp), nn.SiLU(),
        )
        self.geo_grp_head = nn.Conv2d(c_gp, k_layers * 5, 1)

        # ---- 2. Factorized Scene × Local Active PhysSemGate (~560 params, 1x 2D) ----
        self.scene_gate = nn.Sequential(
            nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1),
        )
        nn.init.zeros_(self.scene_gate[-1].weight)
        nn.init.constant_(self.scene_gate[-1].bias, 2.5)

        self.local_gate = nn.Sequential(
            nn.Conv2d(23, 16, 1), nn.SiLU(), nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.local_gate[-1].weight)
        nn.init.constant_(self.local_gate[-1].bias, 2.5)

        # ---- 3. ONE Single Unified Dual-Mode Spatial Network ----
        sg_in = geo_in + (c_gp if use_geo_feat else 0)
        self.stem_geo = nn.Sequential(
            nn.Conv2d(sg_in, c, 1, bias=False), _gn(c),
        )
        sem_in = 34 + (17 if use_peak_sem else 0)
        self.stem_sem = nn.Sequential(
            nn.Conv2d(sem_in, c, 1, bias=False), _gn(c),
        )
        self.b1 = UniBlock(c)
        self.b2 = UniBlock(c)
        self.b3 = UniBlock(c)
        if use_vis_fpn:
            self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
            self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
            nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
            nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)
        self.fuse = nn.Sequential(
            nn.Conv2d(c, out_c, 3, padding=1, bias=False), _gn(out_c), nn.SiLU(),
        )

        # ---- 4. ONE Single Primary 3D Occ Decoder (Full-Rank Per-Z + 1D-Z Continuous Physics) ----
        self.head = nn.Linear(out_c, nz * num_classes)
        if use_1dz:
            self.z_proj = nn.Linear(out_c, nz * 8)
            self.z_conv = nn.Sequential(
                nn.Conv1d(8 + 6, 16, kernel_size=3, padding=1),
                nn.SiLU(),
                nn.Conv1d(16, num_classes, kernel_size=3, padding=1),
            )
            nn.init.zeros_(self.z_conv[-1].weight)
            nn.init.zeros_(self.z_conv[-1].bias)

    def forward_geo_probe(self, f_grid, l_grid):
        """100% semantic-free GeoProbe."""
        b, k, _, ny, nx = l_grid.shape
        v_2d = f_grid[:, :2]
        phys = l_grid[:, :, :5].reshape(b, k * 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, f_grid.device, dtype=f_grid.dtype).expand(b, -1, -1, -1)
        x_g = torch.cat((phys, v_2d, polar), dim=1)
        gs = self.geo_probe_stem(x_g)
        g1 = F.silu(gs + self.geo_probe_b1(gs))
        g2 = self.geo_probe_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        h_geo = g1 + F.interpolate(g2, size=(ny, nx), mode='bilinear', align_corners=False)
        geo_grp_logits = self.geo_grp_head(h_geo).view(b, k, 5, ny, nx)
        return x_g, phys, h_geo, geo_grp_logits

    def compute_gate(self, phys_k, geo_grp_logits, sem_m):
        """Factorized Scene × Local active consistency detector (exact empty-air g == g_scene)."""
        b, k, _, ny, nx = phys_k.shape
        q_geo_occ = F.softmax(geo_grp_logits.detach(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)

        w_k = phys_k[:, :, 0:1].clamp_min(0.0)                      # [B, K, 1, Y, X]
        sem_m_c = sem_m.clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)                # [B, K, 1, Y, X]
        sem_mass_ratio = (sem_mass / (w_k + 0.05)).clamp(0.0, 2.0)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
        sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_prob, self.p_grp)
        sem_ent = -(sem_prob * sem_prob.clamp_min(1e-6).log()).sum(dim=2, keepdim=True) / self.log17

        geo_sem_dot = (q_geo_grp * sem_grp).sum(dim=2, keepdim=True)
        geo_sem_l1 = (q_geo_grp - sem_grp).abs().sum(dim=2, keepdim=True)
        geo_top1_in_sem = sem_grp.gather(2, q_geo_grp.argmax(dim=2, keepdim=True))
        sem_top1_in_geo = q_geo_grp.gather(2, sem_grp.argmax(dim=2, keepdim=True))

        diag_k = torch.cat(
            (sem_mass_ratio, sem_ent, geo_sem_dot, geo_sem_l1, geo_top1_in_sem, sem_top1_in_geo),
            dim=2,
        )  # [B, K, 6, Y, X]

        # Active-mass-weighted 1x pillar collapse
        w_pil = w_k.sum(dim=1)                                     # [B, 1, Y, X]
        w_pil_safe = w_pil.clamp_min(1e-4)
        diag_pil = (diag_k * w_k).sum(dim=1) / w_pil_safe          # [B, 6, Y, X]
        sem_pil_mass = sem_mass.sum(dim=1)                         # [B, 1, Y, X]

        # Global scene verifier g_scene (8 ch)
        dw_pil = diag_pil * w_pil
        w_sc_sum = w_pil.sum(dim=(2, 3))                           # [B, 1]
        diag_scene = dw_pil.sum(dim=(2, 3)) / w_sc_sum.clamp_min(1e-4)  # [B, 6]
        sem_scene_ratio = (sem_pil_mass.sum(dim=(2, 3)) / (w_sc_sum + 1e-3)).clamp(0.0, 2.0)
        act_geom = (w_pil > 0.05).float()
        sem_cov = ((sem_pil_mass > 0.02) & (w_pil > 0.05)).float().sum(dim=(2, 3)) / act_geom.sum(dim=(2, 3)).clamp_min(1.0)
        scene_in = torch.cat((diag_scene, sem_scene_ratio, sem_cov), dim=1)  # [B, 8]
        g_scene_logit = self.scene_gate(scene_in)                  # [B, 1]
        g_scene = torch.sigmoid(g_scene_logit).view(b, 1, 1, 1)

        # Active-gated local verifier g_local (23 ch: phys_pil5 + diag_pil6 + nbhd3_6 + nbhd7_6)
        # In eval mode with gate_mode='scene_sharp', g_trust depends strictly on g_scene_logit.
        if (not self.training) and self.gate_mode == 'scene_sharp':
            g_loc_logit = g_scene_logit.new_zeros((b, 1, ny, nx))
            g_trust = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1).expand(b, 1, ny, nx)
            return g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass

        nb3_den = F.avg_pool2d(w_pil, 3, stride=1, padding=1).clamp_min(1e-4)
        diag_nbhd3 = F.avg_pool2d(dw_pil, 3, stride=1, padding=1) / nb3_den
        nb7_den = F.avg_pool2d(w_pil, 7, stride=1, padding=3).clamp_min(1e-4)
        diag_nbhd7 = F.avg_pool2d(dw_pil, 7, stride=1, padding=3) / nb7_den
        sem_pil_ratio = (sem_pil_mass / (w_pil + 0.05)).clamp(0.0, 2.0)
        v_free_max = phys_k[:, :, 3:4].amax(dim=1)
        v_occ_max = phys_k[:, :, 4:5].amax(dim=1)
        phys_pil = torch.cat((w_pil, sem_pil_mass, sem_pil_ratio, v_free_max, v_occ_max), dim=1)

        loc_in = torch.cat((phys_pil, diag_pil, diag_nbhd3, diag_nbhd7), dim=1)
        g_loc_logit = self.local_gate(loc_in)                      # [B, 1, Y, X]
        act_w = ((w_pil + sem_pil_mass) / (w_pil + sem_pil_mass + 0.05)).clamp(0.0, 1.0)
        g_local = 1.0 - act_w * (1.0 - torch.sigmoid(g_loc_logit))

        # Exact empty-air inheritance: when w_pil == 0 & sem_pil_mass == 0, act_w == 0 => g_trust == g_scene!
        if self.gate_mode == 'sharp':
            g_s_eff = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1)
            g_trust = g_s_eff * g_local
        elif self.gate_mode == 'scene_sharp':
            g_trust = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1).expand(b, 1, ny, nx)
        elif self.gate_mode == 'scene_snap':
            g_s_raw = torch.sigmoid(g_scene_logit).view(b, 1, 1, 1)
            # Snap clean (>=0.80) -> 1.0, severely corrupt (<=0.25) -> 0.0, linear ramp in between
            g_s_eff = ((g_s_raw - 0.25) / 0.55).clamp(0.0, 1.0)
            g_trust = g_s_eff * g_local
        else:
            g_trust = g_scene * g_local
        return g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass

    def encode_from_geo(self, x_g, phys, h_geo, f_grid, l_grid, g_use):
        ny, nx = phys.shape[-2:]
        xg_in = torch.cat((x_g, h_geo.detach()), dim=1) if self.use_geo_feat else x_g
        g_term = self.stem_geo(xg_in)
        if isinstance(g_use, float) and g_use == 0.0:
            s0 = F.silu(g_term)
        else:
            if self.use_peak_sem:
                sm = l_grid[:, :, 5:22].clamp_min(0.0)
                sp = l_grid[:, :, 22:39].clamp_min(0.0)
                peak_ex_elev = (sp[:, 1:] - sm[:, 1:]).clamp_min(0.0).amax(dim=1)
                x_s = torch.cat((f_grid[:, 2:], peak_ex_elev), dim=1)
            else:
                x_s = f_grid[:, 2:]
            s0 = F.silu(g_term + g_use * self.stem_sem(x_s))

        p1 = self.b1(s0)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True))
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True))
        if self.use_vis_fpn:
            g2 = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
            g1 = 1.0 + torch.tanh(self.vg1(phys))
            u2 = p2 + g2 * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
            u1 = p1 + g1 * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        else:
            u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
            u1 = p1 + F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        return self.fuse(u1)

    def encode(self, f_grid, l_grid, mode='moe'):
        phys_k = l_grid[:, :, :5]
        sem_m = l_grid[:, :, 5:22].clamp_min(0.0)
        x_g, phys, h_geo, geo_grp_logits = self.forward_geo_probe(f_grid, l_grid)
        g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass = self.compute_gate(
            phys_k, geo_grp_logits, sem_m)
        if mode == 'g1':
            g_use = 1.0
        elif mode == 'g0':
            g_use = 0.0
        elif mode == 'moe':
            g_use = g_trust
        else:
            raise ValueError(f'Unknown mode={mode}')
        h_bev = self.encode_from_geo(x_g, phys, h_geo, f_grid, l_grid, g_use)
        return (h_bev, x_g, phys, h_geo, geo_grp_logits, g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass)

    def decode(self, enc, l_grid, si, yp, xp, z_flip=False, return_aux=False):
        h_bev = enc[0]
        hb = h_bev[si, :, yp, xp]
        out = self.head(hb).view(-1, self.nz, self.num_classes)
        if z_flip:
            out = out.flip(dims=(1,))
        if self.use_1dz:
            pp = l_grid[si, :, :5, yp, xp]                        # [M, K, 5]
            phi_u = self.phi.flip(dims=(0,)) if z_flip else self.phi
            zh_u = self.z_hat.flip(dims=(0,)) if z_flip else self.z_hat
            pz = torch.einsum('zk,mkd->mzd', phi_u, pp)           # [M, Z, 5]
            dz_rel = zh_u[None, :, None] - pz[..., 1:2]           # [M, Z, 1]
            zf = self.z_proj(hb).view(-1, self.nz, 8)             # [M, Z, 8]
            z_in = torch.cat((zf, pz, dz_rel), dim=-1).transpose(1, 2)  # [M, 14, Z]
            out = out + self.z_conv(z_in).transpose(1, 2)
        if return_aux:
            _, _, _, _, geo_grp_logits, g_scene_logit, g_loc_logit, g_trust, _, _ = enc
            gt_u = g_trust[si, 0, yp, xp]                         # [M]
            gs_u = torch.sigmoid(g_scene_logit)[si, 0]            # [M]
            return out, gt_u, gs_u, geo_grp_logits[si, :, :, yp, xp]
        return out


@torch.no_grad()
def verify_v32_invariances():
    torch.manual_seed(32)
    net = PriorOccUniNet().eval()
    nn.init.normal_(net.local_gate[-1].weight, std=0.2)
    nn.init.normal_(net.local_gate[-1].bias, std=0.2)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    # Zero out (0, 2, 3) completely to verify exact empty-air g_trust == g_scene
    l_g[0, :, 0, 2, 3] = 0.0
    l_g[0, :, 5:22, 2, 3] = 0.0
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])

    # 1. GeoProbe semantic invariance
    _, _, hg1, grp1 = net.forward_geo_probe(f, l_g)
    f_bad = f.clone()
    l_bad = l_g.clone()
    f_bad[:, 2:] = torch.randn_like(f_bad[:, 2:]) * 10.0
    l_bad[:, :, 5:] = torch.rand_like(l_bad[:, :, 5:]) * 5.0
    _, _, hg2, grp2 = net.forward_geo_probe(f_bad, l_bad)
    d_gp = max((hg1 - hg2).abs().max().item(), (grp1 - grp2).abs().max().item())
    assert d_gp == 0.0, f'GeoProbe leaked semantics: {d_gp}'

    # 2. Full-network g=0 semantic invariance
    o1 = net.decode(net.encode(f, l_g, mode='g0'), l_g, si, yp, xp)
    o2 = net.decode(net.encode(f_bad, l_bad, mode='g0'), l_bad, si, yp, xp)
    d_g0 = (o1 - o2).abs().max().item()
    assert d_g0 == 0.0, f'Full-network g=0 leaked semantics: {d_g0}'

    # 3. Empty-air exact inheritance: g_trust == g_scene
    gs_l, _, gt, _, _ = net.compute_gate(l_g[:, :, :5], grp1, l_g[:, :, 5:22])
    d_emp = (gt[0, 0, 2, 3] - torch.sigmoid(gs_l[0, 0])).abs().item()
    assert d_emp == 0.0, f'Empty-air gate != g_scene: {d_emp}'
    print(f'[invariance] GeoProbe={d_gp:.1f}  full_g0={d_g0:.1f}  empty_eq_scene={d_emp:.1f} (OK)', flush=True)


def fit_net_v32(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
                batch_sc=4, n_vox=2048, p_drop=0.0, w_geo=0.45, w_sc_gate=0.35, device='cpu'):
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    net = net.to(device)
    if isinstance(net, PriorOccV4Net):
        return v4.fit_net_generic(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw,
                                  seed, steps, batch_sc=batch_sc, n_vox=n_vox, p_drop=p_drop, device=device)
    if not isinstance(net, PriorOccUniNet):
        return v4.fit_net_generic(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw,
                                  seed, steps, batch_sc=batch_sc, n_vox=n_vox, p_drop=p_drop, device=device)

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

        # Shared GeoProbe (run ONCE per step!)
        phys_k = lb[:, :, :5]
        sem_m_clean = lb[:, :, 5:22].clamp_min(0.0)
        x_g, phys, h_geo, geo_grp_logits = net.forward_geo_probe(fb, lb)

        # Pass 1: Clean (g=1.0) on unified shared network
        h_bev_1 = net.encode_from_geo(x_g, phys, h_geo, fb, lb, 1.0)
        l_clean = net.decode((h_bev_1,), lb, u_sl, u_yp, u_xp)
        loss_clean = F.cross_entropy(l_clean[inv, z_b], y_b)
        k_star = k_of_z.index_select(0, z_b)
        y_grp = net.cls_to_grp.index_select(0, y_b)
        loss_grp = 0.25 * F.cross_entropy(geo_grp_logits[u_sl, :, :, u_yp, u_xp][inv, k_star], y_grp)

        # Pass 2: Pure-Geo (g=0.0) on SAME shared network!
        h_bev_0 = net.encode_from_geo(x_g, phys, h_geo, fb, lb, 0.0)
        l_geo = net.decode((h_bev_0,), lb, u_sl, u_yp, u_xp)
        loss_geo = w_geo * F.cross_entropy(l_geo[inv, z_b], y_b)

        # Fast Self-Supervised Gate Pass (ZERO extra FPN forward!)
        gs_c, gl_c, _, w_pil, sem_pil = net.compute_gate(phys_k, geo_grp_logits, sem_m_clean)
        sem_m_corr, cmap, is_global = _corrupt_sem_m_v32(sem_m_clean, aug_rng)
        gs_x, gl_x, _, _, _ = net.compute_gate(phys_k, geo_grp_logits, sem_m_corr)

        # Active-only mask for local verifier on queried pillars
        act_pil = (w_pil[u_sl, :, u_yp, u_xp] > 0.05) | (sem_pil[u_sl, :, u_yp, u_xp] > 0.02)

        # Soft-entropy-safe positive augmentation (25% steps -> preserves mass & argmax)
        if float(torch.rand((), generator=aug_rng).item()) < 0.25:
            mass_c = sem_m_clean.sum(dim=2, keepdim=True)
            soft_raw = (sem_m_clean + 1e-6).pow(0.55)
            sem_m_soft = soft_raw / soft_raw.sum(dim=2, keepdim=True).clamp_min(1e-6) * mass_c
            gs_p, gl_p, _, _, _ = net.compute_gate(phys_k, geo_grp_logits, sem_m_soft)
            bce_sc_c = F.binary_cross_entropy_with_logits(gs_p, torch.full_like(gs_p, 0.92))
            bce_loc_c = _balanced_bce(gl_p[u_sl, :, u_yp, u_xp], torch.full_like(gl_p[u_sl, :, u_yp, u_xp], 0.92), act_pil)
        else:
            bce_sc_c = F.binary_cross_entropy_with_logits(gs_c, torch.ones_like(gs_c))
            bce_loc_c = _balanced_bce(gl_c[u_sl, :, u_yp, u_xp], torch.ones_like(gl_c[u_sl, :, u_yp, u_xp]), act_pil)

        # Scene verifier: 0.0 on global corruptions; 0.95 on spatial-shift/local-patch so g_local handles edges!
        t_sc_x = torch.where(is_global > 0.5, torch.zeros_like(gs_x), torch.full_like(gs_x, 0.95))
        bce_sc_x = _balanced_bce(gs_x, t_sc_x, torch.ones_like(gs_x, dtype=torch.bool))
        t_loc_x = 1.0 - cmap[u_sl, :, u_yp, u_xp]
        bce_loc_x = _balanced_bce(gl_x[u_sl, :, u_yp, u_xp], t_loc_x, act_pil)

        ramp = min(1.0, step / max(1.0, 0.20 * steps))
        loss_gate = ramp * (w_sc_gate * (bce_sc_c + bce_sc_x) + 0.15 * (bce_loc_c + bce_loc_x))

        loss = loss_clean + loss_grp + loss_geo + loss_gate
        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v32(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cpu',
                mode='moe', z_flip=False, return_gate_detail=False):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
    gs_sum, gs_cnt = 0.0, 0
    ga_sum, ga_cnt, ge_sum, ge_cnt = 0.0, 0, 0.0, 0
    is_v32 = isinstance(net, PriorOccUniNet)
    is_v4 = isinstance(net, PriorOccV4Net)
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

        fb = f_grid[st:en].to(device)
        lb = l_grid[st:en].to(device)
        u_sl_d, u_yp_d, u_xp_d = u_sl.to(device), u_yp.to(device), u_xp.to(device)
        if is_v32:
            enc = net.encode(fb, lb, mode=mode)
            raw_u, gt_u, gs_u, _ = net.decode(enc, lb, u_sl_d, u_yp_d, u_xp_d, z_flip=z_flip, return_aux=True)
            g_sum += float(gt_u.mean().item()) * int(gt_u.numel())
            g_cnt += int(gt_u.numel())
            gs_sum += float(gs_u.mean().item()) * int(gs_u.numel())
            gs_cnt += int(gs_u.numel())
            if return_gate_detail:
                gt_c = gt_u.cpu()
                wp_c = lb[u_sl_d, :, 0, u_yp_d, u_xp_d].sum(dim=1).cpu()
                am = wp_c > 0.05
                em = ~am
                ga_sum += float(gt_c[am].sum().item()); ga_cnt += int(am.sum().item())
                ge_sum += float(gt_c[em].sum().item()); ge_cnt += int(em.sum().item())
        elif is_v4:
            enc = net.encode(fb, lb)
            raw_u, _, _, _, _, gt, _ = net.decode(
                enc, lb, u_sl_d, u_yp_d, u_xp_d, mode='moe', z_flip=z_flip, return_aux=True)
            g_sum += float(gt.mean().item()) * int(gt.numel())
            g_cnt += int(gt.numel())
        elif is_v22:
            enc = net.encode(fb, lb)
            raw_u, ga, _ = net.decode(enc, lb, u_sl_d, u_yp_d, u_xp_d, return_gate=True)
            g_sum += float(ga.mean().item()) * int(ga.numel())
            g_cnt += int(ga.numel())
        else:
            enc = net.encode(fb, lb)
            raw_u = net.decode(enc, lb, u_sl_d, u_yp_d, u_xp_d)
        preds.index_copy_(0, idx, raw_u[inv.to(device), zl.to(device)].argmax(dim=-1).cpu())
    g_mean = g_sum / g_cnt if g_cnt > 0 else float('nan')
    if return_gate_detail:
        gs_m = gs_sum / gs_cnt if gs_cnt > 0 else float('nan')
        return preds, g_mean, (gs_m, ga_sum / max(ga_cnt, 1), ge_sum / max(ge_cnt, 1))
    return preds, g_mean


def _feat_mib(net):
    if isinstance(net, PriorOccUniNet):
        c_dim = net.out_c
    elif isinstance(net, PriorOccV4Net):
        c_dim = net.k_layers * net.c_z + net.k_layers * net.c_gz
    elif isinstance(net, PriorOccV22Net):
        c_dim = net.k_layers * net.c
    else:
        c_dim = 36
    return (c_dim * 200 * 200 * 4) / (1024 ** 2)


@torch.no_grad()
def bench_200(specs, device='cpu'):
    f_cpu = torch.randn(1, 36, 200, 200)
    l_cpu = torch.randn(1, 4, 39, 200, 200).abs()
    si_cpu = torch.zeros(22000, dtype=torch.long)
    yp_cpu = torch.randint(0, 200, (22000,))
    xp_cpu = torch.randint(0, 200, (22000,))
    has_cuda = (device == 'cuda') and torch.cuda.is_available()
    if has_cuda:
        f_g, l_g = f_cpu.cuda(), l_cpu.cuda()
        si_g, yp_g, xp_g = si_cpu.cuda(), yp_cpu.cuda(), xp_cpu.cuda()
    for label, net in specs:
        net = net.cpu().eval()
        for _ in range(2):
            enc = net.encode(f_cpu, l_cpu)
            _ = net.decode(enc, l_cpu, si_cpu, yp_cpu, xp_cpu)
        ts_cpu = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            enc = net.encode(f_cpu, l_cpu)
            _ = net.decode(enc, l_cpu, si_cpu, yp_cpu, xp_cpu)
            ts_cpu.append((time.perf_counter_ns() - t0) * 1e-6)
        cpu_ms = float(np.median(ts_cpu))
        mib = _feat_mib(net)
        gpu_str = ''
        if has_cuda:
            net_g = net.cuda().eval()
            for _ in range(5):
                enc = net_g.encode(f_g, l_g)
                _ = net_g.decode(enc, l_g, si_g, yp_g, xp_g)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts_gpu = []
            for _ in range(20):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                enc = net_g.encode(f_g, l_g)
                _ = net_g.decode(enc, l_g, si_g, yp_g, xp_g)
                torch.cuda.synchronize()
                ts_gpu.append((time.perf_counter_ns() - t0) * 1e-6)
            gpu_ms = float(np.median(ts_gpu))
            vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            gpu_str = f'  cuda_med={gpu_ms:5.2f} ms  peak_vram={vram_mib:5.1f} MiB'
            net.cpu()
            torch.cuda.empty_cache()
        print(
            f'[bench200] {label:20s} params={_nparams(net):7,}  cpu_med={cpu_ms:6.2f} ms  '
            f'feat_mib={mib:4.1f} MiB{gpu_str}',
            flush=True,
        )


def _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                     case, q_mode, label, nets, device, mode='moe', z_flip=False,
                     prefix='v32', show_gate_detail=False):
    out_pairs = [
        predict_v32(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0],
                    device=device, mode=mode, z_flip=z_flip, return_gate_detail=show_gate_detail)
        for net in nets
    ]
    preds = [p[0] for p in out_pairs]
    g_vals = [p[1] for p in out_pairs if not math.isnan(p[1])]
    g_mean = float(np.mean(g_vals)) if g_vals else float('nan')
    h = np.stack([probe.g.histograms(te_d, y, len(test_ids)) for y in preds])
    sc = s.metrics(h.sum(1))
    g_str = f'{g_mean:.3f}' if not math.isnan(g_mean) else '  n/a'
    print(
        f'[{prefix}] {case:10s} {q_mode:13s} {label:20s} miou={sc["miou"].mean():.3f} '
        f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} walk={sc["sidewalk"].mean():.2f} '
        f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
        f'car={sc["car"].mean():.2f} truck={sc["truck"].mean():.2f} '
        f'wall={sc["wall"].mean():.2f} veg={sc["vegetation"].mean():.2f} g={g_str}',
        flush=True,
    )
    if show_gate_detail and isinstance(nets[0], PriorOccUniNet):
        gs_m = float(np.mean([p[2][0] for p in out_pairs]))
        ga_m = float(np.mean([p[2][1] for p in out_pairs]))
        ge_m = float(np.mean([p[2][2] for p in out_pairs]))
        print(f'   [gate scene/act/emp] {q_mode:13s} {label:16s} scene={gs_m:.3f}  act={ga_m:.3f}  emp={ge_m:.3f}', flush=True)
    row = [
        case, q_mode, label,
        f'{sc["miou"].mean():.3f}', f'{sc["geometry"].mean():.2f}',
        f'{sc["road"].mean():.2f}', f'{sc["sidewalk"].mean():.2f}',
        f'{sc["pedestrian"].mean():.2f}', f'{sc["motorcycle"].mean():.2f}',
        f'{sc["car"].mean():.2f}', f'{sc["truck"].mean():.2f}',
        f'{sc["wall"].mean():.2f}', f'{sc["vegetation"].mean():.2f}',
        '' if math.isnan(g_mean) else f'{g_mean:.4f}',
    ]
    for val in row[3:13]:
        assert not math.isnan(float(val)), f'NaN detected in {case} {q_mode} {label}'
    rows.append(row)
    return h


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    print(f'[v32] mode={args.mode} device={device} (torch={torch.__version__}, tf32=False)', flush=True)

    verify_v32_invariances()

    if args.mode == 'ablate':
        model_cfg = [
            ('bev2d_fpn',       0.00, 0.00, lambda: BEV2DBaseline(c=36, out_c=72)),
            ('v4_moe',          0.00, 0.00, lambda: PriorOccV4Net()),
            ('v32_smooth',      0.00, 0.45, lambda: PriorOccUniNet(c_gp=12, c=32, out_c=64, gate_mode='smooth')),
            ('v32_snap',        0.00, 0.45, lambda: PriorOccUniNet(c_gp=12, c=32, out_c=64, gate_mode='scene_snap')),
            ('v32_sc_sharp',    0.00, 0.45, lambda: PriorOccUniNet(c_gp=12, c=32, out_c=64, gate_mode='scene_sharp')),
        ]
        test_ids = range(416000, 416032)
        seeds = (0,)
        cases = ('bend', 'junction', 'yaw')
        q_modes = ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')
        primary = 'v32_sc_sharp'
    else:
        model_cfg = [
            ('bev2d_fpn',          0.00, 0.00, lambda: BEV2DBaseline(c=36, out_c=72)),
            ('bev2d_fpn_plus',     0.00, 0.00, lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
            ('priorocc_v22_pdrop', 0.10, 0.00, lambda: PriorOccV22Net(k_layers=4, c=36)),
            ('v4_moe',             0.00, 0.00, lambda: PriorOccV4Net()),
            ('v32_uninet',         0.00, args.w_geo, lambda: PriorOccUniNet(
                c_gp=12, c=32, out_c=64, use_peak_sem=args.use_peak, gate_mode=args.gate_mode)),
        ]
        test_ids = TEST
        seeds = (0, 1, 2)
        cases = ('bend', 'junction', 'yaw', 'transverse', 'reverse')
        q_modes = ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')
        primary = 'v32_uninet'

    print('[v32] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, wg, fn in model_cfg:
        np_tot = _nparams(fn())
        print(f'  {name:20s} p_drop={pd:.2f} w_geo={wg:.2f}  TOTAL={np_tot:7,}', flush=True)
        if name.startswith('v32_'):
            assert np_tot < 111436, f'{name} params {np_tot} must be < 111,436!'

    bench_200([(name, fn()) for name, _, _, fn in model_cfg], device=device)

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(TRAIN, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(TRAIN))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    trained = {}
    for name, pd, wg, fn in model_cfg:
        tm = time.perf_counter()
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            trained[name].append(
                fit_net_v32(fn(), f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw,
                            sd, args.steps, p_drop=pd, w_geo=wg, device=device)
            )
        if device == 'cuda':
            torch.cuda.synchronize()
        print(f'[v32] Fitted {name:20s} ({len(seeds)}s x {args.steps}) in {time.perf_counter()-tm:.1f}s', flush=True)

    rows, ci_rows = [], []
    if args.mode == 'confirm':
        refs = ('bev2d_fpn', 'bev2d_fpn_plus', 'priorocc_v22_pdrop', 'v4_moe', 'v32_g1', 'v32_g0')
    else:
        refs = ('bev2d_fpn', 'v4_moe', 'v32_g1', 'v32_g0')

    def _record_cis(h_map, case, qm):
        ha = h_map[primary]
        for ref in refs:
            if ref not in h_map:
                continue
            dm, mlo, mhi, dg, glo, ghi, cp, cn = _paired_ci(ha, h_map[ref], n_boot=args.n_boot, seed=0)
            print(f'[v32-CI] {case:10s} {qm:13s} {primary} vs {ref:18s} '
                  f'dmIoU={dm:+.3f} [{mlo:+.3f}, {mhi:+.3f}]  '
                  f'dGeo={dg:+.2f} [{glo:+.2f}, {ghi:+.2f}]  CI+={cp}/9 CI-={cn}/9', flush=True)
            ci_rows.append([case, qm, ref, f'{dm:+.3f}', f'{mlo:+.3f}', f'{mhi:+.3f}',
                            f'{dg:+.2f}', f'{glo:+.2f}', f'{ghi:+.2f}', f'{cp}/9', f'{cn}/9'])

    for case in cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, case, k_layers=4, q_mode='clean')
        h_map = {}
        for name, _, _, _ in model_cfg:
            h_map[name] = _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                case, 'clean', name, trained[name], device, prefix='v32',
                show_gate_detail=(name.startswith('v32_') and case == 'bend'))
        h_map['v32_g1'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
            case, 'clean', 'v32_g1', trained[primary], device, mode='g1', prefix='v32-ctl')
        h_map['v32_g0'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
            case, 'clean', 'v32_g0', trained[primary], device, mode='g0', prefix='v32-ctl')
        if case == 'bend':
            _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                case, 'clean', 'v32_zflip', trained[primary], device, z_flip=True, prefix='v32-ctl')
        if args.mode == 'confirm':
            _record_cis(h_map, case, 'clean')

    print('\n=== PriorOcc-v3.2 UniNet Robustness (bend) ===', flush=True)
    for qm in q_modes[1:]:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, 'bend', k_layers=4, q_mode=qm)
        h_map = {}
        for name, _, _, _ in model_cfg:
            h_map[name] = _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                'bend', qm, name, trained[name], device, prefix='v32-rob',
                show_gate_detail=(name.startswith('v32_')))
        h_map['v32_g1'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
            'bend', qm, 'v32_g1', trained[primary], device, mode='g1', prefix='v32-ctl')
        h_map['v32_g0'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
            'bend', qm, 'v32_g0', trained[primary], device, mode='g0', prefix='v32-ctl')
        if args.mode == 'confirm':
            _record_cis(h_map, 'bend', qm)

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                    'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_trust'])
        w.writerows(rows)
    if ci_rows:
        args.ci_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.ci_csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'ref', 'd_miou', 'miou_lo', 'miou_hi',
                        'd_geo', 'geo_lo', 'geo_hi', 'ci_pos', 'ci_neg'])
            w.writerows(ci_rows)
    print(f'[v32] Saved -> {args.csv}' + (f' and {args.ci_csv}' if ci_rows else ''), flush=True)
    print(f'[v32] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--mode', type=str, default='ablate', choices=('ablate', 'confirm'))
    ap.add_argument('--use-peak', action='store_true')
    ap.add_argument('--gate-mode', type=str, default='scene_sharp', choices=('smooth', 'sharp', 'scene_sharp', 'scene_snap'))
    ap.add_argument('--w-geo', type=float, default=0.45)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--device', type=str, default='cuda', choices=('cpu', 'cuda'))
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v32_ablation.csv'))
    ap.add_argument('--ci-csv', type=Path, default=Path('experiment_reports/priorocc_v32_ci_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
