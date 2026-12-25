"""PriorOcc-v3.1 Breakthrough Probe: GeoSem-Coupled Stratified Hermite-Slab Network.

Core architectural innovations (strictly < 111,436 params, smaller than both 2D baselines):
  1. `GeoStream` (100% semantic-free stratified geometry encoder):
     Processes ONLY semantic-invariant `[phys_k, v_2d]` (22 ch) -> `h_geo` + 5-class
     structural super-group logits `geo_logits_k` (Flat Ground, Compact VRU, Volumetric
     Vehicle, Tall Vertical/Other, Free). Mathematically invariant (`diff == 0.0`) to any
     2D semantic corruption, with zero false road/sidewalk contradictions.
  2. Non-circular `PhysSemGate`:
     Compares `GeoStream`'s 4 occupied structural groups `q_geo_grp` with projected 2D
     lifted `sem_grp` using 6 scale-invariant diagnostic channels (local + active-pillar-
     weighted scene mean) plus `phys_k`, trained with class-balanced self-supervised BCE
     (zero collapse to 1-p_drop!). Gates semantic inputs EARLY before the 2D FPN and
     stratified-Z branch AND on the direct anchor.
  3. Fast Coupled 2D-Context FPN (`c_bev=36`) + Lightweight Stratified-Z Refinement:
     Runs multi-scale 2-conv 3x3 FPN once in 2D (`c_bev=36`), then couples into `K=4, c_z=20`
     via depthwise-spatial + pointwise cross-layer/cross-channel mixing + zero-blur sharp skip.
  4. Exact Algebraic 2nd-Order Hermite-Slab Continuous-Z Readout:
     Models intra-layer height variation AND vertical thickness via `z_mean_k` and `z_std_k`
     using a single fast `[Z, 3K] @ [M, 3K, C]` matmul (zero extra dense 3D tensor!).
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


v22 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v22_ablation.py'))))
v2 = v22.v2
v21 = v22.v21
_make_phi_k = v22._make_phi_k
_build_pools = v22._build_pools
_sample_batch = v22._sample_batch
_nparams = v22._nparams
build_dataset_v22 = v22.build_dataset_v22
BEV2DBaseline = v22.BEV2DBaseline
BEV2DBaselinePlus = v22.BEV2DBaselinePlus
PriorOccV22Net = v22.PriorOccV22Net
probe = v22.probe
s = v22.s
TRAIN, TEST = v22.TRAIN, v22.TEST
NY, NX, NZ = v22.NY, v22.NX, v22.NZ
Z0, Z1 = v22.Z0, v22.Z1


def _adamw_step_fast(params, moments, step, lr, wd=1e-4, beta1=0.9, beta2=0.999, eps=1e-8):
    bc1 = 1.0 - beta1 ** step
    bc2 = 1.0 - beta2 ** step
    inv_bc1 = 1.0 / bc1
    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
    with torch.no_grad():
        for p, (m, v) in zip(params, moments):
            if p.grad is None:
                continue
            g = p.grad
            if wd and p.ndim >= 2:
                p.mul_(1.0 - lr * wd)
            m.mul_(beta1).add_(g, alpha=1.0 - beta1)
            v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
            denom = v.sqrt().mul_(inv_sqrt_bc2).add_(eps)
            p.addcdiv_(m, denom, value=-lr * inv_bc1)


# 4 occupied physical structural super-groups + Free (4)
#   0: Flat Ground        {11: road, 12: other_flat, 13: sidewalk, 14: terrain}
#   1: Compact VRU/Small  {1: barrier, 2: bicycle, 6: motorcycle, 7: pedestrian, 8: traffic_cone}
#   2: Volumetric Vehicle {3: bus, 4: car, 5: construction, 9: trailer, 10: truck}
#   3: Tall Vertical/Other{0: others, 15: manmade/wall, 16: vegetation}
#   4: Free               {17: free}
_STRUCT_GROUPS = (
    (11, 12, 13, 14),
    (1, 2, 6, 7, 8),
    (3, 4, 5, 9, 10),
    (0, 15, 16),
)


class PriorOccV3Net(nn.Module):
    """GeoSem-Coupled Stratified Hermite-Slab Network (v3.1)."""

    def __init__(self, k_layers=4, c_geo=24, c_bev=36, c_z=20, nz=NZ, num_classes=18,
                 use_hermite=True, use_phys_gate=True):
        super().__init__()
        self.k_layers = k_layers
        self.c_geo = c_geo
        self.c_bev = c_bev
        self.c_z = c_z
        self.nz = nz
        self.num_classes = num_classes
        self.use_hermite = use_hermite
        self.use_phys_gate = use_phys_gate
        self.log17 = math.log(17.0)
        kz = k_layers * c_z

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
        m_basis_lin = torch.cat((phi, z_hat[:, None] * phi), dim=1)  # [Z, 2K]
        m_basis_quad = torch.cat((phi, z_hat[:, None] * phi, z_hat.square()[:, None] * phi), dim=1)  # [Z, 3K]
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)
        self.register_buffer('m_basis_lin', m_basis_lin, persistent=False)
        self.register_buffer('m_basis_quad', m_basis_quad, persistent=False)

        # ---- Module 1: GeoStream (100% semantic-free stratified geometry encoder) ----
        geo_in = k_layers * 5 + 2  # 22 ch
        self.geo_stem = nn.Sequential(
            nn.Conv2d(geo_in, c_geo, 1, bias=False),
            nn.BatchNorm2d(c_geo, momentum=0.05),
            nn.SiLU(),
        )
        self.geo_b1 = nn.Sequential(
            nn.Conv2d(c_geo, c_geo, 3, padding=1, groups=c_geo, bias=False),
            nn.BatchNorm2d(c_geo, momentum=0.05),
            nn.SiLU(),
            nn.Conv2d(c_geo, c_geo, 1, bias=False),
            nn.BatchNorm2d(c_geo, momentum=0.05),
        )
        self.geo_b2 = nn.Sequential(
            nn.Conv2d(c_geo, c_geo, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_geo, momentum=0.05),
            nn.SiLU(),
        )
        self.geo_cls_head = nn.Conv2d(c_geo, k_layers * 5, 1)

        # ---- Module 2: Non-Circular PhysSemGate ----
        if use_phys_gate:
            # Per-layer input: phys_k (5) + diag_loc (6) + diag_scene (6) = 17
            self.phys_gate = nn.Sequential(
                nn.Conv2d(17, 16, 1),
                nn.SiLU(),
                nn.Conv2d(16, 1, 1),
            )
            nn.init.zeros_(self.phys_gate[-1].weight)
            nn.init.constant_(self.phys_gate[-1].bias, 2.0)

        # ---- Module 3: Fast Coupled 2D-Context FPN ----
        self.bev_stem = nn.Sequential(
            nn.Conv2d(2 + 34 + c_geo, c_bev, 1, bias=False),
            nn.BatchNorm2d(c_bev, momentum=0.05),
            nn.SiLU(),
        )

        def _res2d():
            return nn.Sequential(
                nn.Conv2d(c_bev, c_bev, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_bev, momentum=0.05),
                nn.SiLU(),
                nn.Conv2d(c_bev, c_bev, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_bev, momentum=0.05),
            )

        self.b1 = _res2d()
        self.b2 = _res2d()
        self.b3 = _res2d()
        self.bev_fuse = nn.Sequential(
            nn.Conv2d(c_bev, c_bev, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_bev, momentum=0.05),
            nn.SiLU(),
        )

        # ---- Module 3b: Lightweight Stratified-Z Refinement ----
        self.z_stem_k = nn.Conv2d(5 + 34, c_z, 1, bias=False)
        self.bev_to_k = nn.Conv2d(c_bev, kz, 1, bias=False)
        self.geo_to_k = nn.Conv2d(c_geo, kz, 1, bias=False)
        self.layer_emb = nn.Parameter(torch.zeros(1, k_layers, c_z, 1, 1))
        self.z_bn0 = nn.BatchNorm2d(kz, momentum=0.05)

        # Depthwise spatial + pointwise full cross-layer/cross-channel mixing
        self.z_dw = nn.Sequential(
            nn.Conv2d(kz, kz, 3, padding=1, groups=kz, bias=False),
            nn.BatchNorm2d(kz, momentum=0.05),
            nn.SiLU(),
        )
        self.z_pw = nn.Sequential(
            nn.Conv2d(kz, kz, 1, bias=False),
            nn.BatchNorm2d(kz, momentum=0.05),
        )
        # Zero-blur sharp skip from raw [phys_k, s_k_g]
        self.sharp_skip = nn.Conv2d(5 + 34, c_z, 1, bias=False)

        # ---- Module 4: Exact Algebraic 2nd-Order Hermite-Slab Continuous-Z Readout ----
        self.l0_head = nn.Linear(c_z + 5, num_classes)
        self.l1_head = nn.Linear(c_z + 5, num_classes)
        nn.init.zeros_(self.l1_head.weight)
        nn.init.zeros_(self.l1_head.bias)
        if use_hermite:
            self.l2_head = nn.Linear(c_z + 5, num_classes)
            nn.init.zeros_(self.l2_head.weight)
            nn.init.zeros_(self.l2_head.bias)
        self.z_bias = nn.Parameter(torch.zeros(nz, num_classes))

        self.prior_gain_m = nn.Parameter(torch.full((17,), 0.5))
        self.prior_gain_p = nn.Parameter(torch.full((17,), 0.1))

    def forward_geo(self, f_grid, l_grid):
        """100% semantic-free stratified geometry encoder."""
        b, k, _, ny, nx = l_grid.shape
        v_2d = f_grid[:, :2]
        phys_k = l_grid[:, :, :5]
        g_in = torch.cat((phys_k.reshape(b, k * 5, ny, nx), v_2d), dim=1)
        gs = self.geo_stem(g_in)
        g1 = F.silu(gs + self.geo_b1(gs))
        g2_in = F.avg_pool2d(g1, 2, ceil_mode=True)
        g2 = F.interpolate(self.geo_b2(g2_in), size=(ny, nx), mode='bilinear', align_corners=False)
        h_geo = g1 + g2
        geo_logits_k = self.geo_cls_head(h_geo).view(b, k, 5, ny, nx)
        return h_geo, geo_logits_k

    def encode(self, f_grid, l_grid, force_gate_one=False):
        b, k, _, ny, nx = l_grid.shape
        s_2d = f_grid[:, 2:]
        phys_k = l_grid[:, :, :5]
        sem_m = l_grid[:, :, 5:22].clamp_min(0.0)
        sem_p = l_grid[:, :, 22:39].clamp_min(0.0)
        peak_ex = (sem_p - sem_m).clamp_min(0.0)

        # 1. Pure semantic-free geometry stream (5 physical structural groups)
        h_geo, geo_logits_k = self.forward_geo(f_grid, l_grid)

        # 2. Non-circular PhysSemGate (4 occupied structural super-groups)
        if self.use_phys_gate:
            q_geo_occ = F.softmax(geo_logits_k.detach(), dim=2)[:, :, :4]
            q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)
            sem_mass = sem_m.sum(dim=2, keepdim=True)
            sem_prob = sem_m / sem_mass.clamp_min(1e-4)
            sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_prob, self.p_grp)
            sem_ent = -(sem_prob * sem_prob.clamp_min(1e-6).log()).sum(dim=2, keepdim=True) / self.log17
            geo_sem_dot = (q_geo_grp * sem_grp).sum(dim=2, keepdim=True)
            geo_sem_l1 = (q_geo_grp - sem_grp).abs().sum(dim=2, keepdim=True)
            geo_top1_in_sem = sem_grp.gather(2, q_geo_grp.argmax(dim=2, keepdim=True))
            sem_top1_in_geo = q_geo_grp.gather(2, sem_grp.argmax(dim=2, keepdim=True))
            diag_loc = torch.cat(
                (sem_mass, sem_ent, geo_sem_dot, geo_sem_l1, geo_top1_in_sem, sem_top1_in_geo),
                dim=2,
            )  # [B, K, 6, Y, X]
            w_act = phys_k[:, :, 0:1].clamp_min(1e-3)
            diag_scene = (diag_loc * w_act).sum(dim=(3, 4), keepdim=True) / w_act.sum(dim=(3, 4), keepdim=True)
            diag_scene = diag_scene.expand_as(diag_loc)
            gate_in = torch.cat((phys_k, diag_loc, diag_scene), dim=2).reshape(b * k, 17, ny, nx)
            g_logit_k = self.phys_gate(gate_in).view(b, k, 1, ny, nx)
            g_trust_k = torch.ones_like(g_logit_k) if force_gate_one else torch.sigmoid(g_logit_k)
        else:
            g_logit_k = None
            g_trust_k = phys_k.new_ones((b, k, 1, ny, nx))

        # Early semantic gating BEFORE 2D FPN and stratified-Z branch
        w_m = phys_k[:, :, 0:1]
        g_2d = (g_trust_k * w_m).sum(dim=1) / w_m.sum(dim=1).clamp_min(1e-4)  # [B, 1, Y, X]
        s_2d_g = g_2d * s_2d
        sem_cat = torch.cat((sem_m, peak_ex), dim=2)  # [B, K, 34, Y, X]
        s_k_g = g_trust_k * sem_cat

        # 3a. Fast Coupled 2D-Context FPN
        bev_in = torch.cat((f_grid[:, :2], s_2d_g, h_geo), dim=1)
        bs = self.bev_stem(bev_in)
        p1 = F.silu(bs + self.b1(bs))
        p2_in = F.avg_pool2d(p1, 2, ceil_mode=True)
        p2 = F.silu(p2_in + self.b2(p2_in))
        p3_in = F.avg_pool2d(p2, 2, ceil_mode=True)
        p3 = F.silu(p3_in + self.b3(p3_in))
        u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        h_bev = self.bev_fuse(u1)

        # 3b. Lightweight Stratified-Z Refinement
        raw_k = torch.cat((phys_k, s_k_g), dim=2).reshape(b * k, 39, ny, nx)
        zk_stem = self.z_stem_k(raw_k).view(b, k, self.c_z, ny, nx)
        b_to_k = self.bev_to_k(h_bev).view(b, k, self.c_z, ny, nx)
        g_to_k = self.geo_to_k(h_geo).view(b, k, self.c_z, ny, nx)
        z_mix_in = (zk_stem + b_to_k + g_to_k + self.layer_emb).reshape(b, k * self.c_z, ny, nx)
        z0 = F.silu(self.z_bn0(z_mix_in))
        z1 = F.silu(z0 + self.z_pw(self.z_dw(z0))).view(b, k, self.c_z, ny, nx)
        skip = self.sharp_skip(raw_k).view(b, k, self.c_z, ny, nx)
        h_k = z1 + skip
        return (h_k, g_trust_k, g_logit_k, geo_logits_k)

    def decode(self, enc, l_grid, si, yp, xp, return_aux=False, z_flip=False):
        h_k, g_trust_k, g_logit_k, geo_logits_k = enc
        hp = h_k[si, :, :, yp, xp]                 # [M, K, c_z]
        phys_p = l_grid[si, :, :5, yp, xp]         # [M, K, 5]
        sem_m = l_grid[si, :, 5:22, yp, xp].clamp_min(0.0)
        sem_p = l_grid[si, :, 22:39, yp, xp].clamp_min(0.0)
        peak_ex = (sem_p - sem_m).clamp_min(0.0)
        g_t = g_trust_k[si, :, :, yp, xp]          # [M, K, 1]

        feat = torch.cat((hp, phys_p), dim=-1)     # [M, K, c_z + 5]
        l0 = self.l0_head(feat)
        l1 = self.l1_head(feat)
        z_m = phys_p[..., 1].clamp(0.0, 1.0)
        z_s = phys_p[..., 2].clamp(0.0, 0.5)

        anchor_k = (
            torch.log1p(4.0 * sem_m) * self.prior_gain_m.view(1, 1, 17)
            + torch.log1p(4.0 * peak_ex) * self.prior_gain_p.view(1, 1, 17)
        ) * g_t

        if self.use_hermite:
            l2 = self.l2_head(feat)
            a_term = l0 - z_m.unsqueeze(-1) * l1 + 0.5 * (z_m.square() - z_s.square()).unsqueeze(-1) * l2
            a_term = torch.cat((a_term[..., :17] + anchor_k, a_term[..., 17:]), dim=-1)
            b_term = l1 - z_m.unsqueeze(-1) * l2
            c_term = 0.5 * l2
            basis = self.m_basis_quad.flip(dims=(0,)) if z_flip else self.m_basis_quad
            logits = torch.matmul(basis, torch.cat((a_term, b_term, c_term), dim=1)) + self.z_bias.unsqueeze(0)
        else:
            a_term = l0 - z_m.unsqueeze(-1) * l1
            a_term = torch.cat((a_term[..., :17] + anchor_k, a_term[..., 17:]), dim=-1)
            basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
            logits = torch.matmul(basis, torch.cat((a_term, l1), dim=1)) + self.z_bias.unsqueeze(0)

        if return_aux:
            g_l = g_logit_k[si, :, :, yp, xp] if g_logit_k is not None else None
            geo_u = geo_logits_k[si, :, :, yp, xp]  # [M, K, C]
            return logits, g_t, g_l, geo_u
        return logits


@torch.no_grad()
def verify_hermite_algebraic_parity():
    torch.manual_seed(11)
    net = PriorOccV3Net(use_hermite=True, use_phys_gate=True).eval()
    nn.init.normal_(net.l1_head.weight, std=0.1)
    nn.init.normal_(net.l1_head.bias, std=0.1)
    nn.init.normal_(net.l2_head.weight, std=0.1)
    nn.init.normal_(net.l2_head.bias, std=0.1)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    l_g[:, :, 2] = l_g[:, :, 2].clamp(0.0, 0.4)
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])
    enc = net.encode(f, l_g)
    out_alg, g_t, _, _ = net.decode(enc, l_g, si, yp, xp, return_aux=True)

    # Explicit unfactorized Hermite-Slab reference
    h_k = enc[0]
    hp = h_k[si, :, :, yp, xp]
    phys_p = l_g[si, :, :5, yp, xp]
    sem_m = l_g[si, :, 5:22, yp, xp].clamp_min(0.0)
    sem_p = l_g[si, :, 22:39, yp, xp].clamp_min(0.0)
    peak_ex = (sem_p - sem_m).clamp_min(0.0)
    feat = torch.cat((hp, phys_p), dim=-1)
    l0 = net.l0_head(feat)
    l1 = net.l1_head(feat)
    l2 = net.l2_head(feat)
    z_m = phys_p[..., 1].clamp(0.0, 1.0)
    z_s = phys_p[..., 2].clamp(0.0, 0.5)
    dz = net.z_hat[None, :, None] - z_m[:, None, :]
    h2 = 0.5 * (dz.square() - z_s[:, None, :].square())
    w0 = net.phi[None, :, :]
    ref = (
        torch.einsum('zk,mkc->mzc', net.phi, l0)
        + torch.einsum('mzk,mkc->mzc', w0 * dz, l1)
        + torch.einsum('mzk,mkc->mzc', w0 * h2, l2)
        + net.z_bias[None, :, :]
    )
    anchor_k = (
        torch.log1p(4.0 * sem_m) * net.prior_gain_m.view(1, 1, 17)
        + torch.log1p(4.0 * peak_ex) * net.prior_gain_p.view(1, 1, 17)
    ) * g_t
    ref = ref.clone()
    ref[..., :17] = ref[..., :17] + torch.einsum('zk,mkc->mzc', net.phi, anchor_k)
    diff = (out_alg - ref).abs().max().item()
    assert diff < 1e-5, f'Hermite algebraic parity failed: max_abs_diff={diff}'
    print(f'[parity] Algebraic Hermite-Slab vs unfactored max_abs_diff={diff:.3e} (OK)', flush=True)


@torch.no_grad()
def verify_geo_invariance():
    torch.manual_seed(17)
    net = PriorOccV3Net(use_hermite=True, use_phys_gate=True).eval()
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    h1, g1 = net.forward_geo(f, l_g)

    f_bad = f.clone()
    l_bad = l_g.clone()
    f_bad[:, 2:] = torch.randn_like(f_bad[:, 2:]) * 5.0
    l_bad[:, :, 5:] = torch.rand_like(l_bad[:, :, 5:]) * 3.0
    h2, g2 = net.forward_geo(f_bad, l_bad)

    dh = (h1 - h2).abs().max().item()
    dg = (g1 - g2).abs().max().item()
    assert dh == 0.0 and dg == 0.0, f'GeoStream leaked semantics: dh={dh}, dg={dg}'
    print(f'[geo-invariance] GeoStream max_abs_diff h_geo={dh:.1f}, geo_logits={dg:.1f} (OK)', flush=True)


def _apply_prior_drop_mask_v3(f_b, l_b, aug_rng, p_drop=0.15):
    """Perturb ONLY 2D semantic channels with 4 realistic modes; return pixel-level corrupt_map [B, 1, Y, X]."""
    b, _, ny, nx = f_b.shape
    f_out = f_b.clone()
    l_out = l_b.clone()
    corrupt_map = torch.zeros((b, 1, ny, nx), dtype=torch.float32)
    for bi in range(b):
        if float(torch.rand((), generator=aug_rng).item()) >= p_drop:
            continue
        mode = float(torch.rand((), generator=aug_rng).item())
        if mode < 0.35:
            # Global cyclic class shift + mix
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            f_out[bi, 2:19] = 0.25 * f_out[bi, 2:19] + 0.75 * torch.roll(f_out[bi, 2:19], shift, dims=0)
            f_out[bi, 19:36] = 0.25 * f_out[bi, 19:36] + 0.75 * torch.roll(f_out[bi, 19:36], shift, dims=0)
            l_out[bi, :, 5:22] = 0.25 * l_out[bi, :, 5:22] + 0.75 * torch.roll(l_out[bi, :, 5:22], shift, dims=1)
            l_out[bi, :, 22:39] = 0.25 * l_out[bi, :, 22:39] + 0.75 * torch.roll(l_out[bi, :, 22:39], shift, dims=1)
            corrupt_map[bi].fill_(1.0)
        elif mode < 0.60:
            # Uniform/zeroed semantic prior
            f_out[bi, 2:].zero_()
            l_out[bi, :, 5:].zero_()
            corrupt_map[bi].fill_(1.0)
        elif mode < 0.80:
            # Spatial shift +-1..2 px
            dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            f_out[bi, 2:] = torch.roll(f_out[bi, 2:], shifts=(dy, dx), dims=(-2, -1))
            l_out[bi, :, 5:] = torch.roll(l_out[bi, :, 5:], shifts=(dy, dx), dims=(-2, -1))
            corrupt_map[bi].fill_(1.0)
        else:
            # Local rectangular patch class corruption (forces LOCAL contradiction detection!)
            ph = int(torch.randint(max(2, ny // 4), max(3, ny // 2 + 1), (), generator=aug_rng).item())
            pw = int(torch.randint(max(2, nx // 4), max(3, nx // 2 + 1), (), generator=aug_rng).item())
            y0 = int(torch.randint(0, max(1, ny - ph + 1), (), generator=aug_rng).item())
            x0 = int(torch.randint(0, max(1, nx - pw + 1), (), generator=aug_rng).item())
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            f_out[bi, 2:19, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                f_out[bi, 2:19, y0:y0 + ph, x0:x0 + pw], shift, dims=0)
            f_out[bi, 19:36, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                f_out[bi, 19:36, y0:y0 + ph, x0:x0 + pw], shift, dims=0)
            l_out[bi, :, 5:22, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                l_out[bi, :, 5:22, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
            l_out[bi, :, 22:39, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                l_out[bi, :, 22:39, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
            corrupt_map[bi, 0, y0:y0 + ph, x0:x0 + pw] = 1.0
    return f_out, l_out, corrupt_map


def fit_net_v3(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
               batch_sc=4, n_vox=2048, p_drop=0.0, device='cpu'):
    # Strictly isolated CPU RNG so ALL models draw identical scenes/voxels/augmentations!
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    net = net.to(device)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    is_v3 = isinstance(net, PriorOccV3Net)
    is_v22 = isinstance(net, PriorOccV22Net)
    k_of_z = net.phi.argmax(dim=-1) if is_v3 else None  # [Z] on device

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

        fb_cpu = f_grid[sc_ids]
        lb_cpu = l_grid[sc_ids]
        corrupt_map_cpu = None
        if p_drop > 0.0:
            if is_v3:
                fb_cpu, lb_cpu, corrupt_map_cpu = _apply_prior_drop_mask_v3(fb_cpu, lb_cpu, aug_rng, p_drop=p_drop)
            else:
                fb_cpu, lb_cpu, c_sc = v22._apply_prior_drop_mask(fb_cpu, lb_cpu, aug_rng, p_drop=p_drop)
                corrupt_map_cpu = c_sc.float().view(-1, 1, 1, 1).expand(-1, 1, NY, NX).clone()

        fb = fb_cpu.to(device, non_blocking=False)
        lb = lb_cpu.to(device, non_blocking=False)
        u_sl = u_sl_cpu.to(device)
        u_yp = u_yp_cpu.to(device)
        u_xp = u_xp_cpu.to(device)
        inv = inv_cpu.to(device)
        z_b = z_b_cpu.to(device)
        y_b = y_b_cpu.to(device)

        enc = net.encode(fb, lb)
        if is_v3:
            logits_u, _, g_logit_u, geo_u = net.decode(enc, lb, u_sl, u_yp, u_xp, return_aux=True)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)
            # Pure-Geo structural super-group auxiliary supervision on exact same labels
            k_star = k_of_z.index_select(0, z_b)
            y_grp = net.cls_to_grp.index_select(0, y_b)
            loss = loss + 0.20 * F.cross_entropy(geo_u[inv, k_star], y_grp)
            # Class-balanced self-supervised PhysSemGate loss (prevents collapse to 1-p_drop!)
            if net.use_phys_gate and g_logit_u is not None and corrupt_map_cpu is not None:
                c_map = corrupt_map_cpu.to(device)
                t_clean = (1.0 - c_map[u_sl, :, u_yp, u_xp]).unsqueeze(1).expand_as(g_logit_u)
                bce = F.binary_cross_entropy_with_logits(g_logit_u, t_clean, reduction='none')
                m_clean = t_clean > 0.5
                m_corr = ~m_clean
                has_c = bool(m_clean.any().item())
                has_x = bool(m_corr.any().item())
                if has_c and has_x:
                    gate_loss = 0.5 * bce[m_clean].mean() + 0.5 * bce[m_corr].mean()
                elif has_c:
                    gate_loss = bce[m_clean].mean()
                else:
                    gate_loss = bce[m_corr].mean()
                w_gate = 0.25 * min(1.0, step / max(1.0, 0.25 * steps))
                loss = loss + w_gate * gate_loss
        elif is_v22 and corrupt_map_cpu is not None:
            logits_u, _, g_logit = net.decode(enc, lb, u_sl, u_yp, u_xp, return_gate=True)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)
            t_clean = (1.0 - corrupt_map_cpu.to(device)[u_sl, :, u_yp, u_xp]).unsqueeze(1).expand_as(g_logit)
            loss = loss + 0.05 * F.binary_cross_entropy_with_logits(g_logit, t_clean)
        else:
            logits_u = net.decode(enc, lb, u_sl, u_yp, u_xp)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)

        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v3(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cpu',
               force_gate_one=False, z_flip=False):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
    is_v3 = isinstance(net, PriorOccV3Net)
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
        if is_v3:
            enc = net.encode(fb, lb, force_gate_one=force_gate_one)
            raw_u, gt, _, _ = net.decode(enc, lb, u_sl_d, u_yp_d, u_xp_d, return_aux=True, z_flip=z_flip)
            if net.use_phys_gate:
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
    return preds, (g_sum / g_cnt if g_cnt > 0 else float('nan'))


def _feat_mib(net):
    if isinstance(net, PriorOccV3Net):
        # Packed live feature tensors: h_k (K*c_z) + h_geo (c_geo)
        c_dim = net.k_layers * net.c_z + net.c_geo
    elif isinstance(net, PriorOccV22Net):
        c_dim = net.k_layers * net.c
    else:
        c_dim = 36
    return (c_dim * 200 * 200 * 4) / (1024 ** 2)


@torch.no_grad()
def bench_200(specs, device='cpu'):
    # Always run single-thread CPU benchmark for apples-to-apples comparison
    f_cpu = torch.randn(1, 36, 200, 200)
    l_cpu = torch.randn(1, 4, 39, 200, 200).abs()
    si_cpu = torch.zeros(22000, dtype=torch.long)
    yp_cpu = torch.randint(0, 200, (22000,))
    xp_cpu = torch.randint(0, 200, (22000,))
    has_cuda = (device == 'cuda') and torch.cuda.is_available()
    if has_cuda:
        f_g = f_cpu.cuda()
        l_g = l_cpu.cuda()
        si_g = si_cpu.cuda()
        yp_g = yp_cpu.cuda()
        xp_g = xp_cpu.cuda()

    out = {}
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
        gpu_ms, vram_mib = float('nan'), float('nan')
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
        out[label] = (cpu_ms, mib, gpu_ms, vram_mib)
    return out


def _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                     case, q_mode, label, nets, device, force_gate_one=False, z_flip=False, prefix='v3'):
    out_pairs = [
        predict_v3(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0],
                   device=device, force_gate_one=force_gate_one, z_flip=z_flip)
        for net in nets
    ]
    preds = [p for p, _ in out_pairs]
    g_vals = [g for _, g in out_pairs if not math.isnan(g)]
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


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print('[v3.1] CUDA unavailable, falling back to cpu', flush=True)
        device = 'cpu'
    print(f'[v3.1] device={device} (torch={torch.__version__}, tf32=False)', flush=True)

    verify_hermite_algebraic_parity()
    verify_geo_invariance()

    model_cfg = [
        ('bev2d_fpn',          0.00, lambda: BEV2DBaseline(c=36, out_c=72)),
        ('bev2d_fpn_plus',     0.00, lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
        ('priorocc_v22_pdrop', 0.10, lambda: PriorOccV22Net(k_layers=4, c=36)),
        ('v31_lin_nogate',     0.12, lambda: PriorOccV3Net(use_hermite=False, use_phys_gate=False)),
        ('v31_lin_gate',       0.12, lambda: PriorOccV3Net(use_hermite=False, use_phys_gate=True)),
        ('v31_hermite_gate',   0.12, lambda: PriorOccV3Net(use_hermite=True,  use_phys_gate=True)),
    ]
    print('[v3.1] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, fn in model_cfg:
        np_tot = _nparams(fn())
        print(f'  {name:20s} p_drop={pd:.2f}  TOTAL={np_tot:7,}', flush=True)
        if name.startswith('v31_'):
            assert np_tot < 111436, f'{name} params {np_tot} must be < 111,436!'

    train_ids = range(415000, 415008) if args.smoke else TRAIN
    test_ids = range(416000, 416004) if args.smoke else (range(416000, 416016) if args.quick else TEST)
    steps = 12 if args.smoke else args.steps
    seeds = (0,) if (args.smoke or args.quick) else (0, 1, 2)
    cases = ('bend',) if args.smoke else (
        ('bend', 'yaw', 'junction') if args.quick else ('bend', 'junction', 'yaw', 'transverse', 'reverse')
    )
    q_modes = ('clean',) if args.smoke else ('clean', 'pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off')

    if not args.smoke:
        bench_200([(name, fn()) for name, _, fn in model_cfg], device=device)

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(train_ids, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(train_ids))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    trained = {}
    for name, pd, fn in model_cfg:
        tm = time.perf_counter()
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            net = fn()
            trained[name].append(
                fit_net_v3(net, f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, steps,
                           p_drop=pd, device=device)
            )
        if device == 'cuda':
            torch.cuda.synchronize()
        print(f'[v3.1] Fitted {name:20s} ({len(seeds)}s x {steps}, p_drop={pd:.2f}) in {time.perf_counter()-tm:.1f}s', flush=True)

    rows = []
    for case in cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, case, k_layers=4, q_mode='clean')
        for name, _, _ in model_cfg:
            _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                             case, 'clean', name, trained[name], device, prefix='v3.1')
        # Causal controls on both v31_lin_gate and v31_hermite_gate
        for gname in ('v31_lin_gate', 'v31_hermite_gate'):
            _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                             case, 'clean', f'{gname}_gate1', trained[gname], device,
                             force_gate_one=True, prefix='v3.1-ctl')
        if case == 'bend':
            _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                             case, 'clean', 'v31_hermite_zflip', trained['v31_hermite_gate'], device,
                             z_flip=True, prefix='v3.1-ctl')

    if not args.smoke:
        print('\n=== PriorOcc-v3.1 Robustness & 4-Group PhysSemGate (bend) ===', flush=True)
        for qm in q_modes[1:]:
            te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, 'bend', k_layers=4, q_mode=qm)
            for name, _, _ in model_cfg:
                _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                 'bend', qm, name, trained[name], device, prefix='v3.1-rob')
            for gname in ('v31_lin_gate', 'v31_hermite_gate'):
                _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                 'bend', qm, f'{gname}_gate1', trained[gname], device,
                                 force_gate_one=True, prefix='v3.1-ctl')

        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_trust'])
            w.writerows(rows)
        print(f'[v3.1] Saved -> {args.csv}', flush=True)

    print(f'[v3.1] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--device', type=str, default='cuda', choices=('cpu', 'cuda'))
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v31_ablation.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
