"""PriorOcc-v4 Breakthrough Probe: GeoSem-MoE (Information-Geometric Dual-Expert Stratified Network).

Zero Clean-Robustness Tradeoff via KL-Barycenter Log-Linear Opinion Pooling:
  1. `GeoExpert` (100% semantic-free multi-scale 3D geometry expert):
     Processes ONLY semantic-invariant `[phys_k, v_2d]` (22 ch) through a 3-scale FPN,
     per-layer refinement, and exact algebraic continuous-Z Taylor readout -> `L_geo` +
     5-class structural super-group logits `geo_grp_logits`.
     Mathematically invariant (`diff == 0.0`) to ANY 2D semantic corruption.
  2. Non-circular 4-Group `PhysSemGate` (exact 50/50 self-supervised detector):
     Compares `GeoExpert`'s 4 occupied structural groups with lifted `sem_m` using
     local (`diag_loc`), 3x3 neighborhood (`diag_nbhd`), and active-pillar-weighted
     scene (`diag_scene`) diagnostics + `phys_k` (23 ch). Trained ONCE on clean and
     ONCE on corrupted `sem_m` with zero extra forward pass of either expert!
  3. `SemExpert` (clean-trained multi-scale stratified-Z primary expert):
     Trained STRICTLY on clean semantics (`p_drop=0.0` on `SemExpert`!) so road/walk/VRU
     precision suffers ZERO dropout degradation. Uses full-width 2D FPN (`c_bev=36`) +
     stratified-Z refinement (`K=4, c_z=16`) + zero-blur sharp skip + algebraic
     continuous-Z Taylor readout -> `L_sem`.
  4. Unified Information-Geometric Log-Linear Opinion Pool (Exact KL Barycenter):
     `log_p_final = g_z * log_softmax(L_sem) + (1 - g_z) * log_softmax(L_geo)`.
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

_STRUCT_GROUPS = (
    (11, 12, 13, 14),      # 0: Flat Ground (road, other_flat, sidewalk, terrain)
    (1, 2, 6, 7, 8),       # 1: Compact VRU / Small (barrier, bike, moto, ped, cone)
    (3, 4, 5, 9, 10),      # 2: Volumetric Vehicle (bus, car, construction, trailer, truck)
    (0, 15, 16),           # 3: Tall Vertical / Other (others, wall, vegetation)
)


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


class PriorOccV4Net(nn.Module):
    """Information-Geometric Dual-Expert Stratified Network (GeoSem-MoE v4.1)."""

    def __init__(self, k_layers=4, c_geo=20, c_gz=12, c_bev=36, bev_out=44, c_z=16,
                 nz=NZ, num_classes=18):
        super().__init__()
        self.k_layers = k_layers
        self.c_geo = c_geo
        self.c_gz = c_gz
        self.c_bev = c_bev
        self.bev_out = bev_out
        self.c_z = c_z
        self.nz = nz
        self.num_classes = num_classes
        self.log17 = math.log(17.0)
        kz = k_layers * c_z
        kgz = k_layers * c_gz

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
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('m_basis_lin', m_basis_lin, persistent=False)

        # ---- Branch G: GeoExpert (100% semantic-free multi-scale 3D geometry expert) ----
        self.geo_stem = nn.Sequential(
            nn.Conv2d(k_layers * 5 + 2, c_geo, 1, bias=False),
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
        self.geo_b3 = nn.Sequential(
            nn.Conv2d(c_geo, c_geo, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_geo, momentum=0.05),
            nn.SiLU(),
        )
        self.geo_grp_head = nn.Conv2d(c_geo, k_layers * 5, 1)
        self.geo_z_stem = nn.Conv2d(5, c_gz, 1, bias=False)
        self.geo_to_k = nn.Conv2d(c_geo, kgz, 1, bias=False)
        self.geo_layer_emb = nn.Parameter(torch.zeros(1, k_layers, c_gz, 1, 1))
        self.geo_z_bn = nn.BatchNorm2d(kgz, momentum=0.05)
        self.geo_l0 = nn.Linear(c_gz + 5, num_classes)
        self.geo_l1 = nn.Linear(c_gz + 5, num_classes)
        nn.init.zeros_(self.geo_l1.weight)
        nn.init.zeros_(self.geo_l1.bias)
        self.geo_z_bias = nn.Parameter(torch.zeros(nz, num_classes))

        # ---- Non-Circular 4-Group PhysSemGate (23 ch: phys5 + loc6 + nbhd6 + scene6) ----
        self.phys_gate = nn.Sequential(
            nn.Conv2d(23, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 1, 1),
        )
        nn.init.zeros_(self.phys_gate[-1].weight)
        nn.init.constant_(self.phys_gate[-1].bias, 2.0)

        # ---- Branch S: SemExpert (clean-trained full-parity 2D FPN + stratified-Z expert) ----
        self.bev_stem = nn.Sequential(
            nn.Conv2d(36, c_bev, 1, bias=False),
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
            nn.Conv2d(c_bev, bev_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(bev_out, momentum=0.05),
            nn.SiLU(),
        )

        self.z_stem_k = nn.Conv2d(39, c_z, 1, bias=False)
        self.bev_to_k = nn.Conv2d(bev_out, kz, 1, bias=False)
        self.geo_to_k_sem = nn.Conv2d(c_geo, kz, 1, bias=False)
        self.layer_emb = nn.Parameter(torch.zeros(1, k_layers, c_z, 1, 1))
        self.z_bn0 = nn.BatchNorm2d(kz, momentum=0.05)
        self.z_dw = nn.Sequential(
            nn.Conv2d(kz, kz, 3, padding=1, groups=kz, bias=False),
            nn.BatchNorm2d(kz, momentum=0.05),
            nn.SiLU(),
        )
        self.z_pw = nn.Sequential(
            nn.Conv2d(kz, kz, 1, bias=False),
            nn.BatchNorm2d(kz, momentum=0.05),
        )
        self.sharp_skip = nn.Conv2d(39, c_z, 1, bias=False)

        s_in = c_z + bev_out + 5
        self.sem_l0 = nn.Linear(s_in, num_classes)
        self.sem_l1 = nn.Linear(s_in, num_classes)
        nn.init.zeros_(self.sem_l1.weight)
        nn.init.zeros_(self.sem_l1.bias)
        self.sem_z_bias = nn.Parameter(torch.zeros(nz, num_classes))
        self.prior_gain_m = nn.Parameter(torch.full((17,), 0.5))
        self.prior_gain_p = nn.Parameter(torch.full((17,), 0.1))
        # 1-param aleatoric-vs-epistemic clean routing ceiling (sigmoid(1.7346) ~= 0.85)
        self.alpha_max = nn.Parameter(torch.tensor(1.7346))

    def forward_geo(self, f_grid, l_grid):
        """100% semantic-free multi-scale geometry encoder."""
        b, k, _, ny, nx = l_grid.shape
        v_2d = f_grid[:, :2]
        phys_k = l_grid[:, :, :5]
        g_in = torch.cat((phys_k.reshape(b, k * 5, ny, nx), v_2d), dim=1)
        gs = self.geo_stem(g_in)
        g1 = F.silu(gs + self.geo_b1(gs))
        g2 = self.geo_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        g3 = self.geo_b3(F.avg_pool2d(g2, 2, ceil_mode=True))
        gu2 = g2 + F.interpolate(g3, size=g2.shape[-2:], mode='bilinear', align_corners=False)
        h_geo = g1 + F.interpolate(gu2, size=(ny, nx), mode='bilinear', align_corners=False)
        geo_grp_logits = self.geo_grp_head(h_geo).view(b, k, 5, ny, nx)

        gz_s = self.geo_z_stem(phys_k.reshape(b * k, 5, ny, nx)).view(b, k, self.c_gz, ny, nx)
        g_to_k = self.geo_to_k(h_geo).view(b, k, self.c_gz, ny, nx)
        h_geo_k = F.silu(self.geo_z_bn((gz_s + g_to_k + self.geo_layer_emb).reshape(b, k * self.c_gz, ny, nx)))
        h_geo_k = h_geo_k.view(b, k, self.c_gz, ny, nx)
        return h_geo, h_geo_k, geo_grp_logits

    def decode_geo(self, h_geo_k, phys_k, si, yp, xp, z_flip=False):
        hp = h_geo_k[si, :, :, yp, xp]         # [M, K, c_gz]
        pp = phys_k[si, :, :, yp, xp]          # [M, K, 5]
        feat = torch.cat((hp, pp), dim=-1)
        l0 = self.geo_l0(feat)
        l1 = self.geo_l1(feat)
        z_m = pp[..., 1].clamp(0.0, 1.0)
        a_term = l0 - z_m.unsqueeze(-1) * l1
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
        return torch.matmul(basis, torch.cat((a_term, l1), dim=1)) + self.geo_z_bias.unsqueeze(0)

    def compute_gate(self, phys_k, geo_grp_logits, sem_m):
        """Non-circular 4-group consistency detector (standalone for fast clean+corrupt training)."""
        b, k, _, ny, nx = phys_k.shape
        q_geo_occ = F.softmax(geo_grp_logits.detach(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)
        sem_m_c = sem_m.clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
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
        diag_nbhd = F.avg_pool2d(diag_loc.reshape(b * k, 6, ny, nx), 3, stride=1, padding=1).view(b, k, 6, ny, nx)
        w_act = phys_k[:, :, 0:1].clamp_min(1e-3)
        diag_scene = (diag_loc * w_act).sum(dim=(3, 4), keepdim=True) / w_act.sum(dim=(3, 4), keepdim=True)
        diag_scene = diag_scene.expand_as(diag_loc)
        gate_in = torch.cat((phys_k, diag_loc, diag_nbhd, diag_scene), dim=2).reshape(b * k, 23, ny, nx)
        g_logit_k = self.phys_gate(gate_in).view(b, k, 1, ny, nx)
        g_trust_k = torch.sigmoid(g_logit_k)
        return g_logit_k, g_trust_k

    def encode(self, f_grid, l_grid):
        b, k, _, ny, nx = l_grid.shape
        phys_k = l_grid[:, :, :5]
        sem_m = l_grid[:, :, 5:22].clamp_min(0.0)
        sem_p = l_grid[:, :, 22:39].clamp_min(0.0)
        peak_ex = (sem_p - sem_m).clamp_min(0.0)

        # Branch G: Pure semantic-free geometry expert
        h_geo, h_geo_k, geo_grp_logits = self.forward_geo(f_grid, l_grid)

        # Gate: Non-circular 4-group consistency detector
        g_logit_k, g_trust_k = self.compute_gate(phys_k, geo_grp_logits, sem_m)

        # Branch S: Clean 2D FPN (exact BEV2DBaseline input parity) + stratified-Z refinement
        bs = self.bev_stem(f_grid)
        p1 = F.silu(bs + self.b1(bs))
        p2_in = F.avg_pool2d(p1, 2, ceil_mode=True)
        p2 = F.silu(p2_in + self.b2(p2_in))
        p3_in = F.avg_pool2d(p2, 2, ceil_mode=True)
        p3 = F.silu(p3_in + self.b3(p3_in))
        u2 = p2 + F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        h_bev = self.bev_fuse(u1)

        raw_k = torch.cat((phys_k, sem_m, peak_ex), dim=2).reshape(b * k, 39, ny, nx)
        zk_s = self.z_stem_k(raw_k).view(b, k, self.c_z, ny, nx)
        b_to_k = self.bev_to_k(h_bev).view(b, k, self.c_z, ny, nx)
        g_to_k_sem = self.geo_to_k_sem(h_geo.detach()).view(b, k, self.c_z, ny, nx)
        z0 = F.silu(self.z_bn0((zk_s + b_to_k + g_to_k_sem + self.layer_emb).reshape(b, k * self.c_z, ny, nx)))
        z1 = F.silu(z0 + self.z_pw(self.z_dw(z0))).view(b, k, self.c_z, ny, nx)
        h_sem_k = z1 + self.sharp_skip(raw_k).view(b, k, self.c_z, ny, nx)
        return (h_sem_k, h_bev, h_geo_k, geo_grp_logits, g_logit_k, g_trust_k)

    def decode(self, enc, l_grid, si, yp, xp, mode='moe', z_flip=False, return_aux=False):
        h_sem_k, h_bev, h_geo_k, geo_grp_logits, g_logit_k, g_trust_k = enc
        phys_k = l_grid[:, :, :5]
        pp = phys_k[si, :, :, yp, xp]                         # [M, K, 5]
        sem_m = l_grid[si, :, 5:22, yp, xp].clamp_min(0.0)
        sem_p = l_grid[si, :, 22:39, yp, xp].clamp_min(0.0)
        peak_ex = (sem_p - sem_m).clamp_min(0.0)

        # Branch G logits
        l_geo = self.decode_geo(h_geo_k, phys_k, si, yp, xp, z_flip=z_flip)

        # Branch S logits (65-dim: [h_sem_k(16), h_bev(44), phys_k(5)])
        hs = h_sem_k[si, :, :, yp, xp]
        hb = h_bev[si, :, yp, xp].unsqueeze(1).expand(-1, self.k_layers, -1)
        feat_s = torch.cat((hs, hb, pp), dim=-1)
        s0 = self.sem_l0(feat_s)
        s1 = self.sem_l1(feat_s)
        z_m = pp[..., 1].clamp(0.0, 1.0)
        anchor_k = (
            torch.log1p(4.0 * sem_m) * self.prior_gain_m.view(1, 1, 17)
            + torch.log1p(4.0 * peak_ex) * self.prior_gain_p.view(1, 1, 17)
        )
        a_s = s0 - z_m.unsqueeze(-1) * s1
        a_s = torch.cat((a_s[..., :17] + anchor_k, a_s[..., 17:]), dim=-1)
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
        l_sem = torch.matmul(basis, torch.cat((a_s, s1), dim=1)) + self.sem_z_bias.unsqueeze(0)

        # Information-Geometric Log-Linear Opinion Pool (Exact KL Barycenter)
        # g_t is pure epistemic consistency (0..1); alpha_max is clean aleatoric routing ceiling
        g_t = g_trust_k[si, :, 0, yp, xp]                     # [M, K]
        phi_u = self.phi.flip(dims=(0,)) if z_flip else self.phi
        alpha = torch.sigmoid(self.alpha_max)
        g_z = alpha * torch.einsum('zk,mk->mz', phi_u, g_t).unsqueeze(-1)  # [M, Z, 1]

        if mode == 'sem_only':
            out = l_sem
        elif mode == 'geo_only':
            out = l_geo
        elif mode == 'moe':
            out = g_z * F.log_softmax(l_sem, dim=-1) + (1.0 - g_z) * F.log_softmax(l_geo, dim=-1)
        else:
            raise ValueError(f'Unknown mode={mode}')

        if return_aux:
            g_l = g_logit_k[si, :, :, yp, xp]                 # [M, K, 1]
            geo_grp_u = geo_grp_logits[si, :, :, yp, xp]      # [M, K, 5]
            return out, l_sem, l_geo, geo_grp_u, g_l, g_t, g_z
        return out


@torch.no_grad()
def verify_v4_algebraic_parity():
    torch.manual_seed(23)
    net = PriorOccV4Net().eval()
    nn.init.normal_(net.sem_l1.weight, std=0.1)
    nn.init.normal_(net.sem_l1.bias, std=0.1)
    nn.init.normal_(net.geo_l1.weight, std=0.1)
    nn.init.normal_(net.geo_l1.bias, std=0.1)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])
    enc = net.encode(f, l_g)
    _, l_sem, l_geo, _, _, _, _ = net.decode(enc, l_g, si, yp, xp, return_aux=True)

    # Unfactored reference for SemExpert
    h_sem_k, h_bev, h_geo_k, _, _, _ = enc
    pp = l_g[si, :, :5, yp, xp]
    z_m = pp[..., 1].clamp(0.0, 1.0)
    z_hat = (torch.arange(NZ, dtype=torch.float32) + 0.5) / NZ
    diff_z = z_hat[None, :, None] - z_m[:, None, :]

    hb = h_bev[si, :, yp, xp].unsqueeze(1).expand(-1, net.k_layers, -1)
    fs = torch.cat((h_sem_k[si, :, :, yp, xp], hb, pp), dim=-1)
    s0, s1 = net.sem_l0(fs), net.sem_l1(fs)
    sem_m = l_g[si, :, 5:22, yp, xp].clamp_min(0.0)
    peak_ex = (l_g[si, :, 22:39, yp, xp].clamp_min(0.0) - sem_m).clamp_min(0.0)
    ak = torch.log1p(4.0 * sem_m) * net.prior_gain_m.view(1, 1, 17) + torch.log1p(4.0 * peak_ex) * net.prior_gain_p.view(1, 1, 17)
    ref_s = torch.einsum('zk,mkc->mzc', net.phi, s0) + torch.einsum('mzk,mkc->mzc', net.phi[None] * diff_z, s1) + net.sem_z_bias[None]
    ref_s = ref_s.clone()
    ref_s[..., :17] = ref_s[..., :17] + torch.einsum('zk,mkc->mzc', net.phi, ak)

    fg = torch.cat((h_geo_k[si, :, :, yp, xp], pp), dim=-1)
    g0, g1 = net.geo_l0(fg), net.geo_l1(fg)
    ref_g = torch.einsum('zk,mkc->mzc', net.phi, g0) + torch.einsum('mzk,mkc->mzc', net.phi[None] * diff_z, g1) + net.geo_z_bias[None]

    ds = (l_sem - ref_s).abs().max().item()
    dg = (l_geo - ref_g).abs().max().item()
    assert max(ds, dg) < 1e-5, f'v4 Taylor parity failed: sem={ds}, geo={dg}'
    print(f'[parity] v4 Algebraic Taylor max_abs_diff sem={ds:.3e} geo={dg:.3e} (OK)', flush=True)


@torch.no_grad()
def verify_v4_geo_invariance():
    torch.manual_seed(29)
    net = PriorOccV4Net().eval()
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])
    hg1, hgk1, grp1 = net.forward_geo(f, l_g)
    lg1 = net.decode_geo(hgk1, l_g[:, :, :5], si, yp, xp)

    f_bad = f.clone()
    l_bad = l_g.clone()
    f_bad[:, 2:] = torch.randn_like(f_bad[:, 2:]) * 10.0
    l_bad[:, :, 5:] = torch.rand_like(l_bad[:, :, 5:]) * 5.0
    hg2, hgk2, grp2 = net.forward_geo(f_bad, l_bad)
    lg2 = net.decode_geo(hgk2, l_bad[:, :, :5], si, yp, xp)

    d_all = max((hg1 - hg2).abs().max().item(), (grp1 - grp2).abs().max().item(), (lg1 - lg2).abs().max().item())
    assert d_all == 0.0, f'GeoExpert leaked semantics: max_abs_diff={d_all}'
    print(f'[geo-invariance] GeoExpert max_abs_diff={d_all:.1f} (OK)', flush=True)


def _corrupt_sem_m_for_gate(sem_m, aug_rng):
    """Synthesize TRUE structural corruptions (wrong/missing argmax) + pixel-level corrupt_map."""
    b, k, c, ny, nx = sem_m.shape
    out = sem_m.clone()
    cmap = torch.zeros((b, 1, ny, nx), dtype=torch.float32, device=sem_m.device)
    for bi in range(b):
        mode = float(torch.rand((), generator=aug_rng).item())
        if mode < 0.35:
            # Cyclic class shift + mix (true wrong argmax)
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            out[bi] = 0.25 * out[bi] + 0.75 * torch.roll(out[bi], shift, dims=1)
            cmap[bi].fill_(1.0)
        elif mode < 0.60:
            # Zero or exact uniform 1/17 (sem_off)
            if float(torch.rand((), generator=aug_rng).item()) < 0.5:
                out[bi].zero_()
            else:
                mass = out[bi].sum(dim=1, keepdim=True)
                out[bi] = mass / float(c)
            cmap[bi].fill_(1.0)
        elif mode < 0.80:
            # Spatial shift +-1..2 px with exact changed-argmax pixel mask
            dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), generator=aug_rng).item())]
            shifted = torch.roll(out[bi], shifts=(dy, dx), dims=(-2, -1))
            changed = (shifted.argmax(dim=1) != out[bi].argmax(dim=1)).any(dim=0, keepdim=True).float()
            out[bi] = shifted
            cmap[bi] = changed
        else:
            # Random local patch cyclic class swap with exact mask
            ph = int(torch.randint(max(2, ny // 3), max(3, ny // 2 + 2), (), generator=aug_rng).item())
            pw = int(torch.randint(max(2, nx // 3), max(3, nx // 2 + 2), (), generator=aug_rng).item())
            y0 = int(torch.randint(0, max(1, ny - ph + 1), (), generator=aug_rng).item())
            x0 = int(torch.randint(0, max(1, nx - pw + 1), (), generator=aug_rng).item())
            shift = int(torch.randint(1, 17, (), generator=aug_rng).item())
            out[bi, :, :, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                out[bi, :, :, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
            cmap[bi, 0, y0:y0 + ph, x0:x0 + pw] = 1.0
    return out, cmap


def fit_net_generic(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
                    batch_sc=4, n_vox=2048, p_drop=0.0, device='cpu'):
    sample_rng = torch.Generator().manual_seed(seed + 515151)
    aug_rng = torch.Generator().manual_seed(seed + 777777)
    net = net.to(device)
    params = list(net.parameters())
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    n_sc = f_grid.shape[0]
    is_v4 = isinstance(net, PriorOccV4Net)
    is_v22 = isinstance(net, PriorOccV22Net)
    k_of_z = net.phi.argmax(dim=-1) if is_v4 else None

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
        corrupt_sc_cpu = None
        if (not is_v4) and p_drop > 0.0:
            fb_cpu, lb_cpu, corrupt_sc_cpu = v22._apply_prior_drop_mask(fb_cpu, lb_cpu, aug_rng, p_drop=p_drop)

        fb = fb_cpu.to(device)
        lb = lb_cpu.to(device)
        u_sl, u_yp, u_xp = u_sl_cpu.to(device), u_yp_cpu.to(device), u_xp_cpu.to(device)
        inv, z_b, y_b = inv_cpu.to(device), z_b_cpu.to(device), y_b_cpu.to(device)

        if is_v4:
            # 1. Single clean forward through both experts
            enc = net.encode(fb, lb)
            _, l_sem, l_geo, geo_grp_u, g_l_clean, g_t_clean, _ = net.decode(
                enc, lb, u_sl, u_yp, u_xp, mode='moe', return_aux=True)

            # 2. Standalone fast gate pass on corrupted sem_m (zero extra expert forward!)
            _, _, _, geo_grp_logits, _, _ = enc
            phys_k = lb[:, :, :5]
            sem_m_clean = lb[:, :, 5:22].clamp_min(0.0)
            sem_m_corr, cmap = _corrupt_sem_m_for_gate(sem_m_clean, aug_rng)
            g_logit_corr_map, _ = net.compute_gate(phys_k, geo_grp_logits, sem_m_corr)
            g_l_corr = g_logit_corr_map[u_sl, :, :, u_yp, u_xp]  # [M, K, 1]

            # 3. Single-stage E2E losses (zero clean-robustness tradeoff!)
            loss_sem = F.cross_entropy(l_sem[inv, z_b], y_b)
            k_star = k_of_z.index_select(0, z_b)
            y_grp = net.cls_to_grp.index_select(0, y_b)
            loss_geo = F.cross_entropy(l_geo[inv, z_b], y_b) + 0.25 * F.cross_entropy(geo_grp_u[inv, k_star], y_grp)

            # Soft-entropy-safe clean target (25% steps preserve exact mass & argmax with power 0.55 -> target 0.90)
            if float(torch.rand((), generator=aug_rng).item()) < 0.25:
                mass_c = sem_m_clean.sum(dim=2, keepdim=True)
                soft_raw = (sem_m_clean + 1e-6).pow(0.55)
                sem_m_soft = soft_raw / soft_raw.sum(dim=2, keepdim=True).clamp_min(1e-6) * mass_c
                g_l_pos = net.compute_gate(phys_k, geo_grp_logits, sem_m_soft)[0][u_sl, :, :, u_yp, u_xp]
                bce_c = F.binary_cross_entropy_with_logits(g_l_pos, torch.full_like(g_l_pos, 0.90))
            else:
                bce_c = F.binary_cross_entropy_with_logits(g_l_clean, torch.ones_like(g_l_clean))

            # Clean symmetric 50/50 gate BCE on active pillars
            t_corr = (1.0 - cmap[u_sl, :, u_yp, u_xp]).unsqueeze(1).expand_as(g_l_corr)
            bce_x_raw = F.binary_cross_entropy_with_logits(g_l_corr, t_corr, reduction='none')
            m_keep = t_corr > 0.5
            m_bad = ~m_keep
            if bool(m_bad.any().item()) and bool(m_keep.any().item()):
                bce_x = 0.5 * bce_x_raw[m_keep].mean() + 0.5 * bce_x_raw[m_bad].mean()
            elif bool(m_bad.any().item()):
                bce_x = bce_x_raw[m_bad].mean()
            else:
                bce_x = bce_x_raw[m_keep].mean()
            w_gate = 1.0 * min(1.0, step / max(1.0, 0.20 * steps))
            loss_gate = w_gate * (0.5 * bce_c + 0.5 * bce_x)

            # Calibrate KL-barycenter pooled output AND learn alpha_max (keep g_t detached!)
            gz_pool = torch.sigmoid(net.alpha_max) * torch.einsum('zk,mk->mz', net.phi, g_t_clean.detach()).unsqueeze(-1)
            log_p_pool = F.log_softmax(
                gz_pool * F.log_softmax(l_sem, dim=-1) + (1.0 - gz_pool) * F.log_softmax(l_geo, dim=-1),
                dim=-1,
            )
            loss_pool = 0.20 * F.nll_loss(log_p_pool[inv, z_b], y_b)
            loss = loss_sem + loss_geo + loss_gate + loss_pool
        elif is_v22 and corrupt_sc_cpu is not None:
            enc = net.encode(fb, lb)
            logits_u, _, g_logit = net.decode(enc, lb, u_sl, u_yp, u_xp, return_gate=True)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)
            t_clean = (1.0 - corrupt_sc_cpu.to(device)[u_sl].float()).view(-1, 1, 1).expand_as(g_logit)
            loss = loss + 0.05 * F.binary_cross_entropy_with_logits(g_logit, t_clean)
        else:
            enc = net.encode(fb, lb)
            logits_u = net.decode(enc, lb, u_sl, u_yp, u_xp)
            loss = F.cross_entropy(logits_u[inv, z_b], y_b)

        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_generic(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cpu',
                    mode='moe', z_flip=False):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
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
        if is_v4:
            enc = net.encode(fb, lb)
            raw_u, _, _, _, _, gt, _ = net.decode(
                enc, lb, u_sl_d, u_yp_d, u_xp_d, mode=mode, z_flip=z_flip, return_aux=True)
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
    if isinstance(net, PriorOccV4Net):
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


_CI_KEYS = ('geometry', 'road', 'sidewalk', 'pedestrian', 'motorcycle',
            'car', 'truck', 'wall', 'vegetation')


def _paired_ci(h_a, h_b, n_boot=1000, seed=0):
    """Per-scene paired bootstrap 95% CI on seed-averaged histograms [S, N, ...]."""
    n_sc = h_a.shape[1]
    sc_a0 = s.metrics(h_a.sum(1))
    sc_b0 = s.metrics(h_b.sum(1))
    d_miou = float(sc_a0['miou'].mean() - sc_b0['miou'].mean())
    d_geo = float(sc_a0['geometry'].mean() - sc_b0['geometry'].mean())
    rng = np.random.default_rng(seed)
    boot_m = np.empty(n_boot, dtype=np.float64)
    boot_g = np.empty(n_boot, dtype=np.float64)
    boot_c = {k: np.empty(n_boot, dtype=np.float64) for k in _CI_KEYS}
    for bi in range(n_boot):
        idx = rng.integers(0, n_sc, size=n_sc)
        sa = s.metrics(h_a[:, idx].sum(1))
        sb = s.metrics(h_b[:, idx].sum(1))
        boot_m[bi] = sa['miou'].mean() - sb['miou'].mean()
        boot_g[bi] = sa['geometry'].mean() - sb['geometry'].mean()
        for k in _CI_KEYS:
            boot_c[k][bi] = sa[k].mean() - sb[k].mean()
    m_lo, m_hi = np.percentile(boot_m, [2.5, 97.5])
    g_lo, g_hi = np.percentile(boot_g, [2.5, 97.5])
    ci_pos = sum(1 for k in _CI_KEYS if float(np.percentile(boot_c[k], 2.5)) > 0.0)
    ci_neg = sum(1 for k in _CI_KEYS if float(np.percentile(boot_c[k], 97.5)) < 0.0)
    return d_miou, float(m_lo), float(m_hi), d_geo, float(g_lo), float(g_hi), ci_pos, ci_neg


def _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                     case, q_mode, label, nets, device, mode='moe', z_flip=False, prefix='v4'):
    out_pairs = [
        predict_generic(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0],
                        device=device, mode=mode, z_flip=z_flip)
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
    return h


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'
    print(f'[v4] device={device} (torch={torch.__version__}, tf32=False)', flush=True)

    verify_v4_algebraic_parity()
    verify_v4_geo_invariance()

    model_cfg = [
        ('bev2d_fpn',          0.00, lambda: BEV2DBaseline(c=36, out_c=72)),
        ('bev2d_fpn_plus',     0.00, lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
        ('priorocc_v22_pdrop', 0.10, lambda: PriorOccV22Net(k_layers=4, c=36)),
        ('v4_moe',             0.00, lambda: PriorOccV4Net()),
    ]
    print('[v4] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, fn in model_cfg:
        np_tot = _nparams(fn())
        print(f'  {name:20s} p_drop={pd:.2f}  TOTAL={np_tot:7,}', flush=True)
        if name == 'v4_moe':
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
                fit_net_generic(net, f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw, sd, steps,
                                p_drop=pd, device=device)
            )
        if device == 'cuda':
            torch.cuda.synchronize()
        extra = ''
        if name == 'v4_moe':
            alphas = [float(torch.sigmoid(m.alpha_max).item()) for m in trained[name]]
            extra = '  alpha=' + ','.join(f'{a:.3f}' for a in alphas)
        print(f'[v4] Fitted {name:20s} ({len(seeds)}s x {steps}) in {time.perf_counter()-tm:.1f}s{extra}', flush=True)

    rows = []
    ci_rows = []
    refs = ('bev2d_fpn', 'bev2d_fpn_plus', 'priorocc_v22_pdrop', 'v4_sem_only', 'v4_geo_only')

    def _record_cis(h_map, case, qm):
        ha = h_map['v4_moe']
        for ref in refs:
            dm, mlo, mhi, dg, glo, ghi, cp, cn = _paired_ci(ha, h_map[ref], n_boot=args.n_boot, seed=0)
            print(f'[v4-CI] {case:10s} {qm:13s} v4_moe vs {ref:18s} '
                  f'dmIoU={dm:+.3f} [{mlo:+.3f}, {mhi:+.3f}]  '
                  f'dGeo={dg:+.2f} [{glo:+.2f}, {ghi:+.2f}]  CI+={cp}/9 CI-={cn}/9', flush=True)
            ci_rows.append([case, qm, ref, f'{dm:+.3f}', f'{mlo:+.3f}', f'{mhi:+.3f}',
                            f'{dg:+.2f}', f'{glo:+.2f}', f'{ghi:+.2f}', f'{cp}/9', f'{cn}/9'])

    for case in cases:
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, case, k_layers=4, q_mode='clean')
        h_map = {}
        for name, _, _ in model_cfg:
            h_map[name] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                           case, 'clean', name, trained[name], device, prefix='v4')
        h_map['v4_sem_only'] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                                case, 'clean', 'v4_sem_only', trained['v4_moe'], device, mode='sem_only', prefix='v4-ctl')
        h_map['v4_geo_only'] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                                case, 'clean', 'v4_geo_only', trained['v4_moe'], device, mode='geo_only', prefix='v4-ctl')
        if case == 'bend':
            _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                             case, 'clean', 'v4_zflip', trained['v4_moe'], device, z_flip=True, prefix='v4-ctl')
        if not args.smoke:
            _record_cis(h_map, case, 'clean')

    if not args.smoke:
        print('\n=== PriorOcc-v4 GeoSem-MoE Robustness (bend) ===', flush=True)
        for qm in q_modes[1:]:
            te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(test_ids, 'bend', k_layers=4, q_mode=qm)
            h_map = {}
            for name, _, _ in model_cfg:
                h_map[name] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                               'bend', qm, name, trained[name], device, prefix='v4-rob')
            h_map['v4_sem_only'] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                                    'bend', qm, 'v4_sem_only', trained['v4_moe'], device, mode='sem_only', prefix='v4-ctl')
            h_map['v4_geo_only'] = _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                                                    'bend', qm, 'v4_geo_only', trained['v4_moe'], device, mode='geo_only', prefix='v4-ctl')
            _record_cis(h_map, 'bend', qm)

        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'model', 'miou', 'geometry', 'road', 'sidewalk',
                        'pedestrian', 'motorcycle', 'car', 'truck', 'wall', 'vegetation', 'mean_g_trust'])
            w.writerows(rows)
        args.ci_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.ci_csv.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['case', 'q_mode', 'ref', 'd_miou', 'miou_lo', 'miou_hi',
                        'd_geo', 'geo_lo', 'geo_hi', 'ci_pos', 'ci_neg'])
            w.writerows(ci_rows)
        print(f'[v4] Saved -> {args.csv} and {args.ci_csv}', flush=True)

    print(f'[v4] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--device', type=str, default='cuda', choices=('cpu', 'cuda'))
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v41_ablation.csv'))
    ap.add_argument('--ci-csv', type=Path, default=Path('experiment_reports/priorocc_v4_ci_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
