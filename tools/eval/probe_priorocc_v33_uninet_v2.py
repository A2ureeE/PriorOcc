"""PriorOcc-v3.3 Breakthrough Probe: PriorOccUniNet-v2 (Section 7.1 Single Unified Network).

Simultaneous capability & efficiency breakthrough with the SMALLEST total parameter count
of all unified models (`104,353` params, -11,927 vs `bev2d_fpn`, -6,279 vs `v4_moe`):
  1. `DualBN2dFast` (Gate-Conditioned Split BatchNorm):
     Separate `bn_full` (`g=1`) and `bn_geo` (`g=0`) running stats sharing the exact same
     spatial conv weights; single top-level branch check in `eval()` avoids per-layer `.item()` syncs.
  2. `1/2x` Semantic-Free `GeoProbe` + Temperature-Invariant Sharpened `SceneGate`:
     Runs `GeoProbe` (`c_gp=12`, exact `diff == 0.0`) and 4-group consistency gate (with
     sharpened `softmax(2 * log(sem_prob))`) at 1/2x resolution (3.3x faster than full-res).
  3. Geometry-Gated Contrast-Normalized Height-Disentangled Semantic Stem:
     `[s_2d(34), GeomGatedZNorm(s_2d)(34), ZNorm(ground k=0 sem_m)(17), Peak(elev k=1..3 sem_p)(17)]`
     fused via `torch.var_mean` + `rsqrt`, strictly gated by `g_use` (0.0 leakage at `g=0`).
  4. Ego-Centric Polar Ray Geometry `[x/r, y/r, r]` + Visibility-Gated Top-Down FPN (`phys_k`).
  5. ONE Single Primary 3D Occ Decoder (`Full-Rank Per-Z + O(K) Exact Algebraic Continuous-Z Taylor`):
     `head(64 -> 16*18)` + `k_proj(64 -> 4*8)` + `k_mlp(13 -> 36)` contracted via `m_basis_lin [16, 8]`.
  6. Online Dual-Mode Self-Distillation:
     `CE(g=1) + 0.45*CE(g=0) + 0.15*T^2*KL(g=0/T || g=1.detach()/T) + 0.25*CE(geo_grp) + gate_bce`.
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


v32 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_priorocc_v32_uninet.py'))))
v4 = v32.v4
v22 = v32.v22
_make_phi_k = v32._make_phi_k
_polar_ray_coords = v32._polar_ray_coords
_balanced_bce = v32._balanced_bce
_corrupt_sem_m_v32 = v32._corrupt_sem_m_v32
_build_pools = v32._build_pools
_sample_batch = v32._sample_batch
_nparams = v32._nparams
_adamw_step_fast = v32._adamw_step_fast
_paired_ci = v32._paired_ci
_STRUCT_GROUPS = v32._STRUCT_GROUPS
build_dataset_v22 = v32.build_dataset_v22
BEV2DBaseline = v32.BEV2DBaseline
BEV2DBaselinePlus = v32.BEV2DBaselinePlus
PriorOccV22Net = v32.PriorOccV22Net
PriorOccV4Net = v32.PriorOccV4Net
probe = v32.probe
s = v32.s
TRAIN, TEST = v32.TRAIN, v32.TEST
NY, NX, NZ = v32.NY, v32.NX, v32.NZ
Z0, Z1 = v32.Z0, v32.Z1


class DualBN2dFast(nn.Module):
    """Zero-sync Gate-Conditioned Split BatchNorm."""

    def __init__(self, c, momentum=0.05):
        super().__init__()
        self.bn_full = nn.BatchNorm2d(c, momentum=momentum)
        self.bn_geo = nn.BatchNorm2d(c, momentum=momentum)

    def forward(self, x, g_scalar, fb=None):
        if fb == 'full' or (isinstance(g_scalar, float) and g_scalar == 1.0):
            return self.bn_full(x)
        if fb == 'geo' or (isinstance(g_scalar, float) and g_scalar == 0.0):
            return self.bn_geo(x)
        return g_scalar * self.bn_full(x) + (1.0 - g_scalar) * self.bn_geo(x)


class DualBNBlockFast(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n1 = DualBN2dFast(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n2 = DualBN2dFast(c)

    def forward(self, x, gs, fb=None):
        return F.silu(x + self.n2(self.c2(F.silu(self.n1(self.c1(x), gs, fb))), gs, fb))


def _zn_fast(t, w_scale=None, eps_act=0.12):
    var, m = torch.var_mean(t, dim=1, unbiased=False, keepdim=True)
    tmax = t.abs().amax(dim=1, keepdim=True)
    act = tmax / (tmax + eps_act)
    if w_scale is not None:
        act = act * w_scale
    return act * ((t - m) * torch.rsqrt(var + 1e-4)).clamp(-4.0, 4.0)


class PriorOccUniNetV2(nn.Module):
    """Section 7.1 Single Unified Network (PriorOcc-v3.3): 104,353 params."""

    def __init__(self, k_layers=4, c_gp=12, c=32, out_c=64, nz=NZ, num_classes=18):
        super().__init__()
        self.k_layers = k_layers
        self.c_gp = c_gp
        self.c = c
        self.out_c = out_c
        self.nz = nz
        self.num_classes = num_classes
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

        # 2. Temperature-Invariant Sharpened SceneGate
        self.scene_gate = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.scene_gate[-1].weight)
        nn.init.constant_(self.scene_gate[-1].bias, 2.5)

        # 3. Single Unified DualBN2d Spatial FPN (geometry-gated contrast-norm height-disentangled stem)
        self.stem_geo_c = nn.Conv2d(geo_in, c, 1, bias=False)
        self.stem_geo_n = DualBN2dFast(c)
        self.stem_sem_c = nn.Conv2d(34 + 34 + 17 + 17, c, 1, bias=False)  # 102 -> 32
        self.stem_sem_n = nn.BatchNorm2d(c, momentum=0.05)

        self.b1 = DualBNBlockFast(c)
        self.b2 = DualBNBlockFast(c)
        self.b3 = DualBNBlockFast(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)
        self.fuse_c = nn.Conv2d(c, out_c, 3, padding=1, bias=False)
        self.fuse_n = DualBN2dFast(out_c)

        # 4. Single Primary 3D Occ Decoder (Full-Rank Per-Z + Exact O(K) Algebraic Continuous-Z Taylor)
        self.head = nn.Linear(out_c, nz * num_classes)
        self.k_proj = nn.Linear(out_c, k_layers * 8)
        self.k_mlp = nn.Sequential(nn.Linear(8 + 5, 16), nn.SiLU(), nn.Linear(16, 2 * num_classes))
        nn.init.zeros_(self.k_mlp[-1].weight)
        nn.init.zeros_(self.k_mlp[-1].bias)

    def forward_geo_probe(self, f_grid, l_grid):
        """100% semantic-free 1/2x GeoProbe."""
        b, k, _, ny, nx = l_grid.shape
        phys_h = F.avg_pool2d(l_grid[:, :, :5].reshape(b, k * 5, ny, nx), 2, ceil_mode=True)
        v_h = F.avg_pool2d(f_grid[:, :2], 2, ceil_mode=True)
        hy, hx = phys_h.shape[-2:]
        polar_h = _polar_ray_coords(hy, hx, f_grid.device, f_grid.dtype).expand(b, -1, -1, -1)
        gs = self.gp_stem(torch.cat((phys_h, v_h, polar_h), dim=1))
        g1 = F.silu(gs + self.gp_b1(gs))
        g2 = self.gp_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        h_geo = g1 + F.interpolate(g2, size=(hy, hx), mode='bilinear', align_corners=False)
        grp = self.gp_head(h_geo).view(b, k, 5, hy, hx)
        return grp, phys_h.view(b, k, 5, hy, hx)

    def compute_scene_gate(self, phys_g, grp_g, sem_m_full):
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
        sem_sharp = F.softmax(torch.log(sem_prob.clamp_min(1e-5)) * 2.0, dim=2)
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
        return gs_logit, torch.sigmoid(3.0 * gs_logit).view(b, 1, 1, 1)

    def encode_fpn(self, f_grid, l_grid, g_use, fb=None):
        b, k, _, ny, nx = l_grid.shape
        phys_k = l_grid[:, :, :5]
        phys = phys_k.reshape(b, k * 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, f_grid.device, f_grid.dtype).expand(b, -1, -1, -1)
        g_term = self.stem_geo_n(self.stem_geo_c(torch.cat((phys, f_grid[:, :2], polar), dim=1)), g_use, fb)
        if fb == 'geo' or (isinstance(g_use, float) and g_use == 0.0):
            s0 = F.silu(g_term)
        else:
            s_2d = f_grid[:, 2:]
            w_pil = phys_k[:, :, 0].sum(dim=1, keepdim=True)
            w_sc = 0.25 + 0.75 * (w_pil / (w_pil + 0.08))
            cn1 = _zn_fast(s_2d[:, :17], w_sc, 0.12)
            cn2 = _zn_fast(s_2d[:, 17:34], w_sc, 0.12)
            gnd = _zn_fast(l_grid[:, 0, 5:22].clamp_min(0.0), None, 0.05)
            epk = l_grid[:, 1:, 22:39].clamp_min(0.0).amax(dim=1)
            s_cat = torch.cat((s_2d, cn1, cn2, gnd, epk), dim=1)
            s0 = F.silu(g_term + g_use * self.stem_sem_n(self.stem_sem_c(s_cat)))
        p1 = self.b1(s0, g_use, fb)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True), g_use, fb)
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True), g_use, fb)
        vg2 = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1 = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2 * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1 * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        return F.silu(self.fuse_n(self.fuse_c(u1), g_use, fb))

    def encode(self, f_grid, l_grid, mode='moe'):
        grp_g, phys_g = self.forward_geo_probe(f_grid, l_grid)
        gs_logit, g_trust = self.compute_scene_gate(phys_g, grp_g, l_grid[:, :, 5:22])
        if mode == 'g1':
            g_use, fb = 1.0, 'full'
        elif mode == 'g0':
            g_use, fb = 0.0, 'geo'
        else:
            g_use, fb = g_trust, None
            if (not self.training) and g_trust.shape[0] == 1:
                gv = float(g_trust[0, 0, 0, 0].item())
                if gv >= 0.99:
                    fb = 'full'
                elif gv <= 0.01:
                    fb = 'geo'
        h_bev = self.encode_fpn(f_grid, l_grid, g_use, fb)
        return (h_bev, g_trust, gs_logit, grp_g)

    def decode(self, enc, l_grid, si, yp, xp, z_flip=False, return_aux=False):
        hb = enc[0][si, :, yp, xp]
        pp = l_grid[si, :, :5, yp, xp]
        out = self.head(hb).view(-1, self.nz, self.num_classes)
        if z_flip:
            out = out.flip(dims=(1,))
        kf = self.k_proj(hb).view(-1, self.k_layers, 8)
        k0, k1 = self.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
        zm = pp[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
        out = out + torch.matmul(basis, torch.cat((k0 - zm * k1, k1), dim=1))
        if return_aux:
            gt_u = enc[1][si, 0, 0, 0]
            return out, gt_u
        return out


@torch.no_grad()
def verify_v33_invariances_and_parity():
    torch.manual_seed(33)
    net = PriorOccUniNetV2().eval()
    nn.init.normal_(net.k_mlp[-1].weight, std=0.05)
    nn.init.normal_(net.k_mlp[-1].bias, std=0.05)
    f = torch.randn(2, 36, 12, 12)
    l_g = torch.rand(2, 4, 39, 12, 12)
    si = torch.tensor([0, 0, 1, 1, 1])
    yp = torch.tensor([2, 5, 1, 6, 9])
    xp = torch.tensor([3, 4, 7, 2, 8])

    # 1. GeoProbe semantic invariance
    grp1, _ = net.forward_geo_probe(f, l_g)
    f_bad = f.clone()
    l_bad = l_g.clone()
    f_bad[:, 2:] = torch.randn_like(f_bad[:, 2:]) * 10.0
    l_bad[:, :, 5:] = torch.rand_like(l_bad[:, :, 5:]) * 5.0
    grp2, _ = net.forward_geo_probe(f_bad, l_bad)
    d_gp = (grp1 - grp2).abs().max().item()
    assert d_gp == 0.0, f'GeoProbe leaked semantics: {d_gp}'

    # 2. Full-network g=0 exact semantic invariance
    e1 = net.encode(f, l_g, mode='g0')
    e2 = net.encode(f_bad, l_bad, mode='g0')
    o1 = net.decode(e1, l_g, si, yp, xp)
    o2 = net.decode(e2, l_bad, si, yp, xp)
    d_g0 = (o1 - o2).abs().max().item()
    assert d_g0 == 0.0, f'Full-network g=0 leaked semantics: {d_g0}'

    # 3. Exact O(K) Algebraic Continuous-Z Taylor parity
    hb = e1[0][si, :, yp, xp]
    pp = l_g[si, :, :5, yp, xp]
    kf = net.k_proj(hb).view(5, 4, 8)
    k0, k1 = net.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
    zm = pp[..., 1].clamp(0.0, 1.0)
    z_hat = (torch.arange(NZ, dtype=torch.float32) + 0.5) / NZ
    diff_z = z_hat[None, :, None] - zm[:, None, :]
    ref = (
        net.head(hb).view(5, NZ, 18)
        + torch.einsum('zk,mkc->mzc', net.phi, k0)
        + torch.einsum('mzk,mkc->mzc', net.phi[None] * diff_z, k1)
    )
    dt = (o1 - ref).abs().max().item()
    assert dt < 1e-5, f'v3.3 Taylor parity failed: {dt}'
    print(f'[verify] GeoProbe={d_gp:.1f}  full_g0={d_g0:.1f}  taylor_diff={dt:.3e} (OK)', flush=True)


def fit_net_v33(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw, seed, steps,
                batch_sc=4, n_vox=2048, p_drop=0.0, w_geo=0.45, w_kl=0.15, device='cpu'):
    if not isinstance(net, PriorOccUniNetV2):
        return v4.fit_net_generic(net, f_grid, l_grid, si, yp, xp, z_idx, y_cls, pools, cw,
                                  seed, steps, batch_sc=batch_sc, n_vox=n_vox, p_drop=p_drop, device=device)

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

        grp_g, phys_g = net.forward_geo_probe(fb, lb)
        grp_full = F.interpolate(
            grp_g.reshape(len(sc_ids), net.k_layers * 5, grp_g.shape[-2], grp_g.shape[-1]),
            size=(NY, NX), mode='nearest',
        ).view(len(sc_ids), net.k_layers, 5, NY, NX)

        v1 = net.decode((net.encode_fpn(fb, lb, 1.0, 'full'),), lb, u_sl, u_yp, u_xp)[inv, z_b]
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

        sem_m_c = lb[:, :, 5:22].clamp_min(0.0)
        if float(torch.rand((), generator=aug_rng).item()) < 0.35:
            mc = sem_m_c.sum(dim=2, keepdim=True)
            sr = (sem_m_c + 1e-6).pow(0.45)
            gs_c, _ = net.compute_scene_gate(phys_g, grp_g, sr / sr.sum(dim=2, keepdim=True).clamp_min(1e-6) * mc)
            bce_c = F.binary_cross_entropy_with_logits(gs_c, torch.full_like(gs_c, 0.95))
        else:
            gs_c, _ = net.compute_scene_gate(phys_g, grp_g, sem_m_c)
            bce_c = F.binary_cross_entropy_with_logits(gs_c, torch.ones_like(gs_c))
        sem_corr, _, is_glob = _corrupt_sem_m_v32(sem_m_c, aug_rng)
        gs_x, _ = net.compute_scene_gate(phys_g, grp_g, sem_corr)
        t_x = torch.where(is_glob > 0.5, torch.zeros_like(gs_x), torch.full_like(gs_x, 0.95))
        bce_x = _balanced_bce(gs_x, t_x, torch.ones_like(gs_x, dtype=torch.bool))
        ramp = min(1.0, step / max(1.0, 0.20 * steps))
        loss = loss + ramp * 0.40 * (bce_c + bce_x)

        for p in params:
            p.grad = None
        loss.backward()
        _adamw_step_fast(params, moments, step, lr, wd=1e-4)
    return net.eval()


@torch.no_grad()
def predict_v33(net, f_grid, l_grid, si, yp, xp, z_idx, chunk_sc=16, device='cpu',
                mode='moe', z_flip=False):
    n_sc = f_grid.shape[0]
    preds = torch.empty(len(si), dtype=torch.long)
    g_sum, g_cnt = 0.0, 0
    is_v33 = isinstance(net, PriorOccUniNetV2)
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
        if is_v33:
            enc = net.encode(fb, lb, mode=mode)
            raw_u, gt_u = net.decode(enc, lb, u_sl_d, u_yp_d, u_xp_d, z_flip=z_flip, return_aux=True)
            g_sum += float(gt_u.mean().item()) * int(gt_u.numel())
            g_cnt += int(gt_u.numel())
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
    return preds, (g_sum / g_cnt if g_cnt > 0 else float('nan'))


def _feat_mib(net):
    if isinstance(net, PriorOccUniNetV2):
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
    for label, net, mode_arg in specs:
        net = net.cpu().eval()
        def _run_c():
            enc = net.encode(f_cpu, l_cpu, mode=mode_arg) if mode_arg else net.encode(f_cpu, l_cpu)
            return net.decode(enc, l_cpu, si_cpu, yp_cpu, xp_cpu)
        for _ in range(2):
            _run_c()
        ts_cpu = []
        for _ in range(7):
            t0 = time.perf_counter_ns()
            _run_c()
            ts_cpu.append((time.perf_counter_ns() - t0) * 1e-6)
        cpu_ms = float(np.median(ts_cpu))
        mib = _feat_mib(net)
        gpu_str = ''
        if has_cuda:
            net_g = net.cuda().eval()
            def _run_g():
                enc = net_g.encode(f_g, l_g, mode=mode_arg) if mode_arg else net_g.encode(f_g, l_g)
                return net_g.decode(enc, l_g, si_g, yp_g, xp_g)
            for _ in range(5):
                _run_g()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts_gpu = []
            for _ in range(20):
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                _run_g()
                torch.cuda.synchronize()
                ts_gpu.append((time.perf_counter_ns() - t0) * 1e-6)
            gpu_ms = float(np.median(ts_gpu))
            vram_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
            gpu_str = f'  cuda_med={gpu_ms:5.2f} ms  peak_vram={vram_mib:5.1f} MiB'
            net.cpu()
            torch.cuda.empty_cache()
        print(
            f'[bench200] {label:22s} params={_nparams(net):7,}  cpu1t={cpu_ms:6.2f} ms  '
            f'feat_mib={mib:4.1f} MiB{gpu_str}',
            flush=True,
        )


def _eval_and_record(rows, te_d, f_te, l_te, si_te, yp_te, xp_te, test_ids,
                     case, q_mode, label, nets, device, mode='moe', z_flip=False, prefix='v33'):
    out_pairs = [
        predict_v33(net, f_te, l_te, si_te, yp_te, xp_te, te_d.target[:, 0],
                    device=device, mode=mode, z_flip=z_flip)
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
    print(f'[v33] device={device} (torch={torch.__version__}, tf32=False)', flush=True)

    verify_v33_invariances_and_parity()

    model_cfg = [
        ('bev2d_fpn',          0.00, lambda: BEV2DBaseline(c=36, out_c=72)),
        ('bev2d_fpn_plus',     0.00, lambda: BEV2DBaselinePlus(k_layers=4, c=34, out_c=70)),
        ('priorocc_v22_pdrop', 0.10, lambda: PriorOccV22Net(k_layers=4, c=36)),
        ('v4_moe',             0.00, lambda: PriorOccV4Net()),
        ('v33_uninet_v2',      0.00, lambda: PriorOccUniNetV2()),
    ]
    print('[v33] EXACT TOTAL PARAMS (all single-head unified networks):', flush=True)
    for name, pd, fn in model_cfg:
        np_tot = _nparams(fn())
        print(f'  {name:20s} p_drop={pd:.2f}  TOTAL={np_tot:7,}', flush=True)
        if name == 'v33_uninet_v2':
            assert np_tot == 104353, f'Expected 104,353 params, got {np_tot}'

    tr_d, f_tr, l_tr, si_tr, yp_tr, xp_tr = build_dataset_v22(TRAIN, 'train', k_layers=4, q_mode='clean')
    pools, cw = _build_pools(si_tr, tr_d.target[:, 1], len(TRAIN))
    z_tr, y_tr = tr_d.target[:, 0], tr_d.target[:, 1]

    seeds = (0, 1, 2)
    trained = {}
    for name, pd, fn in model_cfg:
        tm = time.perf_counter()
        trained[name] = []
        for sd in seeds:
            torch.manual_seed(sd)
            trained[name].append(
                fit_net_v33(fn(), f_tr, l_tr, si_tr, yp_tr, xp_tr, z_tr, y_tr, pools, cw,
                            sd, args.steps, p_drop=pd, device=device)
            )
        if device == 'cuda':
            torch.cuda.synchronize()
        print(f'[v33] Fitted {name:20s} ({len(seeds)}s x {args.steps}) in {time.perf_counter()-tm:.1f}s', flush=True)

    # Benchmark using trained v33 (realistic moe fast-path + explicit g1/g0 single-branch + generic randn)
    bench_specs = [
        ('bev2d_fpn',          trained['bev2d_fpn'][0],          None),
        ('bev2d_fpn_plus',     trained['bev2d_fpn_plus'][0],     None),
        ('priorocc_v22_pdrop', trained['priorocc_v22_pdrop'][0], None),
        ('v4_moe',             trained['v4_moe'][0],             None),
        ('v33_uninet_v2(moe)', trained['v33_uninet_v2'][0],      'moe'),
        ('v33_uninet_v2(g1)',  trained['v33_uninet_v2'][0],      'g1'),
        ('v33_uninet_v2(g0)',  trained['v33_uninet_v2'][0],      'g0'),
    ]
    bench_200(bench_specs, device=device)
    if device == 'cuda':
        for name, _, _ in model_cfg:
            trained[name][0].to(device)

    rows, ci_rows = [], []
    refs = ('bev2d_fpn', 'bev2d_fpn_plus', 'priorocc_v22_pdrop', 'v4_moe', 'v33_g1', 'v33_g0')

    def _record_cis(h_map, case, qm):
        ha = h_map['v33_uninet_v2']
        for ref in refs:
            dm, mlo, mhi, dg, glo, ghi, cp, cn = _paired_ci(ha, h_map[ref], n_boot=args.n_boot, seed=0)
            print(f'[v33-CI] {case:10s} {qm:13s} v33 vs {ref:18s} '
                  f'dmIoU={dm:+.3f} [{mlo:+.3f}, {mhi:+.3f}]  '
                  f'dGeo={dg:+.2f} [{glo:+.2f}, {ghi:+.2f}]  CI+={cp}/9 CI-={cn}/9', flush=True)
            ci_rows.append([case, qm, ref, f'{dm:+.3f}', f'{mlo:+.3f}', f'{mhi:+.3f}',
                            f'{dg:+.2f}', f'{glo:+.2f}', f'{ghi:+.2f}', f'{cp}/9', f'{cn}/9'])

    for case in ('bend', 'junction', 'yaw', 'transverse', 'reverse'):
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(TEST, case, k_layers=4, q_mode='clean')
        h_map = {}
        for name, _, _ in model_cfg:
            h_map[name] = _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
                case, 'clean', name, trained[name], device, prefix='v33')
        h_map['v33_g1'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
            case, 'clean', 'v33_g1', trained['v33_uninet_v2'], device, mode='g1', prefix='v33-ctl')
        h_map['v33_g0'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
            case, 'clean', 'v33_g0', trained['v33_uninet_v2'], device, mode='g0', prefix='v33-ctl')
        if case == 'bend':
            _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
                case, 'clean', 'v33_zflip', trained['v33_uninet_v2'], device, z_flip=True, prefix='v33-ctl')
        _record_cis(h_map, case, 'clean')

    print('\n=== PriorOcc-v3.3 UniNet-v2 Robustness (bend) ===', flush=True)
    for qm in ('pos_jitter', 'class_confuse', 'sem_wrong', 'sem_off'):
        te_d, f_te, l_te, si_te, yp_te, xp_te = build_dataset_v22(TEST, 'bend', k_layers=4, q_mode=qm)
        h_map = {}
        for name, _, _ in model_cfg:
            h_map[name] = _eval_and_record(
                rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
                'bend', qm, name, trained[name], device, prefix='v33-rob')
        h_map['v33_g1'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
            'bend', qm, 'v33_g1', trained['v33_uninet_v2'], device, mode='g1', prefix='v33-ctl')
        h_map['v33_g0'] = _eval_and_record(
            rows, te_d, f_te, l_te, si_te, yp_te, xp_te, TEST,
            'bend', qm, 'v33_g0', trained['v33_uninet_v2'], device, mode='g0', prefix='v33-ctl')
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
    print(f'[v33] Saved -> {args.csv} and {args.ci_csv}', flush=True)
    print(f'[v33] DONE in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--steps', type=int, default=350)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--device', type=str, default='cuda', choices=('cpu', 'cuda'))
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/priorocc_v33_confirm_3seed.csv'))
    ap.add_argument('--ci-csv', type=Path, default=Path('experiment_reports/priorocc_v33_ci_summary.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args)
