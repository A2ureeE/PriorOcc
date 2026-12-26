"""PriorOcc-v4 Production Module: GeoSem-MoE + SemanticDepthConditioner + K=4 Layered Lift.

Unified 3-question end-to-end architecture:
  - Q2a: `SemanticDepthConditioner` — confidence-gated pixel-wise spatial semantic FiLM
         + dynamic ray-elevation polynomial basis [1, v, v^2] residual depth table
         with training-time `PriorDrop` (zero-init exact Step-0 identity).
  - Q2b: `lift_layered_k4` / `compute_layered_k4_batch` — semantic-adaptive K=4 height
         allocation, Bayesian-shrunk continuous height moments [mass, z_mean, z_std,
         v_free, v_occ], and saturating peak-preserving pooling (`sem_p >= sem_m`).
  - Q3:  `PriorOccUniNet` (alias `PriorOccV4GeoSemMoE`) — Section 7.1 Single Unified Network:
         * Single-backbone Dual-Mode GroupNorm FPN (`g=1` clean + `g=0` pure-geo on ONE shared
           network) with ego-centric polar ray geometry `[x/r, y/r, r]` and visibility-gated
           top-down fusion (`phys_k`).
         * Lightweight semantic-free `GeoProbe` (`diff == 0.0` under arbitrary semantic corruption)
           + factorized `Scene x Local` active `PhysSemGate` (1x 2D, exact empty-air `g == g_scene`).
         * ONE Single Primary 3D Occ Decoder (full-rank per-Z + factorized 1D-Z continuous-physics
           vertical refinement).
         * Supports `mode='moe'` (default gated unified inference), `'g1'`/`'sem_only'`,
           `'g0'`/`'geo_only'` (exact `diff == 0.0` semantic invariance), `z_flip`, and optional
           zero-init warm-start residual `moe_blend` (Step-0 `max_abs_diff == 0.0`).
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


# Physical layer presets (centers & sigmas in meters)
LAYER_SPECS = {
    3: ((0.0, 1.2, 2.8), (0.40, 0.70, 1.10)),
    4: ((0.0, 0.7, 1.6, 3.0), (0.32, 0.48, 0.70, 1.10)),
    6: ((0.0, 0.5, 1.1, 1.8, 2.6, 3.8), (0.28, 0.36, 0.45, 0.55, 0.70, 0.95)),
}

# Semantic-adaptive vertical shifts (m) and sharpness per nuScenes 17 classes
_ADAPT_Z_SHIFT = (
    0.0, 0.0, -0.05, 0.0, 0.0, 0.0, -0.05, 0.0, -0.10,
    0.0, 0.0, -0.20, 0.0, -0.18, -0.15, 0.15, 0.10,
)
_ADAPT_Z_SHARP = (
    1.0, 1.1, 1.3, 0.9, 1.0, 0.9, 1.3, 1.3, 1.4,
    0.9, 0.9, 1.6, 1.2, 1.5, 1.3, 0.9, 0.9,
)

# 4 occupied physical structural super-groups + Free (4)
_STRUCT_GROUPS = (
    (11, 12, 13, 14),   # 0: Flat Ground (road, other_flat, sidewalk, terrain)
    (1, 2, 6, 7, 8),    # 1: Compact VRU / Small (barrier, bike, moto, ped, cone)
    (3, 4, 5, 9, 10),   # 2: Volumetric Vehicle (bus, car, construction, trailer, truck)
    (0, 15, 16),        # 3: Tall Vertical / Other (others, wall, vegetation)
)


def make_layered_phi(k_layers=4, nz=16, z_range=(-1.0, 5.4)):
    """Partition-of-unity vertical basis Phi[NZ, K]."""
    ctrs, sigs = LAYER_SPECS[k_layers]
    z0, z1 = z_range
    dz = (z1 - z0) / max(nz, 1)
    z_k = torch.tensor([z0 + (i + 0.5) * dz for i in range(nz)], dtype=torch.float32)
    ctr = torch.tensor(ctrs, dtype=torch.float32)[None, :]
    sig = torch.tensor(sigs, dtype=torch.float32)[None, :]
    return (-0.5 * ((z_k[:, None] - ctr) / sig).square()).softmax(dim=1)


def _scatter_max_2d(bev_idx, vals, n_bev):
    """Exact per-pillar max over [S, C] into [n_bev, C], safe for empty bev_idx."""
    out = vals.new_zeros((n_bev, vals.shape[1]))
    if bev_idx.numel() == 0:
        return out
    idx = bev_idx[:, None].expand(-1, vals.shape[1])
    if hasattr(out, 'scatter_reduce'):
        return out.scatter_reduce(0, idx, vals, reduce='amax', include_self=True)
    # Fallback for older PyTorch (e.g. 1.10) without Tensor.scatter_reduce
    out_np = out.clone()
    for col_start in range(0, vals.shape[1], 17):
        col_end = min(vals.shape[1], col_start + 17)
        sub_out = out_np[:, col_start:col_end]
        sub_val = vals[:, col_start:col_end]
        sub_idx = bev_idx[:, None].expand(-1, col_end - col_start)
        order = sub_val.argsort(dim=0)
        sorted_idx = sub_idx.gather(0, order)
        sorted_val = sub_val.gather(0, order)
        sub_out.scatter_(0, sorted_idx, sorted_val)
    return out_np


def lift_layered_k4(pts_live, hits, bev, ny, nx, prior_flat, pix,
                    z_range=(-1.0, 5.4), side_pack=None, k_layers=4, tau=0.05):
    """Native K-layer semantic-adaptive continuous-moment lifting with saturating peak pooling.

    Returns tensor `[1, K * 39, ny, nx]` where each layer holds:
      [0:5]   phys_k = [mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k]
      [5:22]  sem_m  = Bayesian-shrunk mass-normalized mean semantics
      [22:39] sem_p  = saturating peak-preserving max semantics (`hit_conf = hits / (hits + 0.02)`)
    """
    ctrs, sigs = LAYER_SPECS[k_layers]
    z0, z1 = z_range
    n_bev = ny * nx
    dev = hits.device
    ctr_t = torch.tensor(ctrs, device=dev, dtype=torch.float32)[None, :]
    sig_t = torch.tensor(sigs, device=dev, dtype=torch.float32)[None, :]
    dz_c = torch.tensor(_ADAPT_Z_SHIFT, device=dev, dtype=torch.float32)[None, :]
    sh_c = torch.tensor(_ADAPT_Z_SHARP, device=dev, dtype=torch.float32)[None, :]

    w_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    wz_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    wz2_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    sem_sum = torch.zeros((n_bev, k_layers * 17), device=dev, dtype=torch.float32)
    sem_max = torch.zeros((n_bev, k_layers * 17), device=dev, dtype=torch.float32)

    if bev.numel() > 0:
        bev_l = bev.long()
        z_h = pts_live[:, 2].float()
        z_norm = ((z_h - z0) / max(z1 - z0, 1e-6)).clamp(0.0, 1.0)
        q_h = prior_flat.float().index_select(0, pix.long())[:, :17].clamp_min(0.0)
        z_eff = z_h + (q_h * dz_c).sum(dim=1)
        sharp_eff = (q_h * sh_c).sum(dim=1).clamp(0.7, 1.8)
        basis_h = (-0.5 * (((z_eff[:, None] - ctr_t) / sig_t) * sharp_eff[:, None]).square()).softmax(dim=1)
        hf = hits.float().clamp_min(0.0)
        wb = hf[:, None] * basis_h
        w_acc.index_add_(0, bev_l, wb)
        wz_acc.index_add_(0, bev_l, wb * z_norm[:, None])
        wz2_acc.index_add_(0, bev_l, wb * z_norm.square()[:, None])
        wq = (wb[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
        sem_sum.index_add_(0, bev_l, wq)
        hit_conf = hf / (hf + 0.02)
        pk_vals = ((hit_conf[:, None] * basis_h)[:, :, None] * q_h[:, None, :]).reshape(-1, k_layers * 17)
        sem_max = _scatter_max_2d(bev_l, pk_vals, n_bev)

    vf_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    vo_acc = torch.zeros((n_bev, k_layers), device=dev, dtype=torch.float32)
    if side_pack is not None:
        pts_s, sw_s, bev_s = side_pack
        if bev_s.numel() > 0:
            bev_sl = bev_s.long()
            z_s = pts_s[:, 2].float()
            basis_s = (-0.5 * ((z_s[:, None] - ctr_t) / sig_t).square()).softmax(dim=1)
            sw = sw_s.float()
            vf_acc.index_add_(0, bev_sl, sw.clamp_min(0.0)[:, None] * basis_s)
            vo_acc.index_add_(0, bev_sl, (-sw).clamp_min(0.0)[:, None] * basis_s)

    w_tot = w_acc.sum(dim=1, keepdim=True) + tau
    denom_k = w_acc + tau
    mass_k = w_acc / w_tot
    conf_k = w_acc / denom_k
    z_mean_k = wz_acc / denom_k
    raw_var = (wz2_acc / denom_k - z_mean_k.square()).clamp_min(0.0)
    z_std_k = conf_k * raw_var.sqrt()
    v_free_k = torch.log1p(vf_acc * 2.0)
    v_occ_k = torch.log1p(vo_acc * 2.0)
    phys_k = torch.stack((mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k), dim=-1)
    sem_m = sem_sum.view(n_bev, k_layers, 17) / denom_k.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, k_layers, 17)
    packed = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(ny, nx, k_layers, 39)
    return packed.permute(2, 3, 0, 1).contiguous().view(1, k_layers * 39, ny, nx)


def compute_layered_k4_batch(pts_live, hits, bev, ny, nx, prior_flat, pix,
                             view, b, n, z_range=(-1.0, 5.4), side_pack=None,
                             k_layers=4, tau=0.05):
    """Batched wrapper matching `_compute_vertical_batch` conventions."""
    if b == 1:
        sp1 = None if side_pack is None else side_pack[:3]
        return lift_layered_k4(pts_live, hits, bev, ny, nx, prior_flat, pix,
                               z_range=z_range, side_pack=sp1, k_layers=k_layers, tau=tau)
    outs = []
    batch_id = view // n
    n_bev = ny * nx
    for bi in range(b):
        mask = batch_id == bi
        sp_bi = None
        if side_pack is not None:
            sm = (side_pack[3] // n) == bi
            sp_bi = (side_pack[0][sm], side_pack[1][sm], side_pack[2][sm] - bi * n_bev)
        if not mask.any():
            outs.append(lift_layered_k4(
                pts_live[:0], hits[:0], bev[:0], ny, nx, prior_flat, pix[:0],
                z_range=z_range, side_pack=sp_bi, k_layers=k_layers, tau=tau))
            continue
        bev_bi = bev[mask] - bi * n_bev
        outs.append(lift_layered_k4(
            pts_live[mask], hits[mask], bev_bi, ny, nx, prior_flat, pix[mask],
            z_range=z_range, side_pack=sp_bi, k_layers=k_layers, tau=tau))
    return torch.cat(outs, dim=0)


class SemanticDepthConditioner(nn.Module):
    """Q2 Upgrade: Confidence-gated spatial semantic FiLM + ray-elevation depth residual.

    Exact identity at Step-0 initialization (zero-init FiLM + zero-init elevation table).
    """

    def __init__(self, img_channels, sem_channels=17, depth_channels=88, prior_drop=0.15):
        super().__init__()
        self.img_channels = img_channels
        self.sem_channels = sem_channels
        self.depth_channels = depth_channels
        self.prior_drop = float(prior_drop)
        self.log_norm = math.log(max(sem_channels, 2))

        self.film = nn.Conv2d(sem_channels + 1, img_channels * 2, kernel_size=1, bias=True)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

        self.elev_table = nn.Parameter(torch.zeros(sem_channels, 3, depth_channels))

    def _conf(self, q):
        qf = q.float().clamp_min(1e-7)
        ent = -(qf * qf.log()).sum(dim=1, keepdim=True)
        return (1.0 - ent / self.log_norm).clamp(0.0, 1.0)

    def _apply_prior_drop(self, q):
        if (not self.training) or self.prior_drop <= 0.0:
            return q
        bn, c, h, w = q.shape
        drop_mask = torch.rand((bn,), device=q.device) < self.prior_drop
        if not bool(drop_mask.any().item()):
            return q
        q_out = q.clone()
        drop_idx = drop_mask.nonzero(as_tuple=False).squeeze(-1)
        for bi in drop_idx.tolist():
            if float(torch.rand((), device=q.device).item()) < 0.7:
                wm = torch.rand((1, h, w), device=q.device) < 0.35
                rc = torch.randint(0, c, (h, w), device=q.device)
                qr = F.one_hot(rc, c).permute(2, 0, 1).to(q.dtype) * 0.72 + (0.28 / c)
                q_out[bi] = torch.where(wm, qr, q_out[bi])
            else:
                q_out[bi].fill_(1.0 / c)
        return q_out

    def gate_features(self, img_feat, sem_logits):
        """Return `(gated_feat, q_used, c_sem)` with exact Step-0 identity."""
        q_used = self._apply_prior_drop(F.softmax(sem_logits.float(), dim=1))
        c_sem = self._conf(q_used)
        w_dtype = self.film.weight.dtype
        film_in = torch.cat((q_used, c_sem), dim=1).to(w_dtype)
        gamma, beta = self.film(film_in).chunk(2, dim=1)
        gated = img_feat.float() * (1.0 + c_sem * torch.tanh(gamma.float())) + c_sem * beta.float()
        return gated.to(img_feat.dtype), q_used, c_sem

    def modulate_depth(self, depth_logits, q_used, c_sem):
        """Add confidence-gated ray-elevation polynomial residual to depth logits."""
        h = depth_logits.shape[-2]
        vn = torch.linspace(-1.0, 1.0, h, device=depth_logits.device, dtype=torch.float32)
        v_basis = torch.stack((torch.ones_like(vn), vn, vn.square()), dim=1)  # [H, 3]
        res_chd = torch.einsum('ckd,hk->chd', self.elev_table.float(), v_basis)
        prior_res = torch.einsum('bchw,chd->bdhw', q_used.float() * c_sem.float(), res_chd)
        return (depth_logits.float() + prior_res).to(depth_logits.dtype)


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


class _UniResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), _gn(c), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), _gn(c),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class PriorOccUniNet(nn.Module):
    """Section 7.1 Single Unified Network (PriorOcc-v3.2): Dual-Mode GroupNorm FPN + 1D-Z + Scene×Local Gate.

    Accepts:
      - `layered_k4`: `[B, K*39, Y, X]` native K-layer lifted features
      - `base_bev`:   `[B, base_dim, Y, X]` shared BEV encoder features
      - `base_logits`: optional pretrained Occ logits `[B, X, Y, Z, C]` or `[B, Z, C, Y, X]`
    When `warm_start_residual=True` and `base_logits` is supplied, blends via zero-init
    `moe_blend` so Step-0 predictions equal `base_logits` with `max_abs_diff == 0.0`.
    """

    def __init__(self, base_dim=256, k_layers=4, c_gp=12, c=32, out_c=64,
                 nz=16, num_classes=18, z_range=(-1.0, 5.4),
                 gate_mode='scene_sharp', warm_start_residual=True):
        super().__init__()
        self.base_dim = base_dim
        self.k_layers = k_layers
        self.c_gp = c_gp
        self.c = c
        self.out_c = out_c
        self.nz = nz
        self.num_classes = num_classes
        self.gate_mode = gate_mode
        self.warm_start_residual = warm_start_residual
        self.log17 = math.log(17.0)

        p_grp = torch.zeros((17, 4), dtype=torch.float32)
        cls_to_grp = torch.full((num_classes,), 4, dtype=torch.long)
        for g_idx, cls_ids in enumerate(_STRUCT_GROUPS):
            for c_id in cls_ids:
                p_grp[c_id, g_idx] = 1.0
                cls_to_grp[c_id] = g_idx
        self.register_buffer('p_grp', p_grp, persistent=False)
        self.register_buffer('cls_to_grp', cls_to_grp, persistent=False)

        phi = make_layered_phi(k_layers=k_layers, nz=nz, z_range=z_range)
        z0, z1 = z_range
        dz = (z1 - z0) / max(nz, 1)
        z_hat = torch.tensor(
            [((z0 + (i + 0.5) * dz) - z0) / max(z1 - z0, 1e-6) for i in range(nz)],
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)

        # ---- 1. Lightweight Semantic-Free GeoProbe (diff == 0.0) ----
        geo_in = k_layers * 5 + 3  # phys_k(20) + polar_ray_coords(3) = 23 (100% semantic-free!)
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

        # ---- 2. Factorized Scene × Local Active PhysSemGate (1x 2D) ----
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

        # ---- 3. ONE Single Unified Dual-Mode GroupNorm FPN ----
        self.stem_geo = nn.Sequential(
            nn.Conv2d(geo_in, c, 1, bias=False), _gn(c),
        )
        self.stem_sem = nn.Sequential(
            nn.Conv2d(base_dim, c, 1, bias=False), _gn(c),
        )
        self.b1 = _UniResBlock(c)
        self.b2 = _UniResBlock(c)
        self.b3 = _UniResBlock(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)
        self.fuse = nn.Sequential(
            nn.Conv2d(c, out_c, 3, padding=1, bias=False), _gn(out_c), nn.SiLU(),
        )

        # ---- 4. ONE Single Primary 3D Occ Decoder (Full-Rank Per-Z + 1D-Z Continuous Physics) ----
        self.head = nn.Linear(out_c, nz * num_classes)
        self.z_proj = nn.Linear(out_c, nz * 8)
        self.z_conv = nn.Sequential(
            nn.Conv1d(8 + 6, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(16, num_classes, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.z_conv[-1].weight)
        nn.init.zeros_(self.z_conv[-1].bias)

        if warm_start_residual:
            self.moe_blend = nn.Parameter(torch.zeros(()))

    def _unpack_layered(self, layered_k4):
        b, c_tot, ny, nx = layered_k4.shape
        expected = self.k_layers * 39
        if c_tot != expected:
            raise ValueError(f'Expected layered_k4 with {expected} channels, got {c_tot}')
        l_grid = layered_k4.float().view(b, self.k_layers, 39, ny, nx)
        phys_k = l_grid[:, :, :5]
        sem_m = l_grid[:, :, 5:22].clamp_min(0.0)
        return phys_k, sem_m

    def forward_geo_probe(self, phys_k):
        """100% semantic-free GeoProbe (diff == 0.0 under any semantic corruption)."""
        b, k, _, ny, nx = phys_k.shape
        phys = phys_k.float().reshape(b, k * 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, phys.device, dtype=phys.dtype).expand(b, -1, -1, -1)
        x_g = torch.cat((phys, polar), dim=1)
        gs = self.geo_probe_stem(x_g)
        g1 = F.silu(gs + self.geo_probe_b1(gs))
        g2 = self.geo_probe_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        h_geo = g1 + F.interpolate(g2, size=(ny, nx), mode='bilinear', align_corners=False)
        geo_grp_logits = self.geo_grp_head(h_geo).view(b, k, 5, ny, nx)
        return x_g, phys, h_geo, geo_grp_logits

    def compute_gate(self, phys_k, geo_grp_logits, sem_m):
        """Factorized Scene × Local active consistency detector (exact empty-air g == g_scene)."""
        b, k, _, ny, nx = phys_k.shape
        q_geo_occ = F.softmax(geo_grp_logits.detach().float(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)

        w_k = phys_k[:, :, 0:1].float().clamp_min(0.0)
        sem_m_c = sem_m.float().clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)
        sem_mass_ratio = (sem_mass / (w_k + 0.05)).clamp(0.0, 2.0)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
        sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_prob, self.p_grp.float())
        sem_ent = -(sem_prob * sem_prob.clamp_min(1e-6).log()).sum(dim=2, keepdim=True) / self.log17

        geo_sem_dot = (q_geo_grp * sem_grp).sum(dim=2, keepdim=True)
        geo_sem_l1 = (q_geo_grp - sem_grp).abs().sum(dim=2, keepdim=True)
        geo_top1_in_sem = sem_grp.gather(2, q_geo_grp.argmax(dim=2, keepdim=True))
        sem_top1_in_geo = q_geo_grp.gather(2, sem_grp.argmax(dim=2, keepdim=True))
        diag_k = torch.cat(
            (sem_mass_ratio, sem_ent, geo_sem_dot, geo_sem_l1, geo_top1_in_sem, sem_top1_in_geo),
            dim=2,
        )

        w_pil = w_k.sum(dim=1)
        w_pil_safe = w_pil.clamp_min(1e-4)
        diag_pil = (diag_k * w_k).sum(dim=1) / w_pil_safe
        sem_pil_mass = sem_mass.sum(dim=1)

        dw_pil = diag_pil * w_pil
        w_sc_sum = w_pil.sum(dim=(2, 3))
        diag_scene = dw_pil.sum(dim=(2, 3)) / w_sc_sum.clamp_min(1e-4)
        sem_scene_ratio = (sem_pil_mass.sum(dim=(2, 3)) / (w_sc_sum + 1e-3)).clamp(0.0, 2.0)
        act_geom = (w_pil > 0.05).float()
        sem_cov = ((sem_pil_mass > 0.02) & (w_pil > 0.05)).float().sum(dim=(2, 3)) / act_geom.sum(dim=(2, 3)).clamp_min(1.0)
        scene_in = torch.cat((diag_scene, sem_scene_ratio, sem_cov), dim=1)
        g_scene_logit = self.scene_gate(scene_in)
        g_scene = torch.sigmoid(g_scene_logit).view(b, 1, 1, 1)

        # Fast eval path when gate_mode == 'scene_sharp' (exact 0.0 diff)
        if (not self.training) and self.gate_mode == 'scene_sharp':
            g_loc_logit = g_scene_logit.new_zeros((b, 1, ny, nx))
            g_trust = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1).expand(b, 1, ny, nx)
            return g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass

        nb3_den = F.avg_pool2d(w_pil, 3, stride=1, padding=1).clamp_min(1e-4)
        diag_nbhd3 = F.avg_pool2d(dw_pil, 3, stride=1, padding=1) / nb3_den
        nb7_den = F.avg_pool2d(w_pil, 7, stride=1, padding=3).clamp_min(1e-4)
        diag_nbhd7 = F.avg_pool2d(dw_pil, 7, stride=1, padding=3) / nb7_den
        sem_pil_ratio = (sem_pil_mass / (w_pil + 0.05)).clamp(0.0, 2.0)
        v_free_max = phys_k[:, :, 3:4].float().amax(dim=1)
        v_occ_max = phys_k[:, :, 4:5].float().amax(dim=1)
        phys_pil = torch.cat((w_pil, sem_pil_mass, sem_pil_ratio, v_free_max, v_occ_max), dim=1)

        loc_in = torch.cat((phys_pil, diag_pil, diag_nbhd3, diag_nbhd7), dim=1)
        g_loc_logit = self.local_gate(loc_in)
        act_w = ((w_pil + sem_pil_mass) / (w_pil + sem_pil_mass + 0.05)).clamp(0.0, 1.0)
        g_local = 1.0 - act_w * (1.0 - torch.sigmoid(g_loc_logit))

        if self.gate_mode == 'sharp':
            g_trust = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1) * g_local
        elif self.gate_mode == 'scene_sharp':
            g_trust = torch.sigmoid(3.0 * g_scene_logit).view(b, 1, 1, 1).expand(b, 1, ny, nx)
        elif self.gate_mode == 'scene_snap':
            g_s_raw = torch.sigmoid(g_scene_logit).view(b, 1, 1, 1)
            g_trust = ((g_s_raw - 0.25) / 0.55).clamp(0.0, 1.0) * g_local
        else:
            g_trust = g_scene * g_local
        return g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil_mass

    def _encode_decode_mode(self, x_g, phys, phys_k, base_bev, g_use, z_flip=False):
        b, _, ny, nx = phys.shape
        g_term = self.stem_geo(x_g)
        if isinstance(g_use, float) and g_use == 0.0:
            s0 = F.silu(g_term)
        else:
            s0 = F.silu(g_term + g_use * self.stem_sem(base_bev.float()))

        p1 = self.b1(s0)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True))
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True))
        vg2_m = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1_m = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2_m * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1_m * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        h_bev = self.fuse(u1)  # [B, out_c, Y, X]

        # Single primary 3D Occ decoder: full-rank per-Z + factorized 1D-Z continuous physics
        hb = h_bev.permute(0, 2, 3, 1)  # [B, Y, X, out_c]
        out = self.head(hb).view(b, ny, nx, self.nz, self.num_classes)
        if z_flip:
            out = out.flip(dims=(3,))
        phi_u = self.phi.flip(dims=(0,)) if z_flip else self.phi
        zh_u = self.z_hat.flip(dims=(0,)) if z_flip else self.z_hat
        pp = phys_k.float().permute(0, 3, 4, 1, 2)  # [B, Y, X, K, 5]
        pz = torch.einsum('zk,byxkd->byxzd', phi_u.float(), pp)  # [B, Y, X, Z, 5]
        dz_rel = zh_u.float().view(1, 1, 1, self.nz, 1) - pz[..., 1:2]
        zf = self.z_proj(hb).view(b, ny, nx, self.nz, 8)
        z_in = torch.cat((zf, pz, dz_rel), dim=-1).reshape(b * ny * nx, self.nz, 14).transpose(1, 2)
        z_res = self.z_conv(z_in).transpose(1, 2).view(b, ny, nx, self.nz, self.num_classes)
        return (out + z_res).permute(0, 2, 1, 3, 4)  # [B, X, Y, Z, C]

    def forward(self, layered_k4, base_bev, base_logits=None, *, mode='moe',
                z_flip=False, return_aux=False):
        out_dtype = base_logits.dtype if base_logits is not None else base_bev.dtype
        with torch.autocast(device_type=layered_k4.device.type, enabled=False):
            phys_k, sem_m = self._unpack_layered(layered_k4)
            x_g, phys, _, geo_grp_logits = self.forward_geo_probe(phys_k)
            g_scene_logit, g_loc_logit, g_trust, w_pil, sem_pil = self.compute_gate(
                phys_k, geo_grp_logits, sem_m)

            if mode in ('g1', 'sem_only'):
                g_use = 1.0
            elif mode in ('g0', 'geo_only'):
                g_use = 0.0
            elif mode == 'moe':
                g_use = g_trust
            else:
                raise ValueError(f'Unknown PriorOccUniNet mode={mode}')

            pred_xy = self._encode_decode_mode(x_g, phys, phys_k, base_bev, g_use, z_flip=z_flip)
            l_sem = None
            l_geo = None
            if return_aux:
                l_sem = self._encode_decode_mode(x_g, phys, phys_k, base_bev, 1.0, z_flip=z_flip)
                l_geo = self._encode_decode_mode(x_g, phys, phys_k, base_bev, 0.0, z_flip=z_flip)

            if base_logits is not None and self.warm_start_residual:
                if base_logits.shape == pred_xy.shape:
                    out = base_logits.float() + torch.tanh(self.moe_blend.float()) * pred_xy
                else:
                    out = base_logits.float() + torch.tanh(self.moe_blend.float()) * pred_xy.permute(0, 3, 4, 2, 1)
            else:
                out = pred_xy

        out = out.to(out_dtype)
        if not return_aux:
            return out
        aux = dict(
            l_sem=l_sem,                       # [B, X, Y, Z, C] (g=1.0 clean pass)
            l_geo=l_geo,                       # [B, X, Y, Z, C] (g=0.0 pure-geo pass)
            geo_grp_logits=geo_grp_logits,     # [B, K, 5, Y, X]
            g_scene_logit=g_scene_logit,       # [B, 1]
            g_loc_logit=g_loc_logit,           # [B, 1, Y, X]
            g_trust=g_trust,                   # [B, 1, Y, X]
            w_pil=w_pil,                       # [B, 1, Y, X]
            sem_pil=sem_pil,                   # [B, 1, Y, X]
            phys_k=phys_k,                     # [B, K, 5, Y, X]
            sem_m=sem_m,                       # [B, K, 17, Y, X]
        )
        return out, aux

    def compute_aux_losses(self, aux, labels, mask, step_ratio=1.0,
                           w_sem=0.5, w_geo=0.45, w_gate_max=0.5):
        """Dual-mode self-supervised single-stage E2E losses (zero extra annotations)."""
        valid = mask.bool()
        if not bool(valid.any().item()):
            z = aux['l_sem'].sum() * 0.0
            return dict(loss_v4_sem=z, loss_v4_geo=z, loss_v4_gate=z)

        with torch.autocast(device_type=labels.device.type, enabled=False):
            y_v = labels[valid].long()
            loss_sem = F.cross_entropy(aux['l_sem'].float()[valid], y_v)
            loss_geo_occ = F.cross_entropy(aux['l_geo'].float()[valid], y_v)

            grp_logits = aux['geo_grp_logits'].float().permute(0, 4, 3, 1, 2)  # [B, X, Y, K, 5]
            k_of_z = self.phi.argmax(dim=-1)
            idx_xy = valid.nonzero(as_tuple=False)  # [N, 4] = (b, x, y, z)
            k_star = k_of_z.index_select(0, idx_xy[:, 3])
            grp_v = grp_logits[idx_xy[:, 0], idx_xy[:, 1], idx_xy[:, 2], k_star]
            y_grp = self.cls_to_grp.index_select(0, y_v)
            loss_geo = loss_geo_occ + 0.25 * F.cross_entropy(grp_v, y_grp)

            phys_k = aux['phys_k'].float()
            sem_m = aux['sem_m'].float()
            geo_grp = aux['geo_grp_logits'].float()
            gs_c = aux['g_scene_logit'].float()
            gl_c = aux['g_loc_logit'].float()
            act_pil = (aux['w_pil'].float() > 0.05) | (aux['sem_pil'].float() > 0.02)

            b, _, c, ny, nx = sem_m.shape
            sem_corr = sem_m.clone()
            cmap = torch.zeros((b, 1, ny, nx), dtype=torch.float32, device=sem_m.device)
            is_global = torch.zeros((b, 1), dtype=torch.float32, device=sem_m.device)
            for bi in range(b):
                r = float(torch.rand((), device=sem_m.device).item())
                if r < 0.35:
                    shift = int(torch.randint(1, c, (), device=sem_m.device).item())
                    sem_corr[bi] = 0.25 * sem_corr[bi] + 0.75 * torch.roll(sem_corr[bi], shift, dims=1)
                    cmap[bi].fill_(1.0)
                    is_global[bi] = 1.0
                elif r < 0.60:
                    if float(torch.rand((), device=sem_m.device).item()) < 0.5:
                        sem_corr[bi].zero_()
                    else:
                        sem_corr[bi] = sem_corr[bi].sum(dim=1, keepdim=True) / float(c)
                    cmap[bi].fill_(1.0)
                    is_global[bi] = 1.0
                elif r < 0.80:
                    dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), device=sem_m.device).item())]
                    dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), device=sem_m.device).item())]
                    shifted = torch.roll(sem_corr[bi], shifts=(dy, dx), dims=(-2, -1))
                    cmap[bi] = (shifted.argmax(dim=1) != sem_corr[bi].argmax(dim=1)).any(dim=0, keepdim=True).float()
                    sem_corr[bi] = shifted
                else:
                    ph = max(2, ny // 3)
                    pw = max(2, nx // 3)
                    y0 = int(torch.randint(0, max(1, ny - ph + 1), (), device=sem_m.device).item())
                    x0 = int(torch.randint(0, max(1, nx - pw + 1), (), device=sem_m.device).item())
                    shift = int(torch.randint(1, c, (), device=sem_m.device).item())
                    sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                        sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw], shift, dims=1)
                    cmap[bi, 0, y0:y0 + ph, x0:x0 + pw] = 1.0

            gs_x, gl_x, _, _, _ = self.compute_gate(phys_k, geo_grp, sem_corr)
            if float(torch.rand((), device=sem_m.device).item()) < 0.25:
                mass_c = sem_m.sum(dim=2, keepdim=True)
                soft_raw = (sem_m + 1e-6).pow(0.55)
                sem_soft = soft_raw / soft_raw.sum(dim=2, keepdim=True).clamp_min(1e-6) * mass_c
                gs_p, gl_p, _, _, _ = self.compute_gate(phys_k, geo_grp, sem_soft)
                bce_sc_c = F.binary_cross_entropy_with_logits(gs_p, torch.full_like(gs_p, 0.92))
                bce_loc_c = _balanced_bce(gl_p, torch.full_like(gl_p, 0.92), act_pil)
            else:
                bce_sc_c = F.binary_cross_entropy_with_logits(gs_c, torch.ones_like(gs_c))
                bce_loc_c = _balanced_bce(gl_c, torch.ones_like(gl_c), act_pil)

            t_sc_x = torch.where(is_global > 0.5, torch.zeros_like(gs_x), torch.full_like(gs_x, 0.95))
            bce_sc_x = _balanced_bce(gs_x, t_sc_x, torch.ones_like(gs_x, dtype=torch.bool))
            bce_loc_x = _balanced_bce(gl_x, 1.0 - cmap, act_pil)
            ramp = min(1.0, max(0.0, float(step_ratio)))
            loss_gate = (0.35 * (bce_sc_c + bce_sc_x) + 0.15 * (bce_loc_c + bce_loc_x)) * ramp

        return dict(
            loss_v4_sem=w_sem * loss_sem,
            loss_v4_geo=w_geo * loss_geo,
            loss_v4_gate=w_gate_max * loss_gate,
        )


# Backward-compatible alias for detector & config imports
PriorOccV4GeoSemMoE = PriorOccUniNet
