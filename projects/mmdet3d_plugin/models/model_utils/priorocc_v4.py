"""PriorOcc-v4 Production Module: GeoSem-MoE + SemanticDepthConditioner + K=4 Layered Lift.

Unified 3-question end-to-end architecture:
  - Q2a: `SemanticDepthConditioner` — confidence-gated pixel-wise spatial semantic FiLM
         + dynamic ray-elevation polynomial basis [1, v, v^2] residual depth table
         with training-time `PriorDrop` (zero-init exact Step-0 identity).
  - Q2b: `lift_layered_k4` / `compute_layered_k4_batch` — semantic-adaptive K=4 height
         allocation, Bayesian-shrunk continuous height moments [mass, z_mean, z_std,
         v_free, v_occ], and saturating peak-preserving pooling (`sem_p >= sem_m`).
  - Q3:  `PriorOccV4GeoSemMoE` — Information-Geometric Dual-Expert Stratified Network:
         * `GeoExpert` (100% semantic-free, `diff == 0.0` under arbitrary semantic corruption)
         * `PhysSemGate` (non-circular 4-group structural consistency detector: local + 3x3
           neighborhood + active-pillar-weighted scene diagnostics, zero extra annotations)
         * `SemExpert` (clean-trained multi-scale 2D FPN + stratified-Z refinement + 65-dim
           algebraic continuous-Z Taylor readout + mean/peak prior anchor)
         * Exact KL-barycenter log-linear opinion pool with learnable clean aleatoric ceiling
           `alpha_max` and zero-init warm-start residual `moe_blend`.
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


class PriorOccV4GeoSemMoE(nn.Module):
    """Information-Geometric Dual-Expert Stratified Network (GeoSem-MoE) for PriorOcc-v4.

    Accepts:
      - `layered_k4`: `[B, K*39, Y, X]` native K-layer lifted features
      - `base_bev`:   `[B, base_dim, Y, X]` shared BEV encoder features
      - `base_logits`: optional pretrained Occ logits `[B, X, Y, Z, C]` or `[B, Z, C, Y, X]`
    When `warm_start_residual=True` and `base_logits` is supplied, blends via zero-init
    `moe_blend` so Step-0 predictions equal `base_logits` with `max_abs_diff == 0.0`.
    """

    def __init__(self, base_dim=256, k_layers=4, c_geo=20, c_gz=12, c_bev=36, bev_out=44,
                 c_z=16, nz=16, num_classes=18, z_range=(-1.0, 5.4),
                 warm_start_residual=True):
        super().__init__()
        self.base_dim = base_dim
        self.k_layers = k_layers
        self.c_geo = c_geo
        self.c_gz = c_gz
        self.c_bev = c_bev
        self.bev_out = bev_out
        self.c_z = c_z
        self.nz = nz
        self.num_classes = num_classes
        self.warm_start_residual = warm_start_residual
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

        phi = make_layered_phi(k_layers=k_layers, nz=nz, z_range=z_range)
        z0, z1 = z_range
        dz = (z1 - z0) / max(nz, 1)
        z_hat = torch.tensor(
            [((z0 + (i + 0.5) * dz) - z0) / max(z1 - z0, 1e-6) for i in range(nz)],
            dtype=torch.float32,
        ).clamp(0.0, 1.0)
        m_basis_lin = torch.cat((phi, z_hat[:, None] * phi), dim=1)  # [Z, 2K]
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('m_basis_lin', m_basis_lin, persistent=False)

        # ---- Branch G: GeoExpert (100% semantic-free multi-scale 3D geometry expert) ----
        self.geo_stem = nn.Sequential(
            nn.Conv2d(k_layers * 5, c_geo, 1, bias=False),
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

        # ---- Branch S: SemExpert (clean-trained 2D FPN + stratified-Z refinement) ----
        self.bev_stem = nn.Sequential(
            nn.Conv2d(base_dim, c_bev, 1, bias=False),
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
        sem_p = l_grid[:, :, 22:39].clamp_min(0.0)
        peak_ex = (sem_p - sem_m).clamp_min(0.0)
        return phys_k, sem_m, peak_ex

    def forward_geo(self, phys_k):
        """100% semantic-free multi-scale geometry encoder."""
        b, k, _, ny, nx = phys_k.shape
        gs = self.geo_stem(phys_k.reshape(b, k * 5, ny, nx))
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

    def compute_gate(self, phys_k, geo_grp_logits, sem_m):
        """Non-circular 4-group consistency detector (standalone for fast clean+corrupt training)."""
        b, k, _, ny, nx = phys_k.shape
        q_geo_occ = F.softmax(geo_grp_logits.detach().float(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)
        sem_m_c = sem_m.float().clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
        sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_prob, self.p_grp.float())
        sem_ent = -(sem_prob * sem_prob.clamp_min(1e-6).log()).sum(dim=2, keepdim=True) / self.log17
        geo_sem_dot = (q_geo_grp * sem_grp).sum(dim=2, keepdim=True)
        geo_sem_l1 = (q_geo_grp - sem_grp).abs().sum(dim=2, keepdim=True)
        geo_top1_in_sem = sem_grp.gather(2, q_geo_grp.argmax(dim=2, keepdim=True))
        sem_top1_in_geo = q_geo_grp.gather(2, sem_grp.argmax(dim=2, keepdim=True))
        diag_loc = torch.cat(
            (sem_mass, sem_ent, geo_sem_dot, geo_sem_l1, geo_top1_in_sem, sem_top1_in_geo),
            dim=2,
        )
        diag_nbhd = F.avg_pool2d(diag_loc.reshape(b * k, 6, ny, nx), 3, stride=1, padding=1).view(b, k, 6, ny, nx)
        w_act = phys_k[:, :, 0:1].float().clamp_min(1e-3)
        diag_scene = (diag_loc * w_act).sum(dim=(3, 4), keepdim=True) / w_act.sum(dim=(3, 4), keepdim=True)
        diag_scene = diag_scene.expand_as(diag_loc)
        gate_in = torch.cat((phys_k.float(), diag_loc, diag_nbhd, diag_scene), dim=2).reshape(b * k, 23, ny, nx)
        g_logit_k = self.phys_gate(gate_in).view(b, k, 1, ny, nx)
        return g_logit_k, torch.sigmoid(g_logit_k)

    def _algebraic_taylor(self, feat, z_m, l0_head, l1_head, z_bias, anchor_k=None, z_flip=False):
        # feat: [B, Y, X, K, D], z_m: [B, Y, X, K]
        l0 = l0_head(feat)
        l1 = l1_head(feat)
        a_term = l0 - z_m.unsqueeze(-1) * l1
        if anchor_k is not None:
            a_term = torch.cat((a_term[..., :17] + anchor_k, a_term[..., 17:]), dim=-1)
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin  # [Z, 2K]
        ab = torch.cat((a_term, l1), dim=3)  # [B, Y, X, 2K, C]
        out = torch.einsum('zk,byxkc->byxzc', basis.float(), ab.float()) + z_bias.float().view(1, 1, 1, self.nz, self.num_classes)
        return out  # [B, Y, X, Z, C]

    def forward(self, layered_k4, base_bev, base_logits=None, *, mode='moe',
                z_flip=False, return_aux=False):
        out_dtype = base_logits.dtype if base_logits is not None else base_bev.dtype
        # Compute in FP32 for rock-solid AMP safety
        with torch.autocast(device_type=layered_k4.device.type, enabled=False):
            phys_k, sem_m, peak_ex = self._unpack_layered(layered_k4)
            b, k, _, ny, nx = phys_k.shape
            h_geo, h_geo_k, geo_grp_logits = self.forward_geo(phys_k)
            g_logit_k, g_trust_k = self.compute_gate(phys_k, geo_grp_logits, sem_m)

            bs = self.bev_stem(base_bev.float())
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

            # Reshape to [B, Y, X, K, ...] for algebraic continuous-Z Taylor readout
            pp = phys_k.permute(0, 3, 4, 1, 2)
            z_m = pp[..., 1].clamp(0.0, 1.0)
            feat_g = torch.cat((h_geo_k.permute(0, 3, 4, 1, 2), pp), dim=-1)
            l_geo = self._algebraic_taylor(feat_g, z_m, self.geo_l0, self.geo_l1, self.geo_z_bias, z_flip=z_flip)

            hb = h_bev.permute(0, 2, 3, 1).unsqueeze(3).expand(-1, -1, -1, k, -1)
            feat_s = torch.cat((h_sem_k.permute(0, 3, 4, 1, 2), hb, pp), dim=-1)
            sm_p = sem_m.permute(0, 3, 4, 1, 2)
            pe_p = peak_ex.permute(0, 3, 4, 1, 2)
            anchor_k = (
                torch.log1p(4.0 * sm_p) * self.prior_gain_m.float().view(1, 1, 1, 1, 17)
                + torch.log1p(4.0 * pe_p) * self.prior_gain_p.float().view(1, 1, 1, 1, 17)
            )
            l_sem = self._algebraic_taylor(feat_s, z_m, self.sem_l0, self.sem_l1, self.sem_z_bias,
                                           anchor_k=anchor_k, z_flip=z_flip)

            # Exact KL-barycenter log-linear opinion pool
            phi_u = self.phi.flip(dims=(0,)) if z_flip else self.phi
            g_t = g_trust_k[:, :, 0]  # [B, K, Y, X]
            alpha = torch.sigmoid(self.alpha_max.float())
            g_z = (alpha * torch.einsum('zk,bkyx->byxz', phi_u.float(), g_t)).unsqueeze(-1)  # [B, Y, X, Z, 1]

            if mode == 'sem_only':
                moe = l_sem
            elif mode == 'geo_only':
                moe = l_geo
            elif mode == 'moe':
                moe = g_z * F.log_softmax(l_sem, dim=-1) + (1.0 - g_z) * F.log_softmax(l_geo, dim=-1)
            else:
                raise ValueError(f'Unknown PriorOccV4 mode={mode}')

            # Match Occ3D [B, X, Y, Z, C] layout when base_logits is supplied
            moe_xy = moe.permute(0, 2, 1, 3, 4)  # [B, X, Y, Z, C]
            if base_logits is not None and self.warm_start_residual:
                if base_logits.shape == moe_xy.shape:
                    out = base_logits.float() + torch.tanh(self.moe_blend.float()) * moe_xy
                else:
                    out = base_logits.float() + torch.tanh(self.moe_blend.float()) * moe_xy.permute(0, 3, 4, 2, 1)
            else:
                out = moe_xy

        out = out.to(out_dtype)
        if not return_aux:
            return out
        aux = dict(
            l_sem=l_sem.permute(0, 2, 1, 3, 4),        # [B, X, Y, Z, C]
            l_geo=l_geo.permute(0, 2, 1, 3, 4),        # [B, X, Y, Z, C]
            geo_grp_logits=geo_grp_logits,             # [B, K, 5, Y, X]
            g_logit_k=g_logit_k,                       # [B, K, 1, Y, X]
            g_trust_k=g_trust_k,                       # [B, K, 1, Y, X]
            phys_k=phys_k,                             # [B, K, 5, Y, X]
            sem_m=sem_m,                               # [B, K, 17, Y, X]
        )
        return out, aux

    def compute_aux_losses(self, aux, labels, mask, step_ratio=1.0,
                           w_sem=0.5, w_geo=0.5, w_gate_max=0.5, w_pool=0.1):
        """Self-supervised single-stage E2E auxiliary losses (zero extra annotations)."""
        valid = mask.bool()
        if not bool(valid.any().item()):
            z = aux['l_sem'].sum() * 0.0
            return dict(loss_v4_sem=z, loss_v4_geo=z, loss_v4_gate=z, loss_v4_pool=z)

        with torch.autocast(device_type=labels.device.type, enabled=False):
            y_v = labels[valid].long()
            l_sem_v = aux['l_sem'].float()[valid]
            l_geo_v = aux['l_geo'].float()[valid]
            loss_sem = F.cross_entropy(l_sem_v, y_v)
            loss_geo_occ = F.cross_entropy(l_geo_v, y_v)

            # Pure-Geo structural super-group auxiliary loss
            grp_logits = aux['geo_grp_logits'].float().permute(0, 4, 3, 1, 2)  # [B, X, Y, K, 5]
            k_of_z = self.phi.argmax(dim=-1)  # [Z]
            idx_xy = valid.nonzero(as_tuple=False)  # [N, 4] = (b, x, y, z)
            k_star = k_of_z.index_select(0, idx_xy[:, 3])
            grp_v = grp_logits[idx_xy[:, 0], idx_xy[:, 1], idx_xy[:, 2], k_star]
            y_grp = self.cls_to_grp.index_select(0, y_v)
            loss_geo = loss_geo_occ + 0.25 * F.cross_entropy(grp_v, y_grp)

            # Self-supervised 4-group PhysSemGate BCE (clean + soft-safe vs synthetic corruption)
            phys_k = aux['phys_k'].float()
            sem_m = aux['sem_m'].float()
            geo_grp = aux['geo_grp_logits'].float()
            g_l_clean = aux['g_logit_k'].float()

            b, k, c, ny, nx = sem_m.shape
            sem_corr = sem_m.clone()
            cmap = torch.zeros((b, 1, ny, nx), dtype=torch.float32, device=sem_m.device)
            for bi in range(b):
                r = float(torch.rand((), device=sem_m.device).item())
                if r < 0.35:
                    shift = int(torch.randint(1, c, (), device=sem_m.device).item())
                    sem_corr[bi] = 0.25 * sem_corr[bi] + 0.75 * torch.roll(sem_corr[bi], shift, dims=1)
                    cmap[bi].fill_(1.0)
                elif r < 0.60:
                    if float(torch.rand((), device=sem_m.device).item()) < 0.5:
                        sem_corr[bi].zero_()
                    else:
                        sem_corr[bi] = sem_corr[bi].sum(dim=1, keepdim=True) / float(c)
                    cmap[bi].fill_(1.0)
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

            g_l_corr, _ = self.compute_gate(phys_k, geo_grp, sem_corr)
            active = phys_k[:, :, 0:1] > 1e-4
            if not bool(active.any().item()):
                active = torch.ones_like(g_l_clean, dtype=torch.bool)
            if float(torch.rand((), device=sem_m.device).item()) < 0.25:
                mass_c = sem_m.sum(dim=2, keepdim=True)
                soft_raw = (sem_m + 1e-6).pow(0.55)
                sem_soft = soft_raw / soft_raw.sum(dim=2, keepdim=True).clamp_min(1e-6) * mass_c
                g_pos, _ = self.compute_gate(phys_k, geo_grp, sem_soft)
                bce_c = F.binary_cross_entropy_with_logits(g_pos[active], torch.full_like(g_pos[active], 0.90))
            else:
                bce_c = F.binary_cross_entropy_with_logits(g_l_clean[active], torch.ones_like(g_l_clean[active]))

            t_corr = (1.0 - cmap).unsqueeze(1).expand_as(g_l_corr)[active]
            bce_x_raw = F.binary_cross_entropy_with_logits(g_l_corr[active], t_corr, reduction='none')
            m_keep = t_corr > 0.5
            m_bad = ~m_keep
            if bool(m_bad.any().item()) and bool(m_keep.any().item()):
                bce_x = 0.5 * bce_x_raw[m_keep].mean() + 0.5 * bce_x_raw[m_bad].mean()
            elif bool(m_bad.any().item()):
                bce_x = bce_x_raw[m_bad].mean()
            else:
                bce_x = bce_x_raw[m_keep].mean()
            ramp = min(1.0, max(0.0, float(step_ratio)))
            loss_gate = (0.5 * bce_c + 0.5 * bce_x) * ramp

            # Calibrate KL-barycenter pooled output and alpha_max (keep gate detached)
            g_t = aux['g_trust_k'][:, :, 0].detach().float()
            alpha = torch.sigmoid(self.alpha_max.float())
            g_z = (alpha * torch.einsum('zk,bkyx->bxyz', self.phi.float(), g_t)).unsqueeze(-1)[valid]
            log_p_pool = F.log_softmax(
                g_z * F.log_softmax(l_sem_v, dim=-1) + (1.0 - g_z) * F.log_softmax(l_geo_v, dim=-1),
                dim=-1,
            )
            loss_pool = F.nll_loss(log_p_pool, y_v)

        return dict(
            loss_v4_sem=w_sem * loss_sem,
            loss_v4_geo=w_geo * loss_geo,
            loss_v4_gate=w_gate_max * loss_gate,
            loss_v4_pool=w_pool * loss_pool,
        )
