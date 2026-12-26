"""PriorOcc-v4 Production Module: GeoSem-MoE + SemanticDepthConditioner + K=4 Layered Lift.

Unified 3-question end-to-end architecture:
  - Q2a: `SemanticDepthConditioner` — confidence-gated pixel-wise spatial semantic FiLM
         + dynamic ray-elevation polynomial basis [1, v, v^2] residual depth table
         with training-time `PriorDrop` (zero-init exact Step-0 identity).
  - Q2b: `lift_layered_k4` / `compute_layered_k4_batch` — semantic-adaptive K=4 height
         allocation, Bayesian-shrunk continuous height moments [mass, z_mean, z_std,
         v_free, v_occ], and saturating peak-preserving pooling (`sem_p >= sem_m`).
  - Q3:  `PriorOccUniNet` (alias `PriorOccV4GeoSemMoE`) — Section 7.1 Single Unified Network (v3.3):
         * `DualBN2dFast` (gate-conditioned split BatchNorm sharing one set of conv weights;
           single top-level eval branch check avoids per-layer `.item()` GPU syncs).
         * Fast `1/2x` semantic-free `GeoProbe` (`diff == 0.0` under arbitrary semantic corruption)
           + temperature-invariant sharpened `SceneGate` (`softmax(2 * log(sem_prob))`).
         * Height-disentangled semantic stem: `[base_bev, ZNorm(ground k=0 sem_m), Peak(elev k=1..3 sem_p)]`,
           strictly gated by `g_use` (`0.0` leakage at `g=0`).
         * Ego-centric polar ray geometry `[x/r, y/r, r]` + visibility-gated top-down FPN (`phys_k`).
         * ONE Single Primary 3D Occ Decoder (full-rank per-Z + exact O(K) algebraic continuous-Z
           Taylor residual).
         * Online dual-mode self-distillation (`CE(g=1) + w_geo*CE(g=0) + w_kl*T^2*KL(g=0||g=1.detach())`).
         * Supports `mode='moe'`, `'g1'`/`'sem_only'`, `'g0'`/`'geo_only'` (`diff == 0.0`), `z_flip`,
           and optional zero-init warm-start residual `moe_blend` (Step-0 `max_abs_diff == 0.0`).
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
                    z_range=(-1.0, 5.4), side_pack=None, k_layers=4, tau=0.05,
                    rank_live=None, tilt_flat=None):
    """Native K-layer semantic-adaptive continuous-moment lifting with saturating peak pooling.

    When both `rank_live` (`[S]`) and `tilt_flat` (`[BN*H*W, 17]`) are supplied, lifts the
    coupled conditional semantics `q_h * (1 + rank * tilt)` (non-negative clamped) so
    foreground/background ownership is preserved across depth layers.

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
        if rank_live is not None and tilt_flat is not None:
            t_h = tilt_flat.float().index_select(0, pix.long())[:, :17]
            q_h = (q_h * (1.0 + rank_live.float()[:, None] * t_h)).clamp_min(0.0)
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
    z_std_k = conf_k * (raw_var + 1e-6).sqrt()
    v_free_k = torch.log1p(vf_acc * 2.0)
    v_occ_k = torch.log1p(vo_acc * 2.0)
    phys_k = torch.stack((mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k), dim=-1)
    sem_m = sem_sum.view(n_bev, k_layers, 17) / denom_k.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, k_layers, 17)
    packed = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(ny, nx, k_layers, 39)
    return packed.permute(2, 3, 0, 1).contiguous().view(1, k_layers * 39, ny, nx)


def compute_layered_k4_batch(pts_live, hits, bev, ny, nx, prior_flat, pix,
                             view, b, n, z_range=(-1.0, 5.4), side_pack=None,
                             k_layers=4, tau=0.05, rank_live=None, tilt_flat=None):
    """Batched wrapper matching `_compute_vertical_batch` conventions."""
    if b == 1:
        sp1 = None if side_pack is None else side_pack[:3]
        return lift_layered_k4(pts_live, hits, bev, ny, nx, prior_flat, pix,
                               z_range=z_range, side_pack=sp1, k_layers=k_layers, tau=tau,
                               rank_live=rank_live, tilt_flat=tilt_flat)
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
                z_range=z_range, side_pack=sp_bi, k_layers=k_layers, tau=tau,
                rank_live=None if rank_live is None else rank_live[:0],
                tilt_flat=tilt_flat))
            continue
        bev_bi = bev[mask] - bi * n_bev
        rk_bi = None if rank_live is None else rank_live[mask]
        outs.append(lift_layered_k4(
            pts_live[mask], hits[mask], bev_bi, ny, nx, prior_flat, pix[mask],
            z_range=z_range, side_pack=sp_bi, k_layers=k_layers, tau=tau,
            rank_live=rk_bi, tilt_flat=tilt_flat))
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


class FactoredJointLifter(SemanticDepthConditioner):
    """PriorOcc-v5 (E+F): Unified O(R*(D+C)) Semantic-Depth Joint Distribution Lifter.

    Extends `SemanticDepthConditioner` with rank-R factored depth-conditional class attribution:
        q(c | d) = softmax_c(log q(c) + j_scale * <u(x, d), v(x, q, c)>)
    Evaluated ONLY on surviving live nucleus bins via `compute_live_joint_q(...)` (zero
    `[BN, D, C, H, W]` dense volume). Exact Step-0 identity (`v_net` zero-init).
    """

    def __init__(self, img_channels, sem_channels=17, depth_channels=88,
                 rank=2, prior_drop=0.15, j_scale_init=1.5):
        super().__init__(img_channels=img_channels, sem_channels=sem_channels,
                         depth_channels=depth_channels, prior_drop=prior_drop)
        self.rank = int(rank)
        self.u_net = nn.Conv2d(img_channels, self.rank * depth_channels, kernel_size=1)
        self.v_net = nn.Conv2d(img_channels + sem_channels, self.rank * sem_channels, kernel_size=1)
        nn.init.normal_(self.u_net.weight, std=0.02)
        nn.init.zeros_(self.u_net.bias)
        nn.init.zeros_(self.v_net.weight)
        nn.init.zeros_(self.v_net.bias)
        self.j_scale = nn.Parameter(torch.tensor(float(j_scale_init)))

    def predict_factors(self, gated_feat, q_used):
        """Return flattened low-rank factors `(u_flat [BN*D*H*W, R], v_flat [BN*H*W, R, C])`."""
        bn, _, h, w = gated_feat.shape
        u = torch.tanh(self.u_net(gated_feat.float())).view(bn, self.rank, self.depth_channels, h, w)
        v = torch.tanh(self.v_net(torch.cat((gated_feat.float(), q_used.float()), dim=1))).view(
            bn, self.rank, self.sem_channels, h, w)
        u_flat = u.permute(0, 2, 3, 4, 1).reshape(-1, self.rank)
        v_flat = v.permute(0, 3, 4, 1, 2).reshape(-1, self.rank, self.sem_channels)
        return u_flat, v_flat

    def compute_live_joint_q(self, q_flat, u_flat, v_flat, cam_id, d_id, pix_id, hw_id, n_d, hw):
        """Evaluate depth-conditional `q(c | d)` strictly on surviving live nucleus bins `[S, C]`."""
        d_idx = (cam_id * n_d + d_id) * hw + hw_id
        uv = torch.bmm(u_flat.index_select(0, d_idx).unsqueeze(1), v_flat.index_select(0, pix_id)).squeeze(1)
        q0 = q_flat.index_select(0, pix_id).float().clamp_min(1e-6)
        return F.softmax(q0.log() + uv * self.j_scale.float(), dim=1)


def ray_project_3d_to_2d_geo_corr_loss(sem_logits_2d, occ_logits_3d, depth_prob, pts_ego,
                                       grid_config, num_sem_classes=17, top_k=6,
                                       min_mass=0.05, weight=0.15):
    """PriorOcc-v5 (`I -.-> C`): Training-only 3D-to-2D ray-projected geometric error correction.

    Projects detached 3D occupied class probabilities back along the top-K depth bins of each
    camera ray to supervise the upfront 2D semantic prior. Zero inference overhead.
    """
    with torch.no_grad():
        n, d, h, w = depth_prob.shape
        hw = h * w
        k = min(int(top_k), d)
        p_top, idx_top = depth_prob.float().topk(k, dim=1)
        pts_flat = pts_ego.view(n, d, hw, 3)
        pts_s = pts_flat.gather(1, idx_top.view(n, k, hw, 1).expand(-1, -1, -1, 3))

        x0, _, dx = grid_config['x']
        y0, _, dy = grid_config['y']
        z0, _, dz = grid_config['z']
        nx, ny, nz = occ_logits_3d.shape[1], occ_logits_3d.shape[2], occ_logits_3d.shape[3]
        ix = ((pts_s[..., 0] - x0) / dx).long()
        iy = ((pts_s[..., 1] - y0) / dy).long()
        iz = ((pts_s[..., 2] - z0) / dz).long()
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        occ_prob = F.softmax(occ_logits_3d.detach().float()[0], dim=-1)[..., :num_sem_classes]
        sampled = occ_prob[ix.clamp(0, nx - 1), iy.clamp(0, ny - 1), iz.clamp(0, nz - 1)]
        num = (sampled * (p_top.view(n, k, hw) * valid.float()).unsqueeze(-1)).sum(dim=1)
        mass = num.sum(dim=-1)
        ok = mass > float(min_mass)
    if not bool(ok.any().item()):
        return sem_logits_2d.sum() * 0.0
    q_tgt = (num[ok] / mass[ok].unsqueeze(-1).clamp_min(1e-6)).clamp_min(1e-6)
    log_p = F.log_softmax(sem_logits_2d.permute(0, 2, 3, 1).reshape(n, hw, num_sem_classes)[ok].float(), dim=-1)
    return float(weight) * F.kl_div(log_p, q_tgt, reduction='batchmean')


_POLAR_CACHE = {}


def _polar_ray_coords(ny, nx, device, dtype=torch.float32):
    key = (int(ny), int(nx), device, dtype)
    cached = _POLAR_CACHE.get(key)
    if cached is not None:
        return cached
    ys = torch.linspace(-1.0, 1.0, ny, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, nx, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    rr = (xx.square() + yy.square()).sqrt().clamp_min(1e-4)
    out = torch.stack((xx / rr, yy / rr, rr), dim=0).unsqueeze(0)  # [1, 3, Y, X]
    if len(_POLAR_CACHE) < 64:
        _POLAR_CACHE[key] = out
    return out


def _zn_fast(t, w_scale=None, eps_act=0.05):
    var, m = torch.var_mean(t, dim=1, unbiased=False, keepdim=True)
    tmax = t.abs().amax(dim=1, keepdim=True)
    act = tmax / (tmax + eps_act)
    if w_scale is not None:
        act = act * w_scale
    return act * ((t - m) * torch.rsqrt(var + 1e-4)).clamp(-4.0, 4.0)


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


class DualBN2dFast(nn.Module):
    """Zero-sync gate-conditioned split BatchNorm sharing one set of conv weights."""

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


class _DualBNBlockFast(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n1 = DualBN2dFast(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.n2 = DualBN2dFast(c)

    def forward(self, x, gs, fb=None):
        return F.silu(x + self.n2(self.c2(F.silu(self.n1(self.c1(x), gs, fb))), gs, fb))


class PriorOccUniNet(nn.Module):
    """Section 7.1 Single Unified Network (PriorOcc-v3.3): DualBN2d + 1/2x Gate + O(K) Taylor.

    Accepts:
      - `layered_k4`: `[B, K*39, Y, X]` native K-layer lifted features
      - `base_bev`:   `[B, base_dim, Y, X]` shared BEV encoder features
      - `base_logits`: optional pretrained Occ logits `[B, X, Y, Z, C]` or `[B, Z, C, Y, X]`
    When `warm_start_residual=True` and `base_logits` is supplied, blends via zero-init
    `moe_blend` so Step-0 predictions equal `base_logits` with `max_abs_diff == 0.0`.
    """

    def __init__(self, base_dim=256, k_layers=4, c_gp=12, c=32, out_c=64,
                 nz=16, num_classes=18, z_range=(-1.0, 5.4),
                 warm_start_residual=True, gate_warmup_steps=500,
                 use_hi_detail=False, use_sparse_taylor=False, active_thresh=0.01,
                 use_temp_rev=False):
        super().__init__()
        self.base_dim = base_dim
        self.k_layers = k_layers
        self.c_gp = c_gp
        self.c = c
        self.out_c = out_c
        self.nz = nz
        self.num_classes = num_classes
        self.warm_start_residual = warm_start_residual
        self.gate_warmup_steps = int(gate_warmup_steps)
        self.use_hi_detail = bool(use_hi_detail)
        self.use_sparse_taylor = bool(use_sparse_taylor)
        self.active_thresh = float(active_thresh)
        self.use_temp_rev = bool(use_temp_rev)
        self.log17 = math.log(17.0)
        self.register_buffer('_train_step', torch.zeros((), dtype=torch.long))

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
        self.register_buffer('m_basis_lin', torch.cat((phi, z_hat[:, None] * phi), dim=1), persistent=False)

        # ---- 1. Fast 1/2x Semantic-Free GeoProbe (exact diff == 0.0) ----
        geo_in = k_layers * 5 + 3  # phys_k(20) + polar_ray_coords(3) = 23 (100% semantic-free!)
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

        # ---- 2. Temperature-Invariant Sharpened SceneGate ----
        self.scene_gate = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(self.scene_gate[-1].weight)
        nn.init.constant_(self.scene_gate[-1].bias, 2.5)

        # ---- 3. Single Unified DualBN2d Spatial FPN (height-disentangled semantic stem) ----
        self.stem_geo_c = nn.Conv2d(geo_in, c, 1, bias=False)
        self.stem_geo_n = DualBN2dFast(c)
        self.stem_sem_c = nn.Conv2d(base_dim + 34, c, 1, bias=False)  # [base_bev, gnd_zn(17), elev_peak(17)]
        self.stem_sem_n = nn.BatchNorm2d(c, momentum=0.05)

        self.b1 = _DualBNBlockFast(c)
        self.b2 = _DualBNBlockFast(c)
        self.b3 = _DualBNBlockFast(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)
        self.fuse_c = nn.Conv2d(c, out_c, 3, padding=1, bias=False)
        self.fuse_n = DualBN2dFast(out_c)

        # ---- 3b. Optional Complexity-Gated High-Res VRU Detail Pathway (PriorOcc-v5) ----
        if self.use_hi_detail:
            self.hi_gate = nn.Conv2d(2, 1, 1)
            nn.init.zeros_(self.hi_gate.weight)
            nn.init.constant_(self.hi_gate.bias, -1.0)
            self.hi_dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
            self.hi_pw = nn.Conv2d(c, c, 1, bias=False)
            self.hi_n = DualBN2dFast(c)

        # ---- 3c. Optional Closed-Loop Temporal Belief Revision Gate (PriorOcc-v5) ----
        if self.use_temp_rev:
            self.temp_rev = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
            nn.init.zeros_(self.temp_rev[-1].weight)
            nn.init.constant_(self.temp_rev[-1].bias, 1.5)

        # ---- 4. ONE Single Primary 3D Occ Decoder (Full-Rank Per-Z + Exact O(K) Taylor Residual) ----
        self.head = nn.Linear(out_c, nz * num_classes)
        self.k_proj = nn.Linear(out_c, k_layers * 8)
        self.k_mlp = nn.Sequential(nn.Linear(8 + 5, 16), nn.SiLU(), nn.Linear(16, 2 * num_classes))
        nn.init.zeros_(self.k_mlp[-1].weight)
        nn.init.zeros_(self.k_mlp[-1].bias)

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
        return phys_k, sem_m, sem_p

    def forward_geo_probe(self, phys_k):
        """100% semantic-free 1/2x GeoProbe (diff == 0.0 under any semantic corruption)."""
        b, k, _, ny, nx = phys_k.shape
        phys_h = F.avg_pool2d(phys_k.float().reshape(b, k * 5, ny, nx), 2, ceil_mode=True)
        hy, hx = phys_h.shape[-2:]
        polar_h = _polar_ray_coords(hy, hx, phys_h.device, dtype=phys_h.dtype).expand(b, -1, -1, -1)
        gs = self.gp_stem(torch.cat((phys_h, polar_h), dim=1))
        g1 = F.silu(gs + self.gp_b1(gs))
        g2 = self.gp_b2(F.avg_pool2d(g1, 2, ceil_mode=True))
        h_geo = g1 + F.interpolate(g2, size=(hy, hx), mode='bilinear', align_corners=False)
        grp = self.gp_head(h_geo).view(b, k, 5, hy, hx)
        return grp, phys_h.view(b, k, 5, hy, hx)

    def compute_scene_gate(self, phys_g, grp_g, sem_m_full):
        """Fast 1/2x temperature-invariant sharpened 4-group SceneGate."""
        b, k, _, hy, hx = phys_g.shape
        sem_m = F.avg_pool2d(
            sem_m_full.float().reshape(b * k, 17, sem_m_full.shape[-2], sem_m_full.shape[-1]),
            2, ceil_mode=True,
        ).view(b, k, 17, hy, hx)
        q_geo_occ = F.softmax(grp_g.detach().float(), dim=2)[:, :, :4]
        q_geo_grp = q_geo_occ / q_geo_occ.sum(dim=2, keepdim=True).clamp_min(1e-4)

        w_k = phys_g[:, :, 0:1].float().clamp_min(0.0)
        sem_m_c = sem_m.clamp_min(0.0)
        sem_mass = sem_m_c.sum(dim=2, keepdim=True)
        sem_mass_ratio = (sem_mass / (w_k + 0.05)).clamp(0.0, 2.0)
        sem_prob = sem_m_c / sem_mass.clamp_min(1e-4)
        p2 = sem_prob.square()
        sem_sharp = p2 / p2.sum(dim=2, keepdim=True).clamp_min(1e-8)
        sem_grp = torch.einsum('bkcyx,cg->bkgyx', sem_sharp, self.p_grp.float())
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

    def _encode_decode_mode(self, phys_k, sem_m, sem_p, base_bev, g_use, fb=None, z_flip=False):
        b, k, _, ny, nx = phys_k.shape
        phys = phys_k.float().reshape(b, k * 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, phys.device, dtype=phys.dtype).expand(b, -1, -1, -1)
        g_term = self.stem_geo_n(self.stem_geo_c(torch.cat((phys, polar), dim=1)), g_use, fb)
        if fb == 'geo' or (isinstance(g_use, float) and g_use == 0.0):
            s0 = F.silu(g_term)
        else:
            gnd = _zn_fast(sem_m[:, 0].float(), None, 0.05)
            epk = sem_p[:, 1:].float().amax(dim=1)
            s_cat = torch.cat((base_bev.float(), gnd, epk), dim=1)
            s0 = F.silu(g_term + g_use * self.stem_sem_n(self.stem_sem_c(s_cat)))
        p1 = self.b1(s0, g_use, fb)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True), g_use, fb)
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True), g_use, fb)
        vg2_m = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1_m = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2_m * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1_m * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)
        is_geo = (fb == 'geo') or (isinstance(g_use, float) and g_use == 0.0)
        if self.use_hi_detail:
            m_k = phys_k[:, :, 0].clamp(0.0, 1.0)
            k_geo = (phys_k[:, :, 2].sum(dim=1, keepdim=True) * 2.5
                     + (m_k * (1.0 - m_k)).sum(dim=1, keepdim=True) * 2.0).clamp(0.0, 1.0)
            if is_geo:
                k_sem = torch.zeros_like(k_geo)
            else:
                k_ex = (sem_p[:, 1:].float() - sem_m[:, 1:].float()).clamp_min(0.0)
                k_sem = g_use * k_ex.amax(dim=(1, 2), keepdim=False).unsqueeze(1).clamp(0.0, 1.0)
            a_hi = torch.sigmoid(self.hi_gate(torch.cat((k_geo, k_sem), dim=1)))
            hi_feat = F.silu(self.hi_n(self.hi_pw(self.hi_dw(s0)), g_use, fb))
            u1 = u1 + a_hi * hi_feat
        h_bev = F.silu(self.fuse_n(self.fuse_c(u1), g_use, fb))  # [B, out_c, Y, X]

        # Single primary 3D Occ decoder: full-rank per-Z + exact O(K) algebraic continuous-Z Taylor
        hb = h_bev.permute(0, 2, 3, 1)  # [B, Y, X, out_c]
        out = self.head(hb).view(b, ny, nx, self.nz, self.num_classes)
        if z_flip:
            out = out.flip(dims=(3,))
        pp = phys_k.float().permute(0, 3, 4, 1, 2)  # [B, Y, X, K, 5]
        basis = self.m_basis_lin.flip(dims=(0,)) if z_flip else self.m_basis_lin
        if self.use_sparse_taylor:
            hb_f = hb.reshape(-1, self.out_c)
            pp_f = pp.reshape(-1, self.k_layers, 5)
            out_f = out.reshape(-1, self.nz, self.num_classes)
            act = ((pp_f[:, :, 0].sum(dim=1) > self.active_thresh)
                   | (pp_f[:, :, 2].sum(dim=1) > 0.05)).nonzero(as_tuple=False).squeeze(-1)
            if act.numel() > 0:
                kf = self.k_proj(hb_f.index_select(0, act)).view(-1, self.k_layers, 8)
                pp_a = pp_f.index_select(0, act)
                k0, k1 = self.k_mlp(torch.cat((kf, pp_a), dim=-1)).chunk(2, dim=-1)
                zm = pp_a[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
                z_res = torch.matmul(basis.float(), torch.cat((k0 - zm * k1, k1), dim=1).float())
                out_f = out_f.index_add(0, act, z_res)
            return out_f.view(b, ny, nx, self.nz, self.num_classes).permute(0, 2, 1, 3, 4)
        kf = self.k_proj(hb).view(b, ny, nx, self.k_layers, 8)
        k0, k1 = self.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
        zm = pp[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
        ab = torch.cat((k0 - zm * k1, k1), dim=3)  # [B, Y, X, 2K, C]
        z_res = torch.matmul(
            basis.float(),
            ab.float().reshape(-1, 2 * self.k_layers, self.num_classes),
        ).view(b, ny, nx, self.nz, self.num_classes)
        return (out + z_res).permute(0, 2, 1, 3, 4)  # [B, X, Y, Z, C]

    def _apply_temporal_revision(self, sem_m, sem_p, hist_layered):
        """Revise K=4 semantic channels using ego-aligned history without touching physical geometry."""
        _, h_sem_m, h_sem_p = self._unpack_layered(hist_layered)
        mc = sem_m.sum(dim=2, keepdim=True)
        mp = h_sem_m.sum(dim=2, keepdim=True)
        pc_p = (sem_m / mc.clamp_min(1e-4)).mean(dim=1)
        pp_p = (h_sem_m / mp.clamp_min(1e-4)).mean(dim=1)
        pc_n = (pc_p.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        pp_n = (pp_p.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        cos_tp = (pc_p * pp_p).sum(dim=1, keepdim=True) / (pc_n * pp_n)
        l1_tp = (pc_p - pp_p).abs().sum(dim=1, keepdim=True)
        ent_c = -(pc_p * pc_p.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / self.log17
        mr = (mc.sum(dim=1) / (mp.sum(dim=1) + 0.05)).clamp(0.0, 2.0)
        g_t = torch.sigmoid(self.temp_rev(torch.cat((cos_tp, l1_tp, ent_c, mr), dim=1))).unsqueeze(1)
        return g_t * sem_m + (1.0 - g_t) * h_sem_m, g_t * sem_p + (1.0 - g_t) * h_sem_p

    def forward(self, layered_k4, base_bev, base_logits=None, *, mode='moe',
                z_flip=False, return_aux=False, hist_layered=None):
        out_dtype = base_logits.dtype if base_logits is not None else base_bev.dtype
        with torch.autocast(device_type=layered_k4.device.type, enabled=False):
            phys_k, sem_m, sem_p = self._unpack_layered(layered_k4)
            if self.use_temp_rev and hist_layered is not None:
                sem_m, sem_p = self._apply_temporal_revision(sem_m, sem_p, hist_layered)
            grp_g, phys_g = self.forward_geo_probe(phys_k)
            gs_logit, g_trust = self.compute_scene_gate(phys_g, grp_g, sem_m)

            if self.training and return_aux:
                # Exact 2-pass training: updates bn_full ONCE and bn_geo ONCE (zero 3rd pass / BN contamination).
                if mode not in ('moe', 'g1', 'sem_only', 'g0', 'geo_only'):
                    raise ValueError(f'Unknown PriorOccUniNet mode={mode}')
                l_sem = self._encode_decode_mode(phys_k, sem_m, sem_p, base_bev, 1.0, fb='full', z_flip=z_flip)
                l_geo = self._encode_decode_mode(phys_k, sem_m, sem_p, base_bev, 0.0, fb='geo', z_flip=z_flip)
                pred_xy = l_geo if mode in ('g0', 'geo_only') else l_sem
            else:
                if mode in ('g1', 'sem_only'):
                    g_use, fb = 1.0, 'full'
                elif mode in ('g0', 'geo_only'):
                    g_use, fb = 0.0, 'geo'
                elif mode == 'moe':
                    g_use, fb = g_trust, None
                    if (not self.training) and g_trust.shape[0] == 1:
                        gv = float(g_trust[0, 0, 0, 0].item())
                        if gv >= 0.99:
                            fb = 'full'
                        elif gv <= 0.01:
                            fb = 'geo'
                else:
                    raise ValueError(f'Unknown PriorOccUniNet mode={mode}')
                pred_xy = self._encode_decode_mode(phys_k, sem_m, sem_p, base_bev, g_use, fb=fb, z_flip=z_flip)
                l_sem = None
                l_geo = None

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
            l_sem=l_sem,               # [B, X, Y, Z, C] (g=1.0 clean pass)
            l_geo=l_geo,               # [B, X, Y, Z, C] (g=0.0 pure-geo pass)
            grp_g=grp_g,               # [B, K, 5, hy, hx]
            phys_g=phys_g,             # [B, K, 5, hy, hx]
            g_scene_logit=gs_logit,    # [B, 1]
            g_trust=g_trust,           # [B, 1, 1, 1]
            sem_m=sem_m,               # [B, K, 17, Y, X]
        )
        return out, aux

    def compute_aux_losses(self, aux, labels, mask, step_ratio=None,
                           w_sem=None, w_geo=0.45, w_kl=0.15, w_gate_max=0.40):
        """Dual-mode self-distilling single-stage E2E losses (zero extra annotations).

        In standalone single-decoder mode (`warm_start_residual=False`), the main occ loss
        already applies `1.0 * CE(l_sem)`, so `w_sem` defaults to `0.0` to avoid double-counting.
        When `step_ratio is None`, automatically ramps the gate loss over `gate_warmup_steps`.
        """
        if w_sem is None:
            w_sem = 0.5 if self.warm_start_residual else 0.0
        if step_ratio is None:
            with torch.no_grad():
                self._train_step.add_(1)
                ramp = min(1.0, float(self._train_step.item()) / max(1.0, float(self.gate_warmup_steps)))
        else:
            ramp = min(1.0, max(0.0, float(step_ratio)))
        valid = mask.bool()
        if not bool(valid.any().item()):
            z = aux['l_sem'].sum() * 0.0
            return dict(loss_v4_sem=z, loss_v4_geo=z, loss_v4_gate=z)

        with torch.autocast(device_type=labels.device.type, enabled=False):
            y_v = labels[valid].long()
            v1 = aux['l_sem'].float()[valid]
            v0 = aux['l_geo'].float()[valid]
            loss_sem = F.cross_entropy(v1, y_v) if w_sem > 0.0 else v1.sum() * 0.0
            loss_geo_occ = F.cross_entropy(v0, y_v)
            loss_kl = 4.0 * F.kl_div(
                F.log_softmax(v0 * 0.5, dim=-1),
                F.softmax(v1.detach() * 0.5, dim=-1),
                reduction='batchmean',
            )

            sem_m = aux['sem_m'].float()
            b, k, c, ny, nx = sem_m.shape
            grp_g = aux['grp_g'].float()
            grp_full = F.interpolate(
                grp_g.reshape(b, k * 5, grp_g.shape[-2], grp_g.shape[-1]),
                size=(ny, nx), mode='nearest',
            ).view(b, k, 5, ny, nx).permute(0, 4, 3, 1, 2)  # [B, X, Y, K, 5]
            k_of_z = self.phi.argmax(dim=-1)
            idx_xy = valid.nonzero(as_tuple=False)
            k_star = k_of_z.index_select(0, idx_xy[:, 3])
            grp_v = grp_full[idx_xy[:, 0], idx_xy[:, 1], idx_xy[:, 2], k_star]
            y_grp = self.cls_to_grp.index_select(0, y_v)
            loss_geo = loss_geo_occ + 0.25 * F.cross_entropy(grp_v, y_grp) + (w_kl / max(w_geo, 1e-6)) * loss_kl

            # Temperature-invariant sharpened SceneGate BCE (35% soft-entropy positive aug -> 0.95)
            phys_g = aux['phys_g'].float()
            gs_c = aux['g_scene_logit'].float()
            if float(torch.rand((), device=sem_m.device).item()) < 0.35:
                mc = sem_m.sum(dim=2, keepdim=True)
                sr = (sem_m + 1e-6).pow(0.45)
                gs_pos, _ = self.compute_scene_gate(phys_g, grp_g, sr / sr.sum(dim=2, keepdim=True).clamp_min(1e-6) * mc)
                bce_c = F.binary_cross_entropy_with_logits(gs_pos, torch.full_like(gs_pos, 0.95))
            else:
                bce_c = F.binary_cross_entropy_with_logits(gs_c, torch.ones_like(gs_c))

            sem_corr = sem_m.clone()
            is_global = torch.zeros((b, 1), dtype=torch.float32, device=sem_m.device)
            for bi in range(b):
                r = float(torch.rand((), device=sem_m.device).item())
                if r < 0.35:
                    shift = int(torch.randint(1, c, (), device=sem_m.device).item())
                    sem_corr[bi] = 0.25 * sem_corr[bi] + 0.75 * torch.roll(sem_corr[bi], shift, dims=1)
                    is_global[bi] = 1.0
                elif r < 0.60:
                    if float(torch.rand((), device=sem_m.device).item()) < 0.5:
                        sem_corr[bi].zero_()
                    else:
                        sem_corr[bi] = sem_corr[bi].sum(dim=1, keepdim=True) / float(c)
                    is_global[bi] = 1.0
                elif r < 0.80:
                    dy = [-2, -1, 1, 2][int(torch.randint(0, 4, (), device=sem_m.device).item())]
                    dx = [-2, -1, 1, 2][int(torch.randint(0, 4, (), device=sem_m.device).item())]
                    sem_corr[bi] = torch.roll(sem_corr[bi], shifts=(dy, dx), dims=(-2, -1))
                else:
                    ph = max(2, ny // 3)
                    pw = max(2, nx // 3)
                    y0 = int(torch.randint(0, max(1, ny - ph + 1), (), device=sem_m.device).item())
                    x0 = int(torch.randint(0, max(1, nx - pw + 1), (), device=sem_m.device).item())
                    shift = int(torch.randint(1, c, (), device=sem_m.device).item())
                    sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw] = torch.roll(
                        sem_corr[bi, :, :, y0:y0 + ph, x0:x0 + pw], shift, dims=1)

            gs_x, _ = self.compute_scene_gate(phys_g, grp_g, sem_corr)
            t_x = torch.where(is_global > 0.5, torch.zeros_like(gs_x), torch.full_like(gs_x, 0.95))
            bce_x = _balanced_bce(gs_x, t_x, torch.ones_like(gs_x, dtype=torch.bool))
            loss_gate = (bce_c + bce_x) * ramp

        return dict(
            loss_v4_sem=w_sem * loss_sem if w_sem > 0.0 else loss_sem,
            loss_v4_geo=w_geo * loss_geo,
            loss_v4_gate=w_gate_max * loss_gate,
        )


# Backward-compatible alias for detector & config imports
PriorOccV4GeoSemMoE = PriorOccUniNet
