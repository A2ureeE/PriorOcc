"""PriorOcc-v6: Unified Joint-Energy Bayesian Occupancy (Single-Pass, Vertically Consolidated).

Replaces horizontally stacked FiLM / elev_table / u_net / GeoProbe / DualBN / sem_2d_adapter with
THREE mathematically unified mechanisms inside ONE single-pass shared network:

  1. `JointEnergyLifter`: ONE compact O(R*(D+C)) joint energy head `E(d, c | ctx, q_2d)` on `ctx`:
       - Visual-only depth energy `e_d(x)` and visual-only 2D semantic anchor `s_vis(ctx)`
       - Low-rank visual factors `U(ctx) [BN, R, D, H, W]`, `V(ctx) [BN, R, C, H, W]` (`v_head` zero-init)
       - Built-in ray-level visual-prior trust `alpha_ray = sigmoid(w_a * cos(p_vis, q_2d) + b_a)`
       - Marginal depth: `p(d) = softmax_d(e_d + scale_d * alpha_ray * <U(d), V @ q_2d>)`
       - Live-nucleus conditional semantics:
         `q(c | d) = softmax_c(s_vis + beta_p * alpha_ray * log(q_2d) + j_scale * <U(d), V(c)>)`
     No dense `[BN, D, C, H, W]`. Missing priors remove the external term.
     An incorrect nonempty prior can change both depth and semantic attribution in v6.

  2. `lift_learned_layered_k4`: Real CDF ray-visibility (`v_free = 1 - cumsum(p)`, `v_occ = cumsum(p) - p`)
     lifted alongside `[mass_k, z_mean_k, z_std_k]` into `K=4` LEARNABLE continuous vertical layers
     (`ctr_k`, `log_sig_k`), NaN-safe `(var + 1e-6).sqrt()`, exact empty-pillar zeros.

  3. `PriorOccV6UnifiedNet`: ONE single-pass visual-geometric-visibility trunk `H_vg(bev_vis, phys_k, polar)`
     (NEVER blindfolds `bev_vis`!), plus:
       - Direct 3D pillar semantic head `p_vg [B, K, 17, Y, X]` on visual and depth inputs
       - Closed-form Bayesian consistency & belief revision (`r_scene * r_loc(y,x)` + optional `t-1` temporal
         revision `q_rev = r_eff * q_cur + (1 - r_eff) * r_temp * p_prev`)
       - Complexity-gated high-res VRU detail + train/eval-consistent sparse continuous-Z Taylor decoder
       - Training-only `I -.-> C` ray-projected 3D-to-2D geometric correction loss (zero inference overhead).
"""
import math

import torch
from torch import nn
import torch.nn.functional as F


_POLAR_CACHE = {}


def _grouped_amax(index, values, size):
    """Fallback for pre-scatter_reduce PyTorch, including ties with the zero seed.

    Group pillars by powers of two so one crowded pillar cannot force all other
    pillars to allocate the same number of rows. Each source appears once.
    """
    out = values.new_zeros((size, values.size(1)))
    if not index.numel():
        return out
    ids, order = index.sort()
    unique, counts = ids.unique_consecutive(return_counts=True)
    starts = counts.cumsum(0) - counts
    keys, maxima = [], []
    for level in range((int(counts.max()) - 1).bit_length() + 1):
        width = 1 << level
        group = (counts > width // 2) & (counts <= width)
        offsets = torch.arange(width, device=index.device)
        valid = offsets < counts[group, None]
        positions = (starts[group, None] + offsets).masked_fill(~valid, 0)
        block = values[order[positions]].masked_fill(~valid[..., None], -torch.inf)
        seed = values.new_zeros((block.size(0), 1, values.size(1)))
        maxima.append(torch.cat((seed, block), 1).amax(1))
        keys.append(unique[group])
    return out.index_copy_(0, torch.cat(keys), torch.cat(maxima))


def pillar_amax(index, values, size):
    if not hasattr(values, 'scatter_reduce'):
        return _grouped_amax(index, values, size)
    out = values.new_zeros((size, values.size(1)))
    return out.scatter_reduce(0, index[:, None].expand_as(values), values,
                              reduce='amax', include_self=True)


def _polar_ray_coords(ny, nx, device, dtype=torch.float32):
    key = (int(ny), int(nx), device, dtype)
    out = _POLAR_CACHE.get(key)
    if out is not None:
        return out
    ys = torch.linspace(-1.0, 1.0, ny, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, nx, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    rr = (xx.square() + yy.square()).sqrt().clamp_min(1e-4)
    out = torch.stack((xx / rr, yy / rr, rr), dim=0).unsqueeze(0)
    if len(_POLAR_CACHE) < 64:
        _POLAR_CACHE[key] = out
    return out


def compute_ray_visibility(depth_prob):
    """Exact CDF ray-visibility from marginal depth probability `[BN, D, H, W]`.

    - `v_free(d) = 1 - cumsum(p, dim=1)` : probability surface lies farther -> bin d is FREE
    - `v_occ(d)  = cumsum(p, dim=1) - p` : probability surface lies closer  -> bin d is OCCLUDED
    Both strictly lie in `[0, 1]` and satisfy `v_free + p + v_occ == 1` everywhere!
    """
    cdf = depth_prob.float().cumsum(dim=1)
    v_free = (1.0 - cdf).clamp(0.0, 1.0)
    v_occ = (cdf - depth_prob.float()).clamp(0.0, 1.0)
    return v_free, v_occ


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


class JointEnergyLifter(nn.Module):
    """Mechanism 1: Unified O(R*(D+C)) Joint Semantic-Depth Energy `E(d, c | ctx, q_2d)`.

    Operates on compact visual context `ctx [BN, C_ctx, H, W]`. Zero `[BN, D, C, H, W]` volume.
    """

    visual_marginal = False

    def __init__(self, ctx_channels=64, sem_channels=17, depth_channels=88, rank=2,
                 j_scale_init=1.5, beta_init=1.0):
        super().__init__()
        self.ctx_channels = int(ctx_channels)
        self.sem_channels = int(sem_channels)
        self.depth_channels = int(depth_channels)
        self.rank = int(rank)

        # Visual-only 2D semantic anchor (100% immune to q_2d corruption)
        self.s_vis = nn.Conv2d(ctx_channels, sem_channels, 1)
        # Low-rank visual energy factors (v_head zero-init -> exact Step-0 identity!)
        self.u_head = nn.Conv2d(ctx_channels, self.rank * depth_channels, 1)
        self.v_head = nn.Conv2d(ctx_channels, self.rank * sem_channels, 1)
        nn.init.normal_(self.u_head.weight, std=0.02)
        nn.init.zeros_(self.u_head.bias)
        nn.init.zeros_(self.v_head.weight)
        nn.init.zeros_(self.v_head.bias)

        # Built-in ray-level visual-prior trust parameters (zero extra subnetwork)
        self.w_a = nn.Parameter(torch.tensor(3.0))
        self.b_a = nn.Parameter(torch.tensor(0.5))
        self.scale_d = nn.Parameter(torch.tensor(1.0))
        self.beta_p = nn.Parameter(torch.tensor(float(beta_init)))
        self.j_scale = nn.Parameter(torch.tensor(float(j_scale_init)))

    def forward_marginal(self, base_depth_logits, ctx, q_2d=None):
        """Compute `(depth_prob, s_vis_logits, alpha_ray, u_flat, v_flat)`."""
        bn, _, h, w = ctx.shape
        ctx_f = ctx.float()
        s_vis_log = self.s_vis(ctx_f)  # [BN, C, H, W]
        p_vis = F.softmax(s_vis_log, dim=1)

        u = torch.tanh(self.u_head(ctx_f)).view(bn, self.rank, self.depth_channels, h, w)
        v = torch.tanh(self.v_head(ctx_f)).view(bn, self.rank, self.sem_channels, h, w)

        if q_2d is None:
            alpha = torch.zeros((bn, 1, h, w), device=ctx.device, dtype=torch.float32)
            d_log = base_depth_logits.float()
        else:
            qf = q_2d.float().clamp_min(0.0)
            q_mass = qf.sum(dim=1, keepdim=True)
            has_q = (q_mass > 0.01).float()
            qn = qf / q_mass.clamp_min(1e-6)
            pv_n = (p_vis.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
            qn_n = (qn.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
            cos_vq = (p_vis * qn).sum(dim=1, keepdim=True) / (pv_n * qn_n)
            alpha = torch.sigmoid(self.w_a.float() * cos_vq + self.b_a.float()) * has_q
        # In the decoupled model the external prior enters q(c|d) only.
        # The visual depth update must also run for missing or all-zero priors.
        if self.visual_marginal or q_2d is not None:
            vq = torch.einsum('brchw,bchw->brhw', v, p_vis if self.visual_marginal else qn)
            d_shift = torch.einsum('brdhw,brhw->bdhw', u, vq)
            gain = self.scale_d.float() if self.visual_marginal else self.scale_d.float() * alpha
            d_log = base_depth_logits.float() + gain * d_shift

        d_prob = F.softmax(d_log, dim=1)
        u_flat = u.permute(0, 2, 3, 4, 1).reshape(-1, self.rank)            # [BN*D*H*W, R]
        v_flat = v.permute(0, 3, 4, 1, 2).reshape(-1, self.rank, self.sem_channels)  # [BN*H*W, R, C]
        return d_prob, s_vis_log, alpha, u_flat, v_flat

    def compute_live_joint_q(self, s_vis_log, q_2d, alpha, u_flat, v_flat,
                             cam_id, d_id, pix_id, hw_id, n_d, hw, use_prior=True):
        """Evaluate depth-conditional `q(c | d)` strictly on surviving live nucleus bins `[S, C]`."""
        # Compute the depth-independent energy once per image cell, then gather it.
        # Gradients from repeated live bins still accumulate into the same cell.
        anchor = s_vis_log.float()
        if use_prior and (q_2d is not None):
            mass = q_2d.float().sum(dim=1, keepdim=True)
            qn = q_2d.float() / mass.clamp_min(1e-6)
            anchor = anchor + self.beta_p.float() * alpha.float() * (mass > 0.01) * qn.clamp_min(1e-5).log()
        sv_flat = anchor.permute(0, 2, 3, 1).reshape(-1, self.sem_channels).index_select(0, pix_id)
        d_idx = (cam_id * n_d + d_id) * hw + hw_id
        uv = torch.bmm(u_flat.index_select(0, d_idx).unsqueeze(1), v_flat.index_select(0, pix_id)).squeeze(1)
        return F.softmax(sv_flat + self.j_scale.float() * uv, dim=1)


class LearnableVerticalBasis(nn.Module):
    """Learnable continuous vertical stratification `K=4` (replaces fixed heuristic LAYER_SPECS)."""

    def __init__(self, k_layers=4, nz=16, z_range=(-1.0, 5.4)):
        super().__init__()
        self.k_layers = int(k_layers)
        self.nz = int(nz)
        self.z0, self.z1 = float(z_range[0]), float(z_range[1])
        init_ctrs = (0.0, 0.7, 1.6, 3.0) if k_layers == 4 else tuple(
            self.z0 + (i + 0.5) * (self.z1 - self.z0) / k_layers for i in range(k_layers))
        init_sigs = (0.32, 0.48, 0.70, 1.10) if k_layers == 4 else tuple(0.6 for _ in range(k_layers))
        self.ctrs = nn.Parameter(torch.tensor(init_ctrs, dtype=torch.float32))
        self.log_sigs = nn.Parameter(torch.tensor([math.log(s) for s in init_sigs], dtype=torch.float32))
        dz = (self.z1 - self.z0) / max(self.nz, 1)
        z_k = torch.tensor([self.z0 + (i + 0.5) * dz for i in range(self.nz)], dtype=torch.float32)
        z_hat = ((z_k - self.z0) / max(self.z1 - self.z0, 1e-6)).clamp(0.0, 1.0)
        self.register_buffer('z_k', z_k, persistent=False)
        self.register_buffer('z_hat', z_hat, persistent=False)

    def sigs(self):
        return self.log_sigs.exp().clamp(0.18, 2.5)

    def assign_points(self, z_pts):
        """Soft partition-of-unity layer weights `[S, K]` for 3D heights `z_pts [S]`."""
        return (-0.5 * ((z_pts[:, None] - self.ctrs[None, :]) / self.sigs()[None, :]).square()).softmax(dim=1)

    def phi_and_taylor_basis(self):
        """Return `(phi [NZ, K], m_basis_lin [NZ, 2K])` differentiated w.r.t. `(ctrs, log_sigs)`."""
        phi = (-0.5 * ((self.z_k[:, None] - self.ctrs[None, :]) / self.sigs()[None, :]).square()).softmax(dim=1)
        return phi, torch.cat((phi, self.z_hat[:, None] * phi), dim=1)


def lift_learned_layered_k4(pts_ego, depth_prob, ctx_feat, q_2d, vbasis, grid_config,
                            lifter_pack=None, use_prior=True, cap_p=None, tau=0.05, *, fused=False):
    """Mechanism 2a: Vectorized GPU nucleus lift with REAL CDF ray-visibility + learned K=4 layers.

    Returns `(bev_vis [1, C_ctx, NY, NX], layered_k4 [1, K*39, NY, NX])`:
      per layer: `[mass_k, z_mean_k, z_std_k, v_free_k, v_occ_k, sem_m(17), sem_p(17)]`.
    When `lifter_pack = (s_vis_log, alpha, u_flat, v_flat)` is supplied, lifts jointly-attributed
    `q(c | d)` directly on live nucleus bins; otherwise lifts `q_2d` (or zeros if `q_2d is None`).
    """
    n, d, h, w = depth_prob.shape
    c_ctx = ctx_feat.shape[1]
    x0, x1, dx = grid_config['x']
    y0, y1, dy = grid_config['y']
    z0, z1, _ = grid_config['z']
    nx, ny = round((x1 - x0) / dx), round((y1 - y0) / dy)
    n_bev = ny * nx
    k_l = vbasis.k_layers
    dev = depth_prob.device
    thresh = (1.0 / d) if cap_p is None else float(cap_p)

    v_free_vol, v_occ_vol = compute_ray_visibility(depth_prob)

    with torch.no_grad():
        keep = depth_prob > thresh
        keep.scatter_(1, depth_prob.argmax(1, keepdim=True), True)
        live = keep.flatten().nonzero(as_tuple=False).squeeze(-1)
        pts_l = pts_ego.reshape(-1, 3).index_select(0, live)
        ix = ((pts_l[:, 0] - x0) / dx).floor().long()
        iy = ((pts_l[:, 1] - y0) / dy).floor().long()
        z = pts_l[:, 2]
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (z >= z0) & (z < z1)
        live = live[valid]
        ix, iy, z = ix[valid], iy[valid], z[valid]
        bev_idx = iy * nx + ix
        hw = h * w
        cam_id = torch.div(live, d * hw, rounding_mode='floor')
        rem = live - cam_id * (d * hw)
        d_id = torch.div(rem, hw, rounding_mode='floor')
        hw_id = rem - d_id * hw
        pix_id = cam_id * hw + hw_id

    if live.numel() == 0:
        z_ctx = ctx_feat.new_zeros((1, c_ctx, ny, nx)) + depth_prob.sum() * 0.0
        z_lay = ctx_feat.new_zeros((1, k_l * 39, ny, nx))
        return z_ctx, z_lay

    p_l = depth_prob.reshape(-1).index_select(0, live).float()
    vf_l = v_free_vol.reshape(-1).index_select(0, live).float()
    vo_l = v_occ_vol.reshape(-1).index_select(0, live).float()
    z_h = z.float()
    z_norm = ((z_h - z0) / max(z1 - z0, 1e-6)).clamp(0.0, 1.0)

    # The visual features are ungated, but depth probabilities can depend on the prior.
    ctx_flat = ctx_feat.permute(0, 2, 3, 1).reshape(-1, c_ctx).float()
    ctx_mass = ctx_flat.index_select(0, pix_id) * p_l[:, None]
    if not fused:
        bev_c = ctx_mass.new_zeros((n_bev, c_ctx)).index_add_(0, bev_idx, ctx_mass)
        del ctx_mass

    # 2. Live-nucleus semantic evidence (joint q(c|d) if JointEnergyLifter pack is supplied)
    c_sem = 17
    if lifter_pack is not None:
        s_vis_log, alpha, u_flat, v_flat, lifter = lifter_pack
        q_l = lifter.compute_live_joint_q(
            s_vis_log, q_2d, alpha, u_flat, v_flat,
            cam_id, d_id, pix_id, hw_id, d, hw, use_prior=use_prior,
        )
    elif use_prior and (q_2d is not None):
        q_l = q_2d.permute(0, 2, 3, 1).reshape(-1, c_sem).index_select(0, pix_id).float().clamp_min(0.0)
    else:
        q_l = torch.zeros((live.numel(), c_sem), device=dev, dtype=torch.float32)

    # 3. Learnable continuous K=4 layers + real CDF visibility moments
    basis_h = vbasis.assign_points(z_h)  # [S, K]
    wb = p_l[:, None] * basis_h
    terms = (wb, wb * z_norm[:, None], wb * z_norm.square()[:, None],
             vf_l[:, None] * basis_h, vo_l[:, None] * basis_h,
             (wb[:, :, None] * q_l[:, None, :]).flatten(1))
    if fused:
        packed_in = torch.cat((ctx_mass, *terms), dim=1)
        acc = packed_in.new_zeros((n_bev, packed_in.shape[1])).index_add_(0, bev_idx, packed_in)
        bev_c, *sums = acc.split([c_ctx] + [k_l] * 5 + [k_l * c_sem], dim=1)
        del ctx_mass, packed_in
    else:
        sums = [t.new_zeros((n_bev, t.size(1))).index_add_(0, bev_idx, t) for t in terms]
    del terms
    w_acc, wz_acc, wz2_acc, vf_acc, vo_acc, sem_sum = sums
    bev_vis = bev_c.view(ny, nx, c_ctx).permute(2, 0, 1).unsqueeze(0)
    if fused:
        bev_vis = bev_vis.contiguous()
    hc = p_l / (p_l + 0.02)
    pk = ((hc[:, None] * basis_h)[:, :, None] * q_l[:, None, :]).reshape(-1, k_l * c_sem)
    sem_max = pillar_amax(bev_idx, pk, n_bev)

    w_tot = w_acc.sum(dim=1, keepdim=True) + tau
    den = w_acc + tau
    mass_k = w_acc / w_tot
    conf_k = w_acc / den
    zm = wz_acc / den
    # NaN-safe sqrt gradient on empty pillars!
    zs = conf_k * ((wz2_acc / den - zm.square()).clamp_min(0.0) + 1e-6).sqrt()
    vf_k = torch.log1p(vf_acc * 2.0)
    vo_k = torch.log1p(vo_acc * 2.0)
    phys_k = torch.stack((mass_k, zm, zs, vf_k, vo_k), dim=-1)
    sem_m = sem_sum.view(n_bev, k_l, c_sem) / den.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, k_l, c_sem)
    packed = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(ny, nx, k_l, 39)
    return bev_vis, packed.permute(2, 3, 0, 1).contiguous().view(1, k_l * 39, ny, nx)


def ray_project_3d_to_2d_geo_corr_loss(s_vis_log, occ_logits_3d, depth_prob, pts_ego,
                                       grid_config, num_sem_classes=17, top_k=6,
                                       min_mass=0.05, weight=0.15):
    """Training-only `I -.-> C` ray-projected 3D-to-2D geometric error correction (zero infer cost)."""
    with torch.no_grad():
        n, d, h, w = depth_prob.shape
        hw = h * w
        k = min(int(top_k), d)
        p_top, idx_top = depth_prob.float().topk(k, dim=1)
        pts_s = pts_ego.view(n, d, hw, 3).gather(1, idx_top.view(n, k, hw, 1).expand(-1, -1, -1, 3))
        x0, _, dx = grid_config['x']
        y0, _, dy = grid_config['y']
        z0, _, dz = grid_config['z']
        nx, ny, nz = occ_logits_3d.shape[1], occ_logits_3d.shape[2], occ_logits_3d.shape[3]
        ix = ((pts_s[..., 0] - x0) / dx).floor().long()
        iy = ((pts_s[..., 1] - y0) / dy).floor().long()
        iz = ((pts_s[..., 2] - z0) / dz).floor().long()
        valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
        b = occ_logits_3d.shape[0]
        if n % b:
            raise ValueError('Expected scene-major cameras for training reprojection')
        batch = torch.arange(n,device=ix.device)[:,None,None] // (n//b)
        # Gather the queried logits before normalizing instead of materializing
        # another full B x X x Y x Z x 18 volume.
        picked = occ_logits_3d.detach()[batch, ix.clamp(0, nx - 1), iy.clamp(0, ny - 1), iz.clamp(0, nz - 1)]
        sampled = F.softmax(picked.float(), dim=-1)[..., :num_sem_classes]
        num = (sampled * (p_top.view(n, k, hw) * valid.float()).unsqueeze(-1)).sum(dim=1)
        mass = num.sum(dim=-1)
        ok = mass > float(min_mass)
    if not bool(ok.any().item()):
        return s_vis_log.sum() * 0.0
    q_tgt = (num[ok] / mass[ok].unsqueeze(-1).clamp_min(1e-6)).clamp_min(1e-6)
    log_p = F.log_softmax(s_vis_log.permute(0, 2, 3, 1).reshape(n, hw, num_sem_classes)[ok].float(), dim=-1)
    return float(weight) * F.kl_div(log_p, q_tgt, reduction='batchmean')


class _ResBlock2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c, momentum=0.05),
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class PriorOccV6UnifiedNet(nn.Module):
    """Mechanism 2b + 3: Single-Pass Visual-Geo-Temporal Bayesian Fusion + Sparse Taylor Occ Net.

    Key properties:
      - ONE single forward pass through the spatial trunk (NO GeoProbe, NO DualBN, NO 2-pass training!)
      - NEVER blindfolds `bev_vis` (`64`-ch) even under total 2D semantic corruption
      - Closed-form Bayesian consistency & belief revision (`r_scene * r_loc` + optional `t-1` revision)
      - Complexity-gated high-res VRU detail + train/eval-consistent sparse continuous-Z Taylor decoder
      - Exact invariance (`diff == 0.0`) when `use_sem_prior=False` or `sem_m == sem_p == 0`!
    """

    def __init__(self, vis_dim=64, k_layers=4, c=32, out_c=64, nz=16, num_classes=18,
                 use_sem_prior=True, use_bayesian_rev=True, use_hi_detail=True,
                 use_sparse_taylor=True, active_thresh=0.01, vbasis=None, z_range=(-1.0, 5.4)):
        super().__init__()
        self.vis_dim = int(vis_dim)
        self.k_layers = int(k_layers)
        self.c = int(c)
        self.out_c = int(out_c)
        self.nz = int(nz)
        self.num_classes = int(num_classes)
        self.use_sem_prior = bool(use_sem_prior)
        self.use_bayesian_rev = bool(use_bayesian_rev)
        self.use_hi_detail = bool(use_hi_detail)
        self.use_sparse_taylor = bool(use_sparse_taylor)
        self.active_thresh = float(active_thresh)
        self.log17 = math.log(17.0)
        self.vbasis = vbasis if vbasis is not None else LearnableVerticalBasis(k_layers, nz, z_range)

        # Single-pass visual-geometric-visibility trunk
        vg_in = vis_dim + k_layers * 5 + 3
        self.stem_vg = nn.Sequential(
            nn.Conv2d(vg_in, c, 1, bias=False), nn.BatchNorm2d(c, momentum=0.05), nn.SiLU(),
        )
        self.b1 = _ResBlock2d(c)
        self.b2 = _ResBlock2d(c)
        self.b3 = _ResBlock2d(c)
        self.vg2 = nn.Conv2d(k_layers * 5, c, 1)
        self.vg1 = nn.Conv2d(k_layers * 5, c, 1)
        nn.init.zeros_(self.vg2.weight); nn.init.zeros_(self.vg2.bias)
        nn.init.zeros_(self.vg1.weight); nn.init.zeros_(self.vg1.bias)

        # Visual-geometric 3D pillar semantic distribution head (supervised by Occ3D GT!)
        if self.use_sem_prior:
            self.p_vg_head = nn.Conv2d(c, k_layers * 17, 1)
            # Semantic evidence embedder: [gnd_m(17), elev_m(17), elev_p(17)] = 51 -> c
            self.sem_embed = nn.Sequential(
                nn.Conv2d(51, c, 1, bias=False), nn.BatchNorm2d(c, momentum=0.05),
            )
            if self.use_bayesian_rev:
                self.r_loc = nn.Conv2d(4, 1, 1)
                self.r_scene = nn.Linear(4, 1)
                self.r_temp = nn.Conv2d(4, 1, 1)
                nn.init.zeros_(self.r_loc.weight); nn.init.constant_(self.r_loc.bias, 2.0)
                nn.init.zeros_(self.r_scene.weight); nn.init.constant_(self.r_scene.bias, 2.0)
                nn.init.zeros_(self.r_temp.weight); nn.init.constant_(self.r_temp.bias, 0.5)

        if self.use_hi_detail:
            self.hi_gate = nn.Conv2d(2, 1, 1)
            nn.init.zeros_(self.hi_gate.weight); nn.init.constant_(self.hi_gate.bias, -1.0)
            self.hi_dw = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
            self.hi_pw = nn.Conv2d(c, c, 1, bias=False)
            self.hi_bn = nn.BatchNorm2d(c, momentum=0.05)

        self.fuse = nn.Sequential(
            nn.Conv2d(c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c, momentum=0.05), nn.SiLU(),
        )

        # Single primary 3D Occ decoder: full-rank per-Z + sparse O(K) continuous-Z Taylor
        self.head = nn.Linear(out_c, nz * num_classes)
        self.k_proj = nn.Linear(out_c, k_layers * 8)
        self.k_mlp = nn.Sequential(nn.Linear(8 + 5, 16), nn.SiLU(), nn.Linear(16, 2 * num_classes))
        nn.init.zeros_(self.k_mlp[-1].weight); nn.init.zeros_(self.k_mlp[-1].bias)

    def _safe_cos(self, a, b, dim=1):
        na = (a.square().sum(dim=dim, keepdim=True) + 1e-8).sqrt()
        nb = (b.square().sum(dim=dim, keepdim=True) + 1e-8).sqrt()
        return (a * b).sum(dim=dim, keepdim=True) / (na * nb)

    def forward(self, bev_vis, layered_k4, *, hist_layered=None, return_aux=False):
        # End the lifetime of all BEV alignment and gating temporaries before
        # allocating 200x200x16x18 logits. Keep autograd's own saved tensors.
        hb, pp, aux = self._encode_bev(bev_vis, layered_k4, hist_layered, return_aux)
        phi, basis = self.vbasis.phi_and_taylor_basis()
        logits = self._decode_bev(hb, pp, basis)
        if not return_aux:
            return logits
        aux['phi'] = phi
        return logits, aux

    def _encode_bev(self, bev_vis, layered_k4, hist_layered, return_aux):
        b, c_tot, ny, nx = layered_k4.shape
        lg = layered_k4.float().view(b, self.k_layers, 39, ny, nx)
        phys_k = lg[:, :, :5]
        sem_m = lg[:, :, 5:22].clamp_min(0.0)
        sem_p = lg[:, :, 22:39].clamp_min(0.0)
        phys = phys_k.reshape(b, self.k_layers * 5, ny, nx)
        polar = _polar_ray_coords(ny, nx, bev_vis.device, dtype=torch.float32).expand(b, -1, -1, -1)

        # Single pass, with an ungated visual input.
        s0 = self.stem_vg(torch.cat((bev_vis.float(), phys, polar), dim=1))
        p1 = self.b1(s0)
        p2 = self.b2(F.avg_pool2d(p1, 2, ceil_mode=True))
        p3 = self.b3(F.avg_pool2d(p2, 2, ceil_mode=True))
        vg2_m = 1.0 + torch.tanh(self.vg2(F.avg_pool2d(phys, 2, ceil_mode=True)))
        vg1_m = 1.0 + torch.tanh(self.vg1(phys))
        u2 = p2 + vg2_m * F.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + vg1_m * F.interpolate(u2, size=(ny, nx), mode='bilinear', align_corners=False)

        # Unified closed-form Bayesian consistency & belief revision (global + local + temporal)
        p_vg_log = None
        r_scene_logit = None
        r_loc_logit = None
        r_eff_mean = None
        w_pil = phys_k[:, :, 0].sum(dim=1, keepdim=True)  # [B, 1, Y, X]
        k_sem_ex = torch.zeros_like(w_pil)

        if self.use_sem_prior:
            p_vg_log = self.p_vg_head(u1).view(b, self.k_layers, 17, ny, nx)
            p_vg_prob = F.softmax(p_vg_log.detach(), dim=2)
            pv_pil = p_vg_prob.mean(dim=1)  # [B, 17, Y, X]

            s_mass_k = sem_m.sum(dim=2, keepdim=True)
            s_mass_p = s_mass_k.sum(dim=1)
            has_sem = (s_mass_p > 1e-4).float()
            q_pil = sem_m.sum(dim=1) / s_mass_p.clamp_min(1e-4)

            if self.use_bayesian_rev:
                mass_r = (s_mass_p / (w_pil + 0.05)).clamp(0.0, 2.0)
                ent = -(q_pil * q_pil.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / self.log17
                cos_vq = self._safe_cos(pv_pil, q_pil, dim=1)
                l1_vq = (pv_pil - q_pil).abs().sum(dim=1, keepdim=True)
                agree = torch.cat((mass_r, ent, cos_vq, l1_vq), dim=1)
                r_loc_logit = self.r_loc(agree)
                w_sc = w_pil.sum(dim=(2, 3)).clamp_min(1e-4)
                agree_sc = (agree * w_pil).sum(dim=(2, 3)) / w_sc
                r_scene_logit = self.r_scene(agree_sc)
                r_sc = torch.sigmoid(2.5 * r_scene_logit).view(b, 1, 1, 1)
                r_lc = torch.sigmoid(2.0 * r_loc_logit)
                r_eff = r_sc * r_lc * has_sem  # exact 0.0 when semantics are absent!
                r_eff_mean = r_eff.mean()

                # Optional closed-loop temporal belief revision using geometry-verified t-1 semantics
                if hist_layered is not None:
                    hl = hist_layered.float().view(b, self.k_layers, 39, ny, nx)
                    hm = hl[:, :, 5:22].clamp_min(0.0)
                    hp = hl[:, :, 22:39].clamp_min(0.0)
                    hm_p = hm.sum(dim=1)
                    h_mass = hm_p.sum(dim=1, keepdim=True)
                    h_prob = hm_p / h_mass.clamp_min(1e-4)
                    cos_vh = self._safe_cos(pv_pil, h_prob, dim=1)
                    l1_vh = (pv_pil - h_prob).abs().sum(dim=1, keepdim=True)
                    mr_h = (h_mass / (w_pil + 0.05)).clamp(0.0, 2.0)
                    ent_h = -(h_prob * h_prob.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / self.log17
                    r_t = torch.sigmoid(self.r_temp(torch.cat((cos_vh, l1_vh, ent_h, mr_h), dim=1)))
                    r_t = r_t * (h_mass > 1e-4).float()
                    wt = r_eff.unsqueeze(1)
                    wt_h = ((1.0 - r_eff) * r_t).unsqueeze(1)
                    sem_m_use = wt * sem_m + wt_h * hm
                    sem_p_use = wt * sem_p + wt_h * hp
                else:
                    wt = r_eff.unsqueeze(1)
                    sem_m_use = wt * sem_m
                    sem_p_use = wt * sem_p
            else:
                sem_m_use, sem_p_use = sem_m, sem_p
                r_eff = has_sem
                r_eff_mean = has_sem.mean()

            gnd_m = sem_m_use[:, 0]
            elev_m = sem_m_use[:, 1:].mean(dim=1)
            elev_p = sem_p_use[:, 1:].amax(dim=1)
            s_feat = self.sem_embed(torch.cat((gnd_m, elev_m, elev_p), dim=1))
            u1 = F.silu(u1 + s_feat)
            k_sem_ex = (sem_p_use[:, 1:] - sem_m_use[:, 1:]).clamp_min(0.0).amax(dim=(1, 2)).unsqueeze(1).clamp(0.0, 1.0)

        if self.use_hi_detail:
            m_k = phys_k[:, :, 0].clamp(0.0, 1.0)
            k_geo = (phys_k[:, :, 2].sum(dim=1, keepdim=True) * 2.5
                     + (m_k * (1.0 - m_k)).sum(dim=1, keepdim=True) * 2.0).clamp(0.0, 1.0)
            a_hi = torch.sigmoid(self.hi_gate(torch.cat((k_geo, k_sem_ex), dim=1)))
            u1 = u1 + a_hi * F.silu(self.hi_bn(self.hi_pw(self.hi_dw(s0))))

        hb = self.fuse(u1).permute(0, 2, 3, 1)  # [B, Y, X, out_c]
        pp = phys_k.permute(0, 3, 4, 1, 2)  # [B, Y, X, K, 5]
        aux = None
        if return_aux:
            aux = dict(p_vg_log=p_vg_log, r_scene_logit=r_scene_logit, r_loc_logit=r_loc_logit,
                       r_eff_mean=r_eff_mean, sem_m=sem_m, w_pil=w_pil)
        return hb, pp, aux

    def _decode_bev(self, hb, pp, basis):
        b, ny, nx, _ = hb.shape
        out = self.head(hb).view(b, ny, nx, self.nz, self.num_classes)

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
                z_res = torch.matmul(basis, torch.cat((k0 - zm * k1, k1), dim=1))
                if torch.is_grad_enabled():
                    out_f = out_f.index_add(0, act, z_res)
                else:
                    out_f.index_add_(0, act, z_res)
            logits = out_f.view(b, ny, nx, self.nz, self.num_classes).permute(0, 2, 1, 3, 4)
        else:
            kf = self.k_proj(hb).view(b, ny, nx, self.k_layers, 8)
            k0, k1 = self.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
            zm = pp[..., 1].clamp(0.0, 1.0).unsqueeze(-1)
            ab = torch.cat((k0 - zm * k1, k1), dim=3)
            z_res = torch.matmul(basis, ab.reshape(-1, 2 * self.k_layers, self.num_classes)).view(
                b, ny, nx, self.nz, self.num_classes)
            logits = (out + z_res).permute(0, 2, 1, 3, 4)

        return logits

    def compute_aux_losses(self, aux, labels, mask, w_pvg=0.25, w_rel=0.25):
        """Self-supervised Occ3D-driven losses for `p_vg` and Bayesian consistency gates (zero extra labels)."""
        if not self.use_sem_prior or aux['p_vg_log'] is None:
            z = labels.float().sum() * 0.0
            return dict(loss_v6_pvg=z, loss_v6_rel=z)
        valid = mask.bool() & (labels < 17)
        loss_pvg = aux['p_vg_log'].sum() * 0.0
        if bool(valid.any().item()):
            phi = aux['phi'].detach()
            k_of_z = phi.argmax(dim=-1)  # [NZ]
            idx = valid.nonzero(as_tuple=False)  # [M, 4]: (b, x, y, z)
            k_s = k_of_z.index_select(0, idx[:, 3])
            p_vg_p = aux['p_vg_log'].permute(0, 4, 3, 1, 2)  # [B, X, Y, K, 17]
            pred_v = p_vg_p[idx[:, 0], idx[:, 1], idx[:, 2], k_s]
            loss_pvg = F.cross_entropy(pred_v.float(), labels[valid].long())

        loss_rel = aux['p_vg_log'].sum() * 0.0
        if self.use_bayesian_rev and aux['r_scene_logit'] is not None:
            # Clean reliability prior: keep positive trust on intact observations
            l_sc = F.binary_cross_entropy_with_logits(aux['r_scene_logit'], torch.full_like(aux['r_scene_logit'], 0.95))
            act = aux['w_pil'] > 0.05
            l_lc = _balanced_bce(aux['r_loc_logit'], torch.full_like(aux['r_loc_logit'], 0.95), act)
            loss_rel = 0.5 * (l_sc + l_lc)
        return dict(loss_v6_pvg=w_pvg * loss_pvg, loss_v6_rel=w_rel * loss_rel)
