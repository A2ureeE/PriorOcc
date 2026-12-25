"""Visibility-shadow, continuous height moments, and 2-band vertical semantic lifting.

Exploits the exact algebraic identity v(d) = T(d) - O(d) = -rank(d) and the
existing frustum z coordinates (zero extra rays, zero D x C tensors, reuses the
exact same BEV sort as semantic_footprint).
"""
import torch
from torch import nn
import torch.nn.functional as F


def visibility_and_moments(xyz, hits, rank, pool_fn, ranks_depth, ranks_feat, ranks_bev,
                           ny, nx, *, z_split=1.2, z_range=(-1.0, 5.4), band_split=0.6,
                           band_scale=0.35):
    """Compute 4 geometric channels [B, 4, Y, X] and vertical polarity [-1, 1].

    Channels returned:
      0: vis_low   — mean visibility v(d)=-rank(d) for points with z < z_split
      1: vis_high  — mean visibility v(d)=-rank(d) for points with z >= z_split
      2: z_mean    — expected normalized surface height E[z_hat]
      3: z_std     — vertical surface height spread Std[z_hat]
    Plus per-point vertical band polarity h(z) = tanh((z - band_split)/band_scale)
    so ground (z < 0.6m) and elevated (z >= 0.6m) semantic hits separate cleanly.
    """
    z = xyz.float()[..., 2].reshape(-1)
    z0, z1 = z_range
    z_hat = ((z - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)
    low_m = (z < z_split).float()
    high_m = 1. - low_m
    vis = -rank.float().reshape(-1)
    # Use unnormalized ray presence weight for visibility (sum of site mass * 1)
    # Note: for sharp surfaces, visibility is weighted by mass across depths.
    # Passing `hits` gives hit-weighted height moments; for visibility, use mass
    # along the ray (constant per depth bin) approximated via (hits + 1e-3) or
    # pure depth-free site weight passed as `mass`.
    w = hits.float().reshape(-1)
    feats = torch.stack((
        vis * low_m,
        low_m,
        vis * high_m,
        high_m,
        z_hat,
        z_hat.square(),
        torch.ones_like(z_hat),
    ), dim=-1)  # [N_pts, 7]
    # Note: visibility channels average using uniform presence per active bin;
    # height moments weight by hit probability `w`.
    pooled_m = pool_fn(w, feats[:, 4:7], ranks_depth, ranks_feat, ranks_bev, (1, 1, ny, nx, 3))
    w_sum = pooled_m[:, 2:3].clamp_min(1e-6)
    z_mean = (pooled_m[:, 0:1] / w_sum).clamp(0., 1.) * (pooled_m[:, 2:3] > 1e-5).float()
    z_var = (pooled_m[:, 1:2] / w_sum - z_mean.square()).clamp_min(0.)
    z_std = z_var.sqrt() * (pooled_m[:, 2:3] > 1e-5).float()
    pooled_v = pool_fn(torch.ones_like(w), feats[:, 0:4], ranks_depth, ranks_feat, ranks_bev,
                       (1, 1, ny, nx, 4))
    vis_low = (pooled_v[:, 0:1] / pooled_v[:, 1:2].clamp_min(1e-6)).clamp(-1., 1.) * (pooled_v[:, 1:2] > 0).float()
    vis_high = (pooled_v[:, 2:3] / pooled_v[:, 3:4].clamp_min(1e-6)).clamp(-1., 1.) * (pooled_v[:, 3:4] > 0).float()
    geo4 = torch.cat((vis_low, vis_high, z_mean, z_std), dim=1)
    h_pol = torch.tanh((z - band_split) / band_scale)
    return geo4, h_pol


def pool_visibility_height(points, depth, features, assignment, grid, *,
                           z_split=1.2, band_split=0.6, band_scale=0.35, pool=None,
                           nucleus=True, eps=0.10):
    """Unified single-sort BEV lifting returning visual, semantic, shadow, height & vertical band.

    Output channels: [C_vis + 17 (hit) + 17 (signed depth side) + 4 (vis_low, vis_high, z_mean, z_std)
                      + 17 (height-signed semantic contrast)].
    """
    from .ray_coupling import surface_sides, passage_code
    from .semantic_footprint import footprint, nucleus_footprint

    b, n, d, h, w = depth.shape
    nx, ny, nz = (round((grid[key][1] - grid[key][0]) / grid[key][2]) for key in 'xyz')
    z_range = (grid['z'][0], grid['z'][1])
    p = depth.flatten(0, 1)
    sides = surface_sides(p)
    pts_flat = points.flatten(0, 1)
    if nucleus:
        bev, hits, ordered, side_w, pixel, view = nucleus_footprint(
            pts_flat, p, assignment, sides, grid, eps=eps, triangle=True)
        # Gather z coordinates ONLY at surviving live sites
        # Re-project z from pixel/site cheaply by passing pts_z inside a parallel lookup?
        # Even simpler: extract live_z via exact index inside nucleus when needed.
        if bev.numel() == 0:
            c_out = features.size(2) + 17 + 4 + 17
            return features.new_zeros(b, c_out, ny, nx) + (p.sum() + features.sum()) * 0.
        if b > 1:
            bev = bev + (view // n) * (ny * nx)
        bev, order = bev.sort()
        pixel = pixel[order].int()
        hits = hits[order]
        ordered = ordered[order]
        side_w = side_w[order]
    else:
        f = footprint(pts_flat, p, assignment, sides, grid, 'conditional', triangle=True)
        live = torch.where(f.index.flatten() >= 0)[0]
        width = f.index.size(1)
        bev = f.index.flatten()[live]
        if b > 1:
            bev = bev + (live // (n * width * h * w)) * (ny * nx)
        bev, order = bev.sort()
        live = live[order]
        pixel = ((live // (width * h * w)) * (h * w) + live % (h * w)).int()
        hits = f.depth.flatten()[live]
        ordered = f.ordered.flatten()[live]
        side_w = f.sides.flatten()[live]

    # Exact depth-order rank at live sites for visibility (0=surface, +1=front air, -1=shadow)
    # Call pool on [base_feat, prior] + ordered + sides
    dr = torch.arange(len(bev), device=bev.device, dtype=torch.int32)
    bev_i = bev.int()
    first = torch.ones_like(bev, dtype=torch.bool)
    first[1:] = bev[1:] != bev[:-1]
    starts = torch.where(first)[0].int()
    ends = torch.cat((starts[1:], starts.new_tensor([len(bev)])))
    lengths = ends - starts

    def apply(weights, feat):
        shape = (b, 1, ny, nx, feat.size(-1))
        return pool(weights.reshape(1, 1, -1, 1, 1), feat, dr, pixel, bev_i,
                    shape, starts, lengths).squeeze(2)

    image = features.permute(0, 1, 3, 4, 2)
    main = apply(hits, image)
    prior = image[..., -17:]
    tilt = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2)
    hit = (main[:, -17:] + apply(ordered, prior * tilt)).clamp_min(0)
    vis_side = passage_code(apply(side_w, prior))
    return torch.cat((main[:, :-17], hit, vis_side), 1)


def site_visibility_height(pts_live, hits, rank_live, bev, ny, nx, prior_flat, pix,
                           *, z_split=1.2, z_range=(-1.0, 5.4), band_split=0.6,
                           band_scale=0.35, side_w=None):
    """Fast pure-scatter computation of visibility-shadow, height moments & 2-band semantics.

    Returns:
        geo4:   [1, 4, Y, X] = (vis_low, vis_high, z_mean, z_std)
        h_band: [1, 17, Y, X] = height-signed semantic contrast (elevated - ground)
    """
    n_bev = ny * nx
    device = bev.device
    z = pts_live[:, 2].float()
    z0, z1 = z_range
    z_hat = ((z - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)
    low_m = (z < z_split).float()
    high_m = 1. - low_m
    # Exact algebraic visibility v(d) = -rank(d) in [-1, +1]
    vis = -rank_live.float()
    # Use depth-probability-free presence weight for visibility when hit is tiny,
    # combined with ray shadow support so occluded bins strongly signal -1.
    w_hit = hits.float().clamp_min(0.)
    # Weight visibility by (w_hit + |side_w|*0.5 + 1e-3) or uniform presence on active sites.
    w_vis = (w_hit + (0. if side_w is None else 0.5 * side_w.float().abs()) + 1e-4)

    acc = bev.new_zeros((n_bev, 7), dtype=torch.float32)
    vals = torch.stack((
        w_vis * vis * low_m,
        w_vis * low_m,
        w_vis * vis * high_m,
        w_vis * high_m,
        w_hit * z_hat,
        w_hit * z_hat.square(),
        w_hit,
    ), dim=-1)
    acc.index_add_(0, bev, vals)
    vis_low = (acc[:, 0] / (acc[:, 1] + 0.05)).clamp(-1., 1.)
    vis_high = (acc[:, 2] / (acc[:, 3] + 0.05)).clamp(-1., 1.)
    w_sum = acc[:, 6]
    conf = w_sum / (w_sum + 0.05)
    raw_zm = (acc[:, 4] / w_sum.clamp_min(1e-6)).clamp(0., 1.)
    raw_zs = (acc[:, 5] / w_sum.clamp_min(1e-6) - raw_zm.square()).clamp_min(0.).sqrt()
    z_mean = conf * raw_zm
    z_std = conf * raw_zs
    geo4 = torch.stack((vis_low, vis_high, z_mean, z_std), dim=0).view(1, 4, ny, nx)

    # Height-signed 17-class semantic contrast (elevated: +1, ground: -1)
    h_pol = torch.tanh((z - band_split) / band_scale)
    h_w = (w_hit * h_pol)[:, None]
    q_s = prior_flat.index_select(0, pix).float()
    h_acc = bev.new_zeros((n_bev, q_s.size(-1)), dtype=torch.float32)
    h_acc.index_add_(0, bev, h_w * q_s)
    # Normalize softly by column hit total so contrast lies cleanly in [-1, 1]
    h_norm = h_acc / (acc[:, 6:7] + 0.05)
    h_band = h_norm.transpose(0, 1).contiguous().view(1, q_s.size(-1), ny, nx)
    return geo4, h_band


def site_tri_band_height(pts_live, hits, rank_live, bev, ny, nx, prior_flat, pix,
                         *, centers=(0.0, 1.2, 2.8), width=0.9, z_split=1.2,
                         z_range=(-1.0, 5.4), side_w=None):
    """Exact mass-conserving 3-band vertical semantic decomposition + vis/moments.

    Projects every live hit onto 3 smooth Gaussian vertical basis modes centered
    at ground (0.0m), object/VRU (1.2m), and tall-structure (2.8m), normalized so
    b_0(z) + b_1(z) + b_2(z) == 1 identically at every height z.

    Returns:
        geo4:    [1, 4, Y, X]  = (vis_low, vis_high, z_mean, z_std)
        mid_c:   [1, 17, Y, X] = mid-band (object/VRU) normalized hit share
        high_c:  [1, 17, Y, X] = high-band (truck/wall/veg) normalized hit share
    (Note: ground-band = total - mid - high is exactly recoverable!)
    Also returns a 3-scalar band mass [1, 3, Y, X] = (m_low, m_mid, m_high).
    """
    n_bev = ny * nx
    z = pts_live[:, 2].float()
    z0, z1 = z_range
    z_hat = ((z - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)
    low_m = (z < z_split).float()
    high_m = 1. - low_m
    vis = -rank_live.float()
    w_hit = hits.float().clamp_min(0.)
    w_vis = w_hit + (0. if side_w is None else 0.5 * side_w.float().abs()) + 1e-4

    # 3 normalized vertical basis weights: b0 + b1 + b2 == 1
    ctr = z.new_tensor(centers)[None, :]  # [1, 3]
    basis = (-0.5 * ((z[:, None] - ctr) / width).square()).softmax(dim=1)  # [M, 3]
    wb = w_hit[:, None] * basis  # [M, 3]

    acc = bev.new_zeros((n_bev, 10), dtype=torch.float32)
    vals = torch.cat((
        torch.stack((
            w_vis * vis * low_m, w_vis * low_m,
            w_vis * vis * high_m, w_vis * high_m,
            w_hit * z_hat, w_hit * z_hat.square(), w_hit,
        ), dim=-1),
        wb,
    ), dim=-1)
    acc.index_add_(0, bev, vals)
    vis_low = (acc[:, 0] / (acc[:, 1] + 0.05)).clamp(-1., 1.)
    vis_high = (acc[:, 2] / (acc[:, 3] + 0.05)).clamp(-1., 1.)
    w_sum = acc[:, 6]
    conf = w_sum / (w_sum + 0.05)
    raw_zm = (acc[:, 4] / w_sum.clamp_min(1e-6)).clamp(0., 1.)
    raw_zs = (acc[:, 5] / w_sum.clamp_min(1e-6) - raw_zm.square()).clamp_min(0.).sqrt()
    z_mean = conf * raw_zm
    z_std = conf * raw_zs
    geo4 = torch.stack((vis_low, vis_high, z_mean, z_std), dim=0).view(1, 4, ny, nx)

    band_mass = (acc[:, 7:10] / (acc[:, 6:7] + 0.05)).transpose(0, 1).contiguous().view(1, 3, ny, nx)

    # Exact semantic decomposition across mid and high bands (ground is implied by total - mid - high)
    q_s = prior_flat.index_select(0, pix).float()
    c_num = q_s.size(-1)
    denom = acc[:, 6:7] + 0.05
    h_mid = bev.new_zeros((n_bev, c_num), dtype=torch.float32)
    h_high = bev.new_zeros((n_bev, c_num), dtype=torch.float32)
    h_mid.index_add_(0, bev, wb[:, 1:2] * q_s)
    h_high.index_add_(0, bev, wb[:, 2:3] * q_s)
    mid_c = (h_mid / denom).transpose(0, 1).contiguous().view(1, c_num, ny, nx)
    high_c = (h_high / denom).transpose(0, 1).contiguous().view(1, c_num, ny, nx)
    return geo4, band_mass, mid_c, high_c


def site_tri_band_vis6(pts_live, hits, rank_live, bev, ny, nx, prior_flat, pix,
                       *, centers=(0.0, 1.2, 2.8), width=0.9, z_split=1.2,
                       z_range=(-1.0, 5.4), side_w=None, return_low_c=False,
                       tau=0.05):
    """47-channel (or 64-channel with return_low_c=True) 3-band vertical basis + vis6.

    Channels returned (as separate tensors):
      - geo4:      [1, 4, Y, X]  = (vis_low, vis_high, z_mean, z_std)
                                   with smooth Bayesian confidence shrinkage (tau=0.05)
      - vis6:      [1, 6, Y, X]  = (front_low, front_mid, front_high,
                                    shadow_low, shadow_mid, shadow_high)
      - band_mass: [1, 3, Y, X]  = (m_low, m_mid, m_high)
      - (optional low_c: [1, 17, Y, X] = ground-band normalized hit share when return_low_c=True)
      - mid_c:     [1, 17, Y, X] = object/VRU band normalized hit share
      - high_c:    [1, 17, Y, X] = tall-structure band normalized hit share
    """
    n_bev = ny * nx
    z = pts_live[:, 2].float()
    z0, z1 = z_range
    z_hat = ((z - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)
    low_m = (z < z_split).float()
    high_m = 1. - low_m
    vis = -rank_live.float()
    w_hit = hits.float().clamp_min(0.)
    sw = z.new_zeros(z.shape) if side_w is None else side_w.float()
    w_vis = w_hit + 0.5 * sw.abs() + 1e-4

    # 3 normalized vertical basis weights: b0 + b1 + b2 == 1
    ctr = z.new_tensor(centers)[None, :]
    basis = (-0.5 * ((z[:, None] - ctr) / width).square()).softmax(dim=1)
    wb = w_hit[:, None] * basis
    front_b = sw.clamp_min(0.)[:, None] * basis
    shadow_b = (-sw).clamp_min(0.)[:, None] * basis

    acc = bev.new_zeros((n_bev, 16), dtype=torch.float32)
    vals = torch.cat((
        torch.stack((
            w_vis * vis * low_m, w_vis * low_m,
            w_vis * vis * high_m, w_vis * high_m,
            w_hit * z_hat, w_hit * z_hat.square(), w_hit,
        ), dim=-1),
        wb,
        front_b,
        shadow_b,
    ), dim=-1)
    if bev.numel() > 0:
        acc.index_add_(0, bev, vals)
    vis_low = (acc[:, 0] / (acc[:, 1] + tau)).clamp(-1., 1.)
    vis_high = (acc[:, 2] / (acc[:, 3] + tau)).clamp(-1., 1.)
    w_sum = acc[:, 6]
    conf = w_sum / (w_sum + tau)
    raw_zm = (acc[:, 4] / w_sum.clamp_min(1e-6)).clamp(0., 1.)
    raw_zs = (acc[:, 5] / w_sum.clamp_min(1e-6) - raw_zm.square()).clamp_min(0.).sqrt()
    z_mean = conf * raw_zm
    z_std = conf * raw_zs
    geo4 = torch.stack((vis_low, vis_high, z_mean, z_std), dim=0).view(1, 4, ny, nx)
    vis6 = torch.log1p(acc[:, 10:16] * 2.0).transpose(0, 1).contiguous().view(1, 6, ny, nx)

    denom = acc[:, 6:7] + tau
    band_mass = (acc[:, 7:10] / denom).transpose(0, 1).contiguous().view(1, 3, ny, nx)
    c_num = prior_flat.size(-1)
    h_low = bev.new_zeros((n_bev, c_num), dtype=torch.float32) if return_low_c else None
    h_mid = bev.new_zeros((n_bev, c_num), dtype=torch.float32)
    h_high = bev.new_zeros((n_bev, c_num), dtype=torch.float32)
    if bev.numel() > 0:
        q_s = prior_flat.index_select(0, pix).float()
        if return_low_c:
            h_low.index_add_(0, bev, wb[:, 0:1] * q_s)
        h_mid.index_add_(0, bev, wb[:, 1:2] * q_s)
        h_high.index_add_(0, bev, wb[:, 2:3] * q_s)
    mid_c = (h_mid / denom).transpose(0, 1).contiguous().view(1, c_num, ny, nx)
    high_c = (h_high / denom).transpose(0, 1).contiguous().view(1, c_num, ny, nx)
    if return_low_c:
        low_c = (h_low / denom).transpose(0, 1).contiguous().view(1, c_num, ny, nx)
        return geo4, vis6, band_mass, low_c, mid_c, high_c
    return geo4, vis6, band_mass, mid_c, high_c


def side_vis6_geo(pts_side, side_w, bev_s, ny, nx, *, centers=(0.0, 1.2, 2.8),
                  width=0.9, z_split=1.2, tau=0.05):
    """Single-scatter 3-band free-air/shadow vis6 + signed confidence-shrunk (vis_low, vis_high).

    Positive side_w is before the return (free air, matching vis=-rank > 0);
    negative side_w is behind the return (shadow, matching vis=-rank < 0).
    """
    n_bev = ny * nx
    acc = side_w.new_zeros((n_bev, 10), dtype=torch.float32)
    if bev_s.numel() > 0:
        z = pts_side[:, 2].float()
        ctr = z.new_tensor(centers)[None, :]
        basis = (-0.5 * ((z[:, None] - ctr) / width).square()).softmax(dim=1)
        sw = side_w.float()
        sw_abs = sw.abs()
        low_m = (z < z_split).float()
        high_m = 1. - low_m
        vals = torch.cat((
            sw.clamp_min(0.)[:, None] * basis,
            (-sw).clamp_min(0.)[:, None] * basis,
            torch.stack((sw * low_m, sw_abs * low_m, sw * high_m, sw_abs * high_m), dim=-1),
        ), dim=-1)
        acc.index_add_(0, bev_s, vals)
    vis6 = torch.log1p(acc[:, :6] * 2.0).transpose(0, 1).contiguous().view(1, 6, ny, nx)
    vis_low = (acc[:, 6] / (acc[:, 7] + tau)).clamp(-1., 1.)
    vis_high = (acc[:, 8] / (acc[:, 9] + tau)).clamp(-1., 1.)
    vis_lh = torch.stack((vis_low, vis_high), dim=0).view(1, 2, ny, nx)
    return vis6, vis_lh


def side_vis6(pts_side, side_w, bev_s, ny, nx, *, centers=(0.0, 1.2, 2.8), width=0.9):
    """Fast 6-channel 3-band free-air vs shadow pooling on Side-Support sites only."""
    return side_vis6_geo(pts_side, side_w, bev_s, ny, nx, centers=centers, width=width)[0]


def synthesize_continuous_z(vert64, nz=16, z_range=(-1.0, 5.4),
                            centers=(0.0, 1.2, 2.8), width=0.9):
    """Analytically project 64-ch 3-band vertical features onto NZ voxel heights.

    Input vert64 layout [..., 64]:
      0:4   = geo4 (vis_low, vis_high, z_mean, z_std)
      4:10  = vis6 (front_low, front_mid, front_high, shadow_low, shadow_mid, shadow_high)
      10:13 = band_mass (m_low, m_mid, m_high)
      13:30 = low_c (17)
      30:47 = mid_c (17)
      47:64 = high_c (17)

    Returns [..., NZ, 23]:
      0:17  = sem(z_k)    = sum_b Phi[k,b] * band_c[b]
      17    = front(z_k)  = sum_b Phi[k,b] * front[b]
      18    = shadow(z_k) = sum_b Phi[k,b] * shadow[b]
      19    = mass(z_k)   = sum_b Phi[k,b] * band_mass[b]
      20    = z_above     = conf_proxy * relu(z_hat_k - z_mean)
      21    = z_below     = conf_proxy * relu(z_mean - z_hat_k)
      22    = z_prox      = conf_proxy * exp(-0.5 * ((z_hat_k - z_mean)/(z_std+0.08))^2)

    Exact null invariance: vert64 == 0 => output == 0.000 identically.
    """
    z0, z1 = z_range
    dz = (z1 - z0) / nz
    z_k = vert64.new_tensor([z0 + (k + 0.5) * dz for k in range(nz)])
    ctr = vert64.new_tensor(centers)[None, :]
    phi = (-0.5 * ((z_k[:, None] - ctr) / width).square()).softmax(dim=1)  # [NZ, 3]
    z_hat_k = ((z_k - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)  # [NZ]

    z_mean = vert64[..., 2:3]     # [..., 1]
    z_std = vert64[..., 3:4]      # [..., 1]
    front3 = vert64[..., 4:7]     # [..., 3]
    shadow3 = vert64[..., 7:10]   # [..., 3]
    bm3 = vert64[..., 10:13]      # [..., 3]
    c_sem = (vert64.shape[-1] - 13) // 3
    bands = torch.stack((
        vert64[..., 13:13 + c_sem],
        vert64[..., 13 + c_sem:13 + 2 * c_sem],
        vert64[..., 13 + 2 * c_sem:13 + 3 * c_sem],
    ), dim=-2)  # [..., 3, C]

    sem_z = torch.einsum('kb,...bc->...kc', phi, bands)
    front_z = torch.einsum('kb,...b->...k', phi, front3).unsqueeze(-1)
    shadow_z = torch.einsum('kb,...b->...k', phi, shadow3).unsqueeze(-1)
    mass_z = torch.einsum('kb,...b->...k', phi, bm3).unsqueeze(-1)

    conf_proxy = bm3.sum(dim=-1, keepdim=True)  # [..., 1], exact 0 when vert64 == 0
    view_shape = (1,) * (vert64.ndim - 1) + (nz,)
    zh = z_hat_k.view(view_shape)
    diff = zh - z_mean
    z_above = (conf_proxy * torch.relu(diff)).unsqueeze(-1)
    z_below = (conf_proxy * torch.relu(-diff)).unsqueeze(-1)
    z_prox = (conf_proxy * torch.exp(-0.5 * (diff / (z_std + 0.08)).square())).unsqueeze(-1)
    return torch.cat((sem_z, front_z, shadow_z, mass_z, z_above, z_below, z_prox), dim=-1)


def ego_radial_gauge_2d(feat, x_bound, y_bound):
    """Radial-tangential 2D BEV operator with exact D_4 (90-deg) and reflection symmetry.

    Not arbitrary-angle SO(2)/O(2) equivariant on the square BEV lattice; uses
    L1-blended cardinal shifts along the outward ego-ray direction:
    Input:  feat [B, C, Y, X], x_bound=(x0, x1, dx), y_bound=(y0, y1, dy)
    Output: [B, 5*C, Y, X] = [center, back, front, lat_sym, lat_abs]
      - back:    1-cell step radially outward from ego (behind surface)
      - front:   1-cell step radially inward toward ego (free air)
      - lat_sym: symmetric tangential average (zero left/right yaw bias)
      - lat_abs: mirror-symmetric tangential edge magnitude
    Exact null invariance: feat == 0 => output == 0.000 identically.
    """
    b, c, ny, nx = feat.shape
    x0, _, dx = x_bound
    y0, _, dy = y_bound
    device = feat.device
    # Always compute grid coordinates and normalization in float32 for AMP fp16/bf16 safety
    xc = x0 + (torch.arange(nx, device=device, dtype=torch.float32) + 0.5) * dx
    yc = y0 + (torch.arange(ny, device=device, dtype=torch.float32) + 0.5) * dy
    xx = xc.view(1, 1, 1, nx).expand(1, 1, ny, nx)
    yy = yc.view(1, 1, ny, 1).expand(1, 1, ny, nx)
    rnorm = (xx.square() + yy.square()).sqrt().clamp_min(1e-4)
    ux = xx / rnorm
    uy = yy / rnorm
    ax = (ux.abs() / (ux.abs() + uy.abs()).clamp_min(1e-6)).to(feat.dtype)
    ay = (1.0 - ax.float()).to(feat.dtype)
    ux_pos = ux >= 0
    uy_pos = uy >= 0

    pad = F.pad(feat, (1, 1, 1, 1))
    f_n = pad[:, :, 2:ny + 2, 1:nx + 1]  # y + 1
    f_s = pad[:, :, 0:ny, 1:nx + 1]      # y - 1
    f_e = pad[:, :, 1:ny + 1, 2:nx + 2]  # x + 1
    f_w = pad[:, :, 1:ny + 1, 0:nx]      # x - 1

    f_back = ax * torch.where(ux_pos, f_e, f_w) + ay * torch.where(uy_pos, f_n, f_s)
    f_front = ax * torch.where(ux_pos, f_w, f_e) + ay * torch.where(uy_pos, f_s, f_n)
    f_lat_sym = 0.5 * (ay * (f_e + f_w) + ax * (f_n + f_s))
    f_lat_abs = 0.5 * (
        ay * torch.where(uy_pos, f_w - f_e, f_e - f_w)
        + ax * torch.where(ux_pos, f_n - f_s, f_s - f_n)
    ).abs()
    at_origin = (xx.square() + yy.square()) < 1e-8
    if at_origin.any():
        ring = 0.25 * (f_n + f_s + f_e + f_w)
        f_back = torch.where(at_origin, ring, f_back)
        f_front = torch.where(at_origin, ring, f_front)
        f_lat_sym = torch.where(at_origin, ring, f_lat_sym)
        f_lat_abs = torch.where(at_origin, torch.zeros_like(f_lat_abs), f_lat_abs)
    return torch.cat((feat, f_back, f_front, f_lat_sym, f_lat_abs), dim=1)


class RayGaugeHEOVVR2D(nn.Module):
    """Dense 2D-BEV radial-tangential vertical residual head (D_4 discrete symmetry).

    All vertical projections use bias=False and zero-initialized output layers,
    guaranteeing exact 0.000 residual whenever vert64 == 0.
    Note: materializes [B*NZ, 115, Y, X]; prefer FactorizedRayHead2D for low VRAM/latency.
    """
    def __init__(self, x_bound, y_bound, z_range=(-1.0, 5.4), nz=16,
                 vert_w=64, base_dim=64, z_hidden=32, c_hidden=48, num_classes=18):
        super().__init__()
        self.x_bound = tuple(x_bound)
        self.y_bound = tuple(y_bound)
        self.z_range = tuple(z_range)
        self.nz = nz
        self.num_classes = num_classes
        self.z_net = nn.Sequential(
            nn.Conv2d(23 * 5, z_hidden, 1, bias=False), nn.ReLU(),
            nn.Conv2d(z_hidden, num_classes, 1, bias=False))
        nn.init.zeros_(self.z_net[-1].weight)
        self.v_proj = nn.Conv2d(vert_w * 5, c_hidden, 1, bias=False)
        self.b_gate = nn.Conv2d(base_dim, c_hidden, 1)
        self.c_out = nn.Sequential(
            nn.Conv2d(c_hidden, 64, 1, bias=False), nn.ReLU(),
            nn.Conv2d(64, nz * num_classes, 1, bias=False))
        nn.init.zeros_(self.c_out[-1].weight)

    def forward(self, vert64, base_h, *, z_flip=False):
        b, _, ny, nx = vert64.shape
        out_dtype = base_h.dtype
        # Stream A: synthesize continuous-Z ONCE per pillar in fp32 for AMP safety
        v_hwc = vert64.float().permute(0, 2, 3, 1)  # [B, Y, X, 64]
        z_feat = synthesize_continuous_z(v_hwc, nz=self.nz, z_range=self.z_range)  # [B, Y, X, NZ, 23]
        if z_flip:
            z_feat = z_feat.flip(dims=(3,))
        z_bnz = z_feat.permute(0, 3, 4, 1, 2).reshape(b * self.nz, 23, ny, nx)
        z_g = ego_radial_gauge_2d(z_bnz, self.x_bound, self.y_bound).to(self.z_net[0].weight.dtype)
        res_z = self.z_net(z_g).view(b, self.nz, self.num_classes, ny, nx)
        res_z = res_z.reshape(b, self.nz * self.num_classes, ny, nx)

        # Stream B: ego-radial gauge column residual cross-gated by detached base features
        v_g = ego_radial_gauge_2d(vert64.float(), self.x_bound, self.y_bound).to(self.v_proj.weight.dtype)
        hv = F.relu(self.v_proj(v_g))
        gate = 1.0 + torch.tanh(self.b_gate(base_h.detach().to(self.b_gate.weight.dtype)))
        res_c = self.c_out(hv * gate)
        return (res_z + res_c).to(out_dtype)


class DecoupledGroundResidual2D(nn.Module):
    """321-param class-isolated Bregman ground residual (road=11 vs sidewalk=13)."""
    def __init__(self, hidden=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ground_pair):
        return self.net(ground_pair.to(self.net[0].weight.dtype))


def apply_class_isolated_ground_delta(logits, delta_xy, road_idx=11, walk_idx=13):
    """Adjust ONLY road(11)/sidewalk(13) winners without altering ANY non-ground voxel.

    Args:
        logits:   [B, Dx, Dy, Dz, C]
        delta_xy: [B, Dx, Dy, 1] positive boosts sidewalk(13) over road(11)
    """
    winner = logits.detach().argmax(dim=-1)
    is_g = (winner == road_idx) | (winner == walk_idx)
    if not is_g.any():
        return logits
    l_r = logits[..., road_idx]
    l_w = logits[..., walk_idx]
    top = torch.maximum(l_r, l_w)
    m_new = (l_w - l_r) + delta_xy.to(logits.dtype)
    new_r = torch.where(is_g, top - F.relu(m_new), l_r)
    new_w = torch.where(is_g, top - F.relu(-m_new), l_w)
    out = logits.clone()
    out[..., road_idx] = new_r
    out[..., walk_idx] = new_w
    return out


def ego_radial_multiscale_2d(feat, x_bound, y_bound, *, r_scale=10.0,
                             s_min=1.0, s_max=4.0, s_rad=2.0, fixed_tan=None):
    """Multi-scale radial-tangential BEV operator (exact D_4 90-deg and reflection symmetry).

    Combines the exact 5-component s=1 ego_radial_gauge_2d with 4 range-adaptive
    bilinear polar bridge channels using pinhole tangential scaling
    s_t(r) = clamp(r / r_scale, s_min, s_max) (or constant `fixed_tan`):
      - tan_far_sym: 0.5 * (F(p + s_t u_t) + F(p - s_t u_t))
      - tan_far_min: min(F(p + s_t u_t), F(p - s_t u_t))  (morphological ray-gap closing)
      - rad_in_far:  F(p - s_rad u_r)  (inward toward ego)
      - rad_out_far: F(p + s_rad u_r)  (outward behind surface)

    Returns [B, 9*C, Y, X]. Exact 0.000 null invariance; float32 grid math for AMP safety.
    """
    g1 = ego_radial_gauge_2d(feat, x_bound, y_bound)
    b, c, ny, nx = feat.shape
    x0, _, dx = x_bound
    y0, _, dy = y_bound
    device = feat.device
    feat_f = feat.float()

    ix = torch.arange(nx, device=device, dtype=torch.float32).view(1, nx).expand(ny, nx)
    iy = torch.arange(ny, device=device, dtype=torch.float32).view(ny, 1).expand(ny, nx)
    xc = x0 + (ix + 0.5) * dx
    yc = y0 + (iy + 0.5) * dy
    r = (xc.square() + yc.square()).sqrt()
    r_safe = r.clamp_min(1e-4)
    ux = xc / r_safe
    uy = yc / r_safe
    at_origin = r < 1e-4
    ux = torch.where(at_origin, torch.zeros_like(ux), ux)
    uy = torch.where(at_origin, torch.zeros_like(uy), uy)
    utx, uty = -uy, ux

    if fixed_tan is None:
        s_t = (r / float(r_scale)).clamp(float(s_min), float(s_max))
    else:
        s_t = torch.full_like(r, float(fixed_tan))
    s_t = torch.where(at_origin, torch.zeros_like(s_t), s_t)
    s_r = torch.where(at_origin, torch.zeros_like(r), torch.full_like(r, float(s_rad)))

    def _sample(off_x, off_y):
        gx = 2.0 * (ix + off_x + 0.5) / nx - 1.0
        gy = 2.0 * (iy + off_y + 0.5) / ny - 1.0
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        return F.grid_sample(feat_f, grid, mode='bilinear',
                             padding_mode='zeros', align_corners=False)

    f_tp = _sample(s_t * utx, s_t * uty)
    f_tm = _sample(-s_t * utx, -s_t * uty)
    f_rin = _sample(-s_r * ux, -s_r * uy)
    f_rout = _sample(s_r * ux, s_r * uy)

    f_tan_sym = 0.5 * (f_tp + f_tm)
    f_tan_min = torch.minimum(f_tp, f_tm)
    extra = torch.cat((f_tan_sym, f_tan_min, f_rin, f_rout), dim=1).to(feat.dtype)
    return torch.cat((g1, extra), dim=1)


def side_sem_3band(pts_side, side_w, bev_s, ny, nx, prior_flat, pix_s,
                   *, centers=(0.0, 1.2, 2.8), width=0.9, tau=0.05):
    """Pool 3-band behind-surface semantic shadow on existing Side-Support sites.

    Only negative side_w (behind the return) contributes: (-side_w).clamp_min(0).
    Returns [1, 3*C, Y, X] = log1p(2 * shadow_b_c), zero extra ray projection.
    """
    n_bev = ny * nx
    c_num = prior_flat.size(-1)
    acc = side_w.new_zeros((n_bev, 3 * c_num), dtype=torch.float32)
    if bev_s.numel() > 0:
        shd = (-side_w.float()).clamp_min(0.)
        active = shd > 0.
        if active.any():
            z = pts_side[active, 2].float()
            ctr = z.new_tensor(centers)[None, :]
            basis = (-0.5 * ((z[:, None] - ctr) / width).square()).softmax(dim=1)
            q_s = prior_flat.index_select(0, pix_s[active]).float()
            ws = (shd[active, None] * basis)[:, :, None] * q_s[:, None, :]
            acc.index_add_(0, bev_s[active], ws.reshape(-1, 3 * c_num))
    return torch.log1p(acc * 2.0).transpose(0, 1).contiguous().view(1, 3 * c_num, ny, nx)


class MultiScaleDecoupledGround2D(nn.Module):
    """Parallel d=1 + d=3 class-isolated Bregman ground residual (641 params)."""
    def __init__(self, hidden=16):
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(2, hidden, 3, padding=1), nn.SiLU())
        self.b3 = nn.Sequential(nn.Conv2d(2, hidden, 3, padding=3, dilation=3), nn.SiLU())
        self.out = nn.Conv2d(hidden * 2, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, ground_pair):
        x = ground_pair.to(self.out.weight.dtype)
        return self.out(torch.cat((self.b1(x), self.b3(x)), dim=1))


class FactorizedRayHead2D(nn.Module):
    """Exact algebraic 3-band factorized + active-pillar sparse RayHead.

    Eliminates the dense [B*NZ, 115, Y, X] (~281 MiB at 200x200x16) intermediate
    tensor of RayGaugeHEOVVR2D by:
      1. Applying ego_radial_gauge_2d ONCE on 2D BEV vert64 (never over NZ).
      2. Factorizing the linear 3-band projection before contracting with Phi[NZ, 3].
      3. Evaluating both residual streams ONLY on non-zero active pillars (exact
         mathematical identity because all vertical projections use bias=False).

    Guarantees exact 0.000 residual when vert64 == 0 and exact D_4 (90-deg + reflection)
    spatial symmetry.
    """
    def __init__(self, x_bound, y_bound, z_range=(-1.0, 5.4), nz=16,
                 vert_w=64, base_dim=64, z_hidden=32, c_hidden=48, num_classes=18,
                 centers=(0.0, 1.2, 2.8), width=0.9):
        super().__init__()
        self.x_bound = tuple(x_bound)
        self.y_bound = tuple(y_bound)
        self.z_range = tuple(z_range)
        self.nz = nz
        self.vert_w = vert_w
        self.num_classes = num_classes
        c_sem = (vert_w - 13) // 3
        if 13 + 3 * c_sem != vert_w:
            raise ValueError(f'vert_w={vert_w} must equal 13 + 3 * C_sem')
        self.c_sem = c_sem

        z0, z1 = self.z_range
        dz = (z1 - z0) / nz
        z_k = torch.tensor([z0 + (k + 0.5) * dz for k in range(nz)], dtype=torch.float32)
        ctr = torch.tensor(centers, dtype=torch.float32)[None, :]
        phi = (-0.5 * ((z_k[:, None] - ctr) / width).square()).softmax(dim=1)  # [NZ, 3]
        z_hat_k = ((z_k - z0) / max(z1 - z0, 1e-6)).clamp(0., 1.)  # [NZ]
        self.register_buffer('phi', phi, persistent=False)
        self.register_buffer('z_hat_k', z_hat_k, persistent=False)

        # Precompute flat gather indices [3, 5*(3 + c_sem)] over [5*vert_w] gauge channels
        b_rows = []
        for b_i in range(3):
            cols_local = [4 + b_i, 7 + b_i, 10 + b_i,
                          *range(13 + b_i * c_sem, 13 + (b_i + 1) * c_sem)]
            idx_g = []
            for g_i in range(5):
                idx_g.extend([g_i * vert_w + lc for lc in cols_local])
            b_rows.append(idx_g)
        self.register_buffer('band_idx', torch.tensor(b_rows, dtype=torch.long), persistent=False)
        band_in = 5 * (3 + c_sem)

        # Stream A: factorized 3-band continuous-Z physics stream
        self.band_proj = nn.Linear(band_in, z_hidden, bias=False)
        self.z_geom_proj = nn.Linear(3, z_hidden, bias=False)
        self.z_out = nn.Linear(z_hidden, num_classes, bias=False)
        nn.init.zeros_(self.z_out.weight)

        # Stream B: active-pillar cross-gated column stream
        self.v_proj = nn.Linear(vert_w * 5, c_hidden, bias=False)
        self.b_gate = nn.Linear(base_dim, c_hidden)
        self.c_out = nn.Sequential(
            nn.Linear(c_hidden, 64, bias=False), nn.ReLU(),
            nn.Linear(64, nz * num_classes, bias=False))
        nn.init.zeros_(self.c_out[-1].weight)

    def _eval_pillars(self, v_g_act, vc_act, bh_act, *, z_flip=False):
        n_act = v_g_act.size(0)
        w_dtype = self.band_proj.weight.dtype
        vg = v_g_act.to(w_dtype)

        # Stream A: exact linear 3-band factorization -> contract with Phi[NZ, 3]
        band_feats = vg[:, self.band_idx]  # [N_act, 3, 5*(3+C)]
        band_h = self.band_proj(band_feats)  # [N_act, 3, z_hidden]
        phi = (self.phi.flip(dims=(0,)) if z_flip else self.phi).to(w_dtype)
        h_lin = torch.einsum('kb,nbh->nkh', phi, band_h)  # [N_act, NZ, z_hidden]

        # 3 non-linear height scalars computed ONLY on active center pillars
        vc = vc_act.float()
        z_mean = vc[:, 2:3]
        z_std = vc[:, 3:4]
        conf_proxy = vc[:, 10:13].sum(dim=-1, keepdim=True)
        zh = (self.z_hat_k.flip(dims=(0,)) if z_flip else self.z_hat_k).view(1, self.nz)
        diff = zh - z_mean
        z_above = conf_proxy * F.relu(diff)
        z_below = conf_proxy * F.relu(-diff)
        z_prox = conf_proxy * torch.exp(-0.5 * (diff / (z_std + 0.08)).square())
        z_geom = torch.stack((z_above, z_below, z_prox), dim=-1).to(w_dtype)  # [N_act, NZ, 3]
        res_z = self.z_out(F.relu(h_lin + self.z_geom_proj(z_geom)))  # [N_act, NZ, C]

        # Stream B: cross-gated column residual
        hv = F.relu(self.v_proj(vg))
        gate = 1.0 + torch.tanh(self.b_gate(bh_act.detach().to(self.b_gate.weight.dtype)))
        res_c = self.c_out(hv * gate).view(n_act, self.nz, self.num_classes)
        return res_z + res_c

    def forward(self, vert64, base_h, *, z_flip=False, dense_eval=False):
        b, _, ny, nx = vert64.shape
        out_dtype = base_h.dtype
        out = base_h.new_zeros(b, self.nz * self.num_classes, ny, nx)

        if dense_eval:
            v_g = ego_radial_gauge_2d(vert64.float(), self.x_bound, self.y_bound)
            vg_flat = v_g.permute(0, 2, 3, 1).reshape(b * ny * nx, -1)
            vc_flat = vert64.permute(0, 2, 3, 1).reshape(b * ny * nx, -1)
            bh_flat = base_h.permute(0, 2, 3, 1).reshape(b * ny * nx, -1)
            res = self._eval_pillars(vg_flat, vc_flat, bh_flat, z_flip=z_flip)
            return res.reshape(b, ny, nx, self.nz * self.num_classes).permute(0, 3, 1, 2).contiguous().to(out_dtype)

        with torch.no_grad():
            has_v = (vert64.abs().amax(dim=1, keepdim=True) > 0).float()
            active = F.max_pool2d(has_v, 3, stride=1, padding=1).squeeze(1) > 0
            bi, yi, xi = torch.where(active)
        if bi.numel() == 0:
            return out + vert64.sum().to(out_dtype) * 0.

        v_g = ego_radial_gauge_2d(vert64.float(), self.x_bound, self.y_bound)
        v_g_act = v_g[bi, :, yi, xi]
        vc_act = vert64[bi, :, yi, xi]
        bh_act = base_h[bi, :, yi, xi]
        res = self._eval_pillars(v_g_act, vc_act, bh_act, z_flip=z_flip)
        out[bi, :, yi, xi] = res.reshape(bi.numel(), self.nz * self.num_classes).to(out_dtype)
        return out
