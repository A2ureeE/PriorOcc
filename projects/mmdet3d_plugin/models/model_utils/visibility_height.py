"""Visibility-shadow, continuous height moments, and 2-band vertical semantic lifting.

Exploits the exact algebraic identity v(d) = T(d) - O(d) = -rank(d) and the
existing frustum z coordinates (zero extra rays, zero D x C tensors, reuses the
exact same BEV sort as semantic_footprint).
"""
import torch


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
