"""Depth-supported 2D class measurements for a common set of candidate sites.

No target labels, fitted classifiers or [D,C] volumes. One batch item at a time.
"""
import torch
import torch.nn.functional as F


def local_odds(pair, axis='both'):
    """Re-express each class relative to its local support, preserving their sum."""
    if pair.ndim != 4 or pair.shape[1] != 2:
        raise ValueError('Expected [views,2,H,W] semantic probabilities')
    pair = pair.float()
    size = {'both': (3, 3), 'vertical': (3, 1), 'horizontal': (1, 3)}[axis]
    local = F.avg_pool2d(pair, size, 1, (size[0]//2, size[1]//2), count_include_pad=False)
    relative = pair/local.clamp_min(.005)
    return pair.sum(1, True)*relative/relative.sum(1, True).clamp_min(1.e-8)


def sharpen_ground(pair):
    """Weight the original two-class evidence by its local support ratio."""
    pair = pair.float()
    local = F.avg_pool2d(pair, 3, 1, 1, count_include_pad=False)
    weights = pair.square()/local.clamp_min(.005)
    return weights*pair.sum(1, True)/weights.sum(1, True).clamp_min(1.e-8)


def project(pair, index, support, distance=None, steps=0, blur=.5):
    """Estimate two BEV channels before the first 3D feature mixing layer.

    Index, support and optical-axis distance are [views, sites]. Index H*W
    denotes an invalid projection. Fractional occupancy of a camera cell is
    approximated with the inverse cube of range on a horizontal plane.
    """
    t, c, h, w = pair.shape
    if (c != 2 or index.ndim != 2 or index.shape[0] != t or
            support.shape != index.shape or
            (steps and (distance is None or distance.shape != index.shape)) or
            steps < 0 or not 0 <= blur <= 1):
        raise ValueError('Invalid projection tensors or iteration settings')

    def take(image):
        return F.pad(image.flatten(1), (0, 1)).gather(1, index)

    def render(values):
        pixels = values.new_zeros(t, h*w+1).scatter_add_(1, index, values)
        plane = pixels[:, :-1].reshape(t, h, w)
        if blur:
            plane = plane+blur*(F.avg_pool2d(plane, 3, 1, 1)-plane)
        return plane

    pair = pair.float()
    ground = pair.sum(1)
    difference = pair[:, 1].float()-pair[:, 0].float()
    weight = take(ground)*support
    total = weight.sum(0)
    coverage = total/(total+.1)
    x = (take(difference)*support).sum(0)/total.clamp_min(1.e-6)
    if steps:
        area = weight/distance.float().clamp_min(1).pow(3)
        normalizer = render(area).clamp_min(1.e-12)
        for _ in range(steps):
            expected = render(area*x)/normalizer
            residual = take(difference-expected*ground)
            x = (x+(residual*support).sum(0)/total.clamp_min(1.e-6)).clamp(-1., 1.)
    return coverage*torch.stack([1-x, 1+x])*.5


def row_projection(pair, rows, index, support, vertical, relative=False):
    """Class competition at the subrow of each 3D query, with fixed hit mass.

    rows are centered differences of sidewalk minus road. Add a local mean
    across the same row in neighbouring image patches. Clamp interpolation
    to the cell so that it never borrows an offset from another cell.
    """
    n, _, h, w = pair.shape
    if (rows.shape != (n, 4, h, w) or pair.size(1) != 2 or vertical.shape != index.shape
            or index.shape != support.shape or index.size(0) != n):
        raise ValueError('Expected two classes, four subrows and matching rays')
    values = rows.float()
    values = values + F.avg_pool2d(values, 3, 1, 1, count_include_pad=False)
    # Look up just two rows per position, including a neutral sentinel cell.
    table = F.pad(values.flatten(2), (0, 1)).transpose(1, 2).flatten(1)
    vertical = vertical.masked_fill(index == h*w, 0.)
    position = (((vertical+1)*(h/2)).frac()*4-.5).clamp(0, 3)
    lower = position.floor().long()
    address = 4*index+lower
    lo = table.gather(1, address)
    hi = table.gather(1, 4*index+(lower+1).clamp_max(3))
    detail = lo.lerp(hi, position-lower)
    mass = F.pad(pair.sum(1).flatten(1), (0, 1)).gather(1, index)
    margin = F.pad((pair[:, 1]-pair[:, 0]).flatten(1), (0, 1)).gather(1, index)
    if relative:
        margin = margin/mass.clamp_min(1.e-8)
    weight = mass*support
    total = weight.sum(0)
    signed = (weight*(margin+detail).clamp(-1., 1.)).sum(0)
    return torch.stack((total-signed, total+signed))/(.2+2*total)


def partition_ground(pair, rows, *, conserve=True):
    """Place both class budgets on four ordered subrows before sampling in 3D.

    Start from sharp and conserve the combined mass in each subrow.
    The stricter control also restores each class mean after clipping.
    The detector only uses the simpler clipped variant.
    """
    n, c, h, w = pair.shape
    if c != 2 or rows.shape != (n, 4, h, w):
        raise ValueError('Expected two ground classes and four subrows per image cell')
    pair = pair.float()
    mass = pair.sum(1, True)
    fraction = sharpen_ground(pair)[:, 1:] / mass.clamp_min(1.e-8)
    share = (fraction + .5*rows.float()).clamp(0, 1)
    if conserve:
        mean = share.mean(1, True)
        share = torch.where(mean > fraction,
                            share*fraction/mean.clamp_min(1.e-8),
                            1-(1-share)*(1-fraction)/(1-mean).clamp_min(1.e-8))
    walk = share*mass
    return torch.stack((mass-walk, walk), 1).transpose(2, 3).flatten(2, 3)


def partition_projection(pair, rows, rays, support, *, conserve=True):
    """Bilinear lookup on the ordered image grid, using the depth query coordinates."""
    planes = partition_ground(pair, rows, conserve=conserve)
    hits = F.grid_sample(planes, rays[:, None, :, :2], align_corners=False).squeeze(2)
    votes = (hits*support[:, None]).sum(0)
    return votes/(votes.sum(0)+.1)


def bregman_partition_ground(pair, rows, *, scale=2.0, steps=6):
    """Exact logit-space Bregman projection conserving row sums and cell marginals.

    Solves for the unique per-cell scalar shift alpha such that
        mean_r sigmoid(logit(p) + alpha + scale * d_r) == p,
    keeping road + sidewalk mass constant in every subrow and keeping smooth
    gradients everywhere (no hard-clipping saturation at 0 or 1).
    """
    n, c, h, w = pair.shape
    if c != 2 or rows.shape != (n, 4, h, w):
        raise ValueError('Expected two ground classes and four subrows per image cell')
    pair = pair.float()
    mass = pair.sum(1, True)
    p = (sharpen_ground(pair)[:, 1:] / mass.clamp_min(1.e-8)).clamp(1.e-5, 1. - 1.e-5)
    base = torch.logit(p)
    r = rows.float()
    delta = scale * (r - r.mean(1, True))
    alpha = torch.zeros_like(base)
    for _ in range(steps):
        q = torch.sigmoid(base + alpha + delta)
        err = q.mean(1, True) - p
        deriv = (q * (1. - q)).mean(1, True).clamp_min(1.e-4)
        alpha = alpha - (err / deriv).clamp(-4., 4.)
    share = torch.sigmoid(base + alpha + delta)
    walk = share * mass
    return torch.stack((mass - walk, walk), 1).transpose(2, 3).flatten(2, 3)


def bregman_projection(pair, rows, rays, support, *, scale=2.0, steps=6):
    """Bilinear lookup on exact marginal-conserving Bregman subrow planes."""
    planes = bregman_partition_ground(pair, rows, scale=scale, steps=steps)
    hits = F.grid_sample(planes, rays[:, None, :, :2], align_corners=False).squeeze(2)
    votes = (hits * support[:, None]).sum(0)
    return votes / (votes.sum(0) + .1)


def coherent_partition_projection(pair, rows, rays, support, *, tau=.005,
                                  single_view_shrink=.85, scale=2.0, steps=6):
    """Multi-view Empirical-Bayes coherence-gated Bregman subrow projection.

    Uses the unbiased leave-one-view-out cross-view inner product of per-view
    subrow shifts relative to sharp. Under independent zero-mean view noise the
    expected numerator is identically zero, smoothly shrinking back to sharp.
    """
    base_planes = sharpen_ground(pair)
    row_planes = bregman_partition_ground(pair, rows, scale=scale, steps=steps)
    grid = rays[:, None, :, :2]
    base_hits = F.grid_sample(base_planes, grid, align_corners=False).squeeze(2)
    row_hits = F.grid_sample(row_planes, grid, align_corners=False).squeeze(2)
    sup = support[:, None]
    base_votes = (base_hits * sup).sum(0)
    row_votes = (row_hits * sup).sum(0)
    # Per-view ground weight and signed subrow shift (sidewalk - road density).
    g = base_hits.sum(1)
    w = support * g
    d = (row_hits[:, 1] - row_hits[:, 0]) - (base_hits[:, 1] - base_hits[:, 0])
    sum_w = w.sum(0)
    sum_w2 = w.square().sum(0)
    n_eff = sum_w.square() / sum_w2.clamp_min(1.e-8)
    wd = support * d
    sum_wd = wd.sum(0)
    sum_w2d2 = wd.square().sum(0)
    delta = d / g.clamp_min(1.e-6)
    wd2 = (w * delta.square()).sum(0)
    num = sum_wd.square() - sum_w2d2
    den = (sum_w * wd2 - sum_w2d2).clamp_min(0.) + tau * sum_w.square()
    agree = (num / den.clamp_min(1.e-12)).clamp(0., 1.)
    blend = ((n_eff - 1.) / .5).clamp(0., 1.)
    rho = blend * agree + (1. - blend) * single_view_shrink
    votes = base_votes + rho[None] * (row_votes - base_votes)
    return votes / (votes.sum(0) + .1)


def _project_plane(projection, x, y, scale=1.):
    # Use one accumulation order for both tiled and dense queries. GEMM can use
    # different rounding for [V,3,S] and [3,M], moving samples across cells.
    return (projection[..., :1] * x + projection[..., 1:2] * y
            + projection[..., 2:3] * scale)


def plane_queries(xy1, inverse, extrinsic, intrinsics, post_rot, post_trans, size,
                  depth_range, cells, *, need_index=True):
    """Fold camera geometry, BEV unwarping and image affine into 3 x 3 maps.

    Each column of xy1 is a homogeneous BEV location. Use optical-axis
    depth for sampling, including the half-pixel shift for centered rays.
    """
    h, w = size
    ch, cw = cells
    lo, hi = depth_range
    # P = inverse(BDA) [x, y, 0]. Camera = R^T (P - translation).
    axes = inverse[:, :2].expand(len(extrinsic), -1, -1)
    basis = torch.cat((axes, -extrinsic[:, :3, 3:4]), -1)
    camera = extrinsic[:, :3, :3].transpose(1, 2) @ basis
    post = torch.cat((post_rot[:, :2, :2], post_trans[:, :2, None]+.5), 2)
    projection = torch.cat((post @ intrinsics @ camera, camera[:, 2:3]), 1)
    u, v, d = _project_plane(projection, *xy1.unbind(0)).unbind(1)
    z = d.clamp_min(1.e-6)
    u = u/z*(2./w)-1
    v = v/z*(2./h)-1
    depth = 2*(d-lo)/(hi-lo)-1
    rays = torch.stack((u, v, depth), -1)
    if not need_index:
        return rays, None
    invalid = (u.abs() >= 1) | (v.abs() >= 1) | (depth.abs() >= 1)
    x = ((u+1)*(cw/2)).floor().long()
    y = ((v+1)*(ch/2)).floor().long()
    index = (y*cw+x).masked_fill(invalid | (x >= cw) | (y >= ch), ch*cw)
    # Out-of-view points have no semantic mass, even at the sampling edge.
    return rays, index


def _exact_tile_compact(projection, inverse, extrinsic, x_axes, y_axes, size, depth_range,
                        d_bins, cells, tile=8):
    """Exact convex-hull tile culling on the z=0 plane before fine ray projection.

    All 6 frustum bounds (near, far, left, right, top, bottom) are affine in
    BEV (x, y). Therefore a tile can contain an in-frustum point ONLY if none
    of the 6 linear half-spaces is violated at all 4 tile corners simultaneously.
    This guarantees zero false negatives for arbitrary pitch, flip, or BDA while
    avoiding [V, 3, H*W] projection over ~95% of empty (view, BEV) cells.
    """
    h, w = size
    ch, cw = cells
    lo, hi = depth_range
    ny, nx = len(y_axes), len(x_axes)
    s_total = ny * nx
    v = projection.size(0)
    # Build (ty+1, tx+1) tile corner grid spanning exact pixel centers of each tile
    y_starts = list(range(0, ny, tile))
    x_starts = list(range(0, nx, tile))
    y_edges = [y_axes[ys] for ys in y_starts] + [y_axes[-1]]
    x_edges = [x_axes[xs] for xs in x_starts] + [x_axes[-1]]
    # Last corner of each tile is min(start + tile - 1, n - 1)
    y_lo = y_axes.new_tensor([y_axes[ys] for ys in y_starts])
    y_hi = y_axes.new_tensor([y_axes[min(ys + tile - 1, ny - 1)] for ys in y_starts])
    x_lo = x_axes.new_tensor([x_axes[xs] for xs in x_starts])
    x_hi = x_axes.new_tensor([x_axes[min(xs + tile - 1, nx - 1)] for xs in x_starts])
    gy0, gx0 = torch.meshgrid(y_lo, x_lo, indexing='ij')
    gy1, gx1 = torch.meshgrid(y_hi, x_hi, indexing='ij')
    # [4, T_y * T_x, 3] homogeneous corners -> [3, 4*T]
    ty, tx = len(y_starts), len(x_starts)
    nt = ty * tx
    cy = torch.stack((gy0, gy0, gy1, gy1), 0).flatten(1)
    cx = torch.stack((gx0, gx1, gx0, gx1), 0).flatten(1)
    # Project corners: [V, 3, 4*nt]
    uc, vc, dc = _project_plane(projection, cx.flatten(), cy.flatten()).view(v, 3, 4, nt).unbind(1)
    pad_d = 0.5 * (hi - lo) / d_bins
    cu = (w / 2.) * (1. + 1. / cw)
    cv = (h / 2.) * (1. + 1. / ch)
    uc_c = uc - (w / 2.) * dc
    vc_c = vc - (h / 2.) * dc
    # A tile is provably empty if ALL 4 corners violate at least one half-space.
    outside = (
        (dc < lo - pad_d).all(1)
        | (dc > hi + pad_d).all(1)
        | (uc_c + cu * dc < 0.).all(1)
        | (uc_c - cu * dc > 0.).all(1)
        | (vc_c + cv * dc < 0.).all(1)
        | (vc_c - cv * dc > 0.).all(1)
    )
    active = ~outside  # [V, nt]
    # Expand active tiles to exact fine (x, y) indices, then exact in-bounds filter.
    ry_all = []
    rx_all = []
    rs_all = []
    d_pad = 1. + 1. / d_bins
    u_pad = 1. + 1. / cw
    v_pad = 1. + 1. / ch
    device = x_axes.device
    for vi in range(v):
        t_ids = torch.nonzero(active[vi], as_tuple=False).squeeze(-1)
        if t_ids.numel() == 0:
            ry_all.append(x_axes.new_zeros((0, 3)))
            rs_all.append(torch.zeros((0,), dtype=torch.long, device=device))
            continue
        ti_y = t_ids // tx
        ti_x = t_ids % tx
        # Vectorized expansion within tile bounds
        offs = torch.arange(tile, device=device)
        ys = (ti_y[:, None] * tile + offs[None, :])
        xs = (ti_x[:, None] * tile + offs[None, :])
        # [K, tile, tile]
        ym = ys < ny
        xm = xs < nx
        valid_cell = ym[:, :, None] & xm[:, None, :]
        yy = ys[:, :, None].expand(-1, -1, tile)[valid_cell]
        xx = xs[:, None, :].expand(-1, tile, -1)[valid_cell]
        px = x_axes[xx]
        py = y_axes[yy]
        u, vv, d = _project_plane(projection[vi], px, py).unbind(0)
        z = d.clamp_min(1.e-6)
        un = u / z * (2. / w) - 1.
        vn = vv / z * (2. / h) - 1.
        dn = 2. * (d - lo) / (hi - lo) - 1.
        ok = (un.abs() <= u_pad) & (vn.abs() <= v_pad) & (dn.abs() <= d_pad)
        if not ok.any():
            ry_all.append(x_axes.new_zeros((0, 3)))
            rs_all.append(torch.zeros((0,), dtype=torch.long, device=device))
            continue
        ry_all.append(torch.stack((un[ok], vn[ok], dn[ok]), -1))
        rs_all.append(yy[ok] * nx + xx[ok])
    m_max = max((len(t) for t in rs_all), default=0)
    if m_max == 0:
        return (x_axes.new_zeros((v, 0, 3)),
                torch.full((v, 0), s_total, dtype=torch.long, device=device),
                torch.zeros((v, 0), dtype=torch.bool, device=device))
    rays_c = x_axes.new_full((v, m_max, 3), 2.)
    sites_c = torch.full((v, m_max), s_total, dtype=torch.long, device=device)
    mask_c = torch.zeros((v, m_max), dtype=torch.bool, device=device)
    for vi in range(v):
        n_vi = len(rs_all[vi])
        if n_vi:
            rays_c[vi, :n_vi] = ry_all[vi]
            sites_c[vi, :n_vi] = rs_all[vi]
            mask_c[vi, :n_vi] = True
    return rays_c, sites_c, mask_c


def _compact_frustum(rays, d_bins, h, w):
    """Compact [V, S, 3] rays to per-view in-bounds queries [V, M_max, 3].

    Preserves exact align_corners=False zero-padding support up to border
    pixels (|x| <= 1 + 1/dim), so sparse outputs match dense to <1e-5.
    Returns None when compaction saves less than 2x memory.
    """
    v, s, _ = rays.shape
    in_bounds = (
        (rays[..., 0].abs() <= 1. + 1. / w)
        & (rays[..., 1].abs() <= 1. + 1. / h)
        & (rays[..., 2].abs() <= 1. + 1. / d_bins)
    )
    counts = in_bounds.sum(1)
    m_max = int(counts.max().item())
    if m_max == 0:
        return (rays.new_zeros((v, 0, 3)),
                rays.new_full((v, 0), s, dtype=torch.long),
                torch.zeros((v, 0), dtype=torch.bool, device=rays.device))
    if m_max * 2 >= s:
        return None
    rays_c = rays.new_full((v, m_max, 3), 2.)
    sites_c = rays.new_full((v, m_max), s, dtype=torch.long)
    mask_c = torch.zeros((v, m_max), dtype=torch.bool, device=rays.device)
    for vi in range(v):
        n_vi = int(counts[vi].item())
        if n_vi == 0:
            continue
        idx = torch.nonzero(in_bounds[vi], as_tuple=False).squeeze(-1)
        rays_c[vi, :n_vi] = rays[vi, idx]
        sites_c[vi, :n_vi] = idx
        mask_c[vi, :n_vi] = True
    return rays_c, sites_c, mask_c


def _scatter_reduce(values, sites_c, valid_c, s_total):
    """Scatter-add [V, ..., M] values along site dim into [..., S_total]."""
    w = valid_c.to(values.dtype)
    if values.ndim == 2:
        out = values.new_zeros(s_total + 1)
        out.scatter_add_(0, sites_c.flatten(), (values * w).flatten())
        return out[:-1]
    c = values.size(1)
    out = values.new_zeros((c, s_total + 1))
    idx = sites_c.flatten()[None].expand(c, -1)
    flat = (values * w[:, None]).permute(1, 0, 2).reshape(c, -1)
    out.scatter_add_(1, idx, flat)
    return out[:, :-1]


def ground_maps(observations, geometry, frame_to_key, size, grid, shape, mode, *, sparse=True):
    """Query the nominal z=0 ego plane in the key BEV, before class_surface.

    The returned tensor is [B, 2, Y, X]. Each element of observations holds
    one frame of unwarped probabilities and depth, both flattened over B*N.
    With sparse=True (default), out-of-frustum queries are compacted prior to
    3D/2D grid_sample with exact border preservation (<1e-5 vs dense).
    """
    from .ground_history import depth_support

    continuous = mode in ('partition', 'clipped', 'bregman', 'coherent')
    if not continuous and mode not in ('absolute', 'relative', 'vertical', 'horizontal', 'rows',
                                       'relative_rows', 'sharp'):
        raise ValueError('Unknown ground lift')
    b, t, n = frame_to_key.size(0), len(geometry), geometry[0][0].size(1)
    if len(observations) != t or frame_to_key.shape != (b, t, 1, 4, 4):
        raise ValueError('Expected one camera rig per observation')
    device = observations[0][0].device
    lo, hi, step = grid['depth']
    ny, nx = shape
    s_total = ny * nx

    def axis(name, count):
        start, stop, pitch = grid[name]
        if abs(stop-start-count*pitch) > 1.e-4:
            raise ValueError('BEV shape must agree with the metric grid')
        return start+(torch.arange(count, device=device)+.5)*pitch

    y_axes = axis('y', ny)
    x_axes = axis('x', nx)
    xy1 = None
    # frame_geometry supplies a single BDA per clip and time-major matrices.
    sensor = torch.stack([view[0] for view in geometry], 1)
    extrinsic = (frame_to_key.float() @ sensor.float()).flatten(1, 2)
    calibration = [torch.cat([view[k] for view in geometry], 1).float() for k in (2, 3, 4)]
    inverse = torch.inverse(geometry[0][5].float())
    outputs = []
    for i in range(b):
        clip = slice(i*n, (i+1)*n)
        pair, depth = [torch.cat([item[k][clip] for item in observations]) for k in (0, 1)]
        if (pair.shape[:2] != (t*n, 2) or depth.shape[0] != t*n or
                pair.shape[-2:] != depth.shape[-2:] or abs(depth.shape[1]*step+lo-hi) > 1.e-4):
            raise ValueError('Inconsistent semantic, depth and camera grids')
        ch, cw = pair.shape[-2:]
        compact = None
        if sparse and s_total >= 1024:
            # Build exact per-view 3x3 homography once, then tile-cull before fine projection.
            intr_i, rot_i, trans_i = (v[i] for v in calibration)
            axes = inverse[i, :, :2].expand(len(extrinsic[i]), -1, -1)
            basis = torch.cat((axes, -extrinsic[i, :, :3, 3:4]), -1)
            camera = extrinsic[i, :, :3, :3].transpose(1, 2) @ basis
            post = torch.cat((rot_i[:, :2, :2], trans_i[:, :2, None] + .5), 2)
            proj_i = torch.cat((post @ intr_i @ camera, camera[:, 2:3]), 1)
            compact = _exact_tile_compact(proj_i, inverse[i], extrinsic[i], x_axes, y_axes,
                                          size, (lo, hi), depth.size(1), (ch, cw))
        if compact is not None and compact[0].size(1) == 0:
            outputs.append(pair.new_zeros(2, ny, nx))
            continue
        if compact is not None:
            rays_c, sites_c, valid_c = compact
            sup_c = depth_support(depth, rays_c) * valid_c.float()
            if continuous:
                rows = torch.cat([item[2][clip] for item in observations])
                if mode == 'coherent':
                    base_planes = sharpen_ground(pair)
                    row_planes = bregman_partition_ground(pair, rows)
                    grid_c = rays_c[:, None, :, :2]
                    base_hits = F.grid_sample(base_planes, grid_c, align_corners=False).squeeze(2)
                    row_hits = F.grid_sample(row_planes, grid_c, align_corners=False).squeeze(2)
                    sup1 = sup_c[:, None]
                    base_votes = _scatter_reduce(base_hits * sup1, sites_c, valid_c, s_total)
                    row_votes = _scatter_reduce(row_hits * sup1, sites_c, valid_c, s_total)
                    g = base_hits.sum(1)
                    w = sup_c * g
                    d = (row_hits[:, 1] - row_hits[:, 0]) - (base_hits[:, 1] - base_hits[:, 0])
                    wd = sup_c * d
                    delta = d / g.clamp_min(1.e-6)
                    sum_w = _scatter_reduce(w, sites_c, valid_c, s_total)
                    sum_w2 = _scatter_reduce(w.square(), sites_c, valid_c, s_total)
                    sum_wd = _scatter_reduce(wd, sites_c, valid_c, s_total)
                    sum_w2d2 = _scatter_reduce(wd.square(), sites_c, valid_c, s_total)
                    wd2 = _scatter_reduce(w * delta.square(), sites_c, valid_c, s_total)
                    n_eff = sum_w.square() / sum_w2.clamp_min(1.e-8)
                    num = sum_wd.square() - sum_w2d2
                    den = (sum_w * wd2 - sum_w2d2).clamp_min(0.) + .005 * sum_w.square()
                    agree = (num / den.clamp_min(1.e-12)).clamp(0., 1.)
                    blend = ((n_eff - 1.) / .5).clamp(0., 1.)
                    rho = blend * agree + (1. - blend) * .85
                    votes = base_votes + rho[None] * (row_votes - base_votes)
                    out = votes / (votes.sum(0) + .1)
                else:
                    if mode == 'bregman':
                        planes = bregman_partition_ground(pair, rows)
                    else:
                        planes = partition_ground(pair, rows, conserve=mode == 'partition')
                    hits = F.grid_sample(planes, rays_c[:, None, :, :2], align_corners=False).squeeze(2)
                    votes = _scatter_reduce(hits * sup_c[:, None], sites_c, valid_c, s_total)
                    out = votes / (votes.sum(0) + .1)
                outputs.append(out.view(2, ny, nx))
                continue
            # Sparse discrete modes compute cell indices directly on compacted rays.
            uc, vc, dc = rays_c.unbind(-1)
            inv_c = (uc.abs() >= 1) | (vc.abs() >= 1) | (dc.abs() >= 1) | (~valid_c)
            xc = ((uc + 1.) * (cw / 2.)).floor().long()
            yc = ((vc + 1.) * (ch / 2.)).floor().long()
            idx_c = (yc * cw + xc).masked_fill(inv_c | (xc >= cw) | (yc >= ch) | (xc < 0) | (yc < 0), ch * cw)
            if mode in ('rows', 'relative_rows'):
                if mode == 'relative_rows':
                    pair = local_odds(pair)
                rows = torch.cat([item[2][clip] for item in observations])
                values = rows.float() + F.avg_pool2d(rows.float(), 3, 1, 1, count_include_pad=False)
                table = F.pad(values.flatten(2), (0, 1)).transpose(1, 2).flatten(1)
                vert = rays_c[..., 1].masked_fill(idx_c == ch * cw, 0.)
                pos = (((vert + 1.) * (ch / 2.)).frac() * 4. - .5).clamp(0., 3.)
                lower = pos.floor().long()
                lo_v = table.gather(1, 4 * idx_c + lower)
                hi_v = table.gather(1, 4 * idx_c + (lower + 1).clamp_max(3))
                detail = lo_v.lerp(hi_v, pos - lower)
                mass = F.pad(pair.float().sum(1).flatten(1), (0, 1)).gather(1, idx_c)
                margin = F.pad((pair[:, 1] - pair[:, 0]).float().flatten(1), (0, 1)).gather(1, idx_c)
                if mode == 'relative_rows':
                    margin = margin / mass.clamp_min(1.e-8)
                weight = mass * sup_c
                total = _scatter_reduce(weight, sites_c, valid_c, s_total)
                signed = _scatter_reduce(weight * (margin + detail).clamp(-1., 1.), sites_c, valid_c, s_total)
                out = torch.stack((total - signed, total + signed)) / (.2 + 2. * total)
                outputs.append(out.view(2, ny, nx))
                continue
            if mode == 'sharp':
                pair = sharpen_ground(pair)
            elif mode != 'absolute':
                pair = local_odds(pair, 'both' if mode == 'relative' else mode)
            pair_f = pair.float()
            weight = F.pad(pair_f.sum(1).flatten(1), (0, 1)).gather(1, idx_c) * sup_c
            diff = F.pad((pair_f[:, 1] - pair_f[:, 0]).flatten(1), (0, 1)).gather(1, idx_c) * sup_c
            total = _scatter_reduce(weight, sites_c, valid_c, s_total)
            coverage = total / (total + .1)
            x_val = _scatter_reduce(diff, sites_c, valid_c, s_total) / total.clamp_min(1.e-6)
            out = coverage * torch.stack((1. - x_val, 1. + x_val)) * .5
            outputs.append(out.view(2, ny, nx))
            continue
        if xy1 is None:
            y_m, x_m = torch.meshgrid(y_axes, x_axes, indexing='ij')
            xy1 = torch.stack((x_m, y_m, torch.ones_like(x_m))).flatten(1)
        rays, index = plane_queries(xy1, inverse[i], extrinsic[i], *(v[i] for v in calibration),
                                    size, (lo, hi), (ch, cw), need_index=not continuous)
        support = depth_support(depth, rays)
        if continuous:
            rows = torch.cat([item[2][clip] for item in observations])
            if mode == 'bregman':
                out = bregman_projection(pair, rows, rays, support)
            elif mode == 'coherent':
                out = coherent_partition_projection(pair, rows, rays, support)
            else:
                out = partition_projection(pair, rows, rays, support, conserve=mode == 'partition')
            outputs.append(out.view(2, ny, nx))
            continue
        if mode in ('rows', 'relative_rows'):
            if mode == 'relative_rows':
                pair = local_odds(pair)
            rows = torch.cat([item[2][clip] for item in observations])
            out = row_projection(pair, rows, index, support, rays[..., 1],
                                 relative=mode == 'relative_rows')
            outputs.append(out.view(2, ny, nx))
            continue
        if mode == 'sharp':
            pair = sharpen_ground(pair)
        elif mode != 'absolute':
            pair = local_odds(pair, 'both' if mode == 'relative' else mode)
        outputs.append(project(pair, index, support).view(2, ny, nx))
    return torch.stack(outputs)
