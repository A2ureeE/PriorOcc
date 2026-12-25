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
    u, v, d = (projection @ xy1).unbind(1)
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


def ground_maps(observations, geometry, frame_to_key, size, grid, shape, mode):
    """Query the nominal z=0 ego plane in the key BEV, before class_surface.

    The returned tensor is [B, 2, Y, X]. Each element of observations holds
    one frame of unwarped probabilities and depth, both flattened over B*N.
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

    def axis(name, count):
        start, stop, pitch = grid[name]
        if abs(stop-start-count*pitch) > 1.e-4:
            raise ValueError('BEV shape must agree with the metric grid')
        return start+(torch.arange(count, device=device)+.5)*pitch

    y, x = torch.meshgrid(axis('y', ny), axis('x', nx), indexing='ij')
    xy1 = torch.stack((x, y, torch.ones_like(x))).flatten(1)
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
        rays, index = plane_queries(xy1, inverse[i], extrinsic[i], *(v[i] for v in calibration),
                                    size, (lo, hi), pair.shape[-2:], need_index=not continuous)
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
