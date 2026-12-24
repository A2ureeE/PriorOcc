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


def plane_queries(xy1, inverse, extrinsic, intrinsics, post_rot, post_trans, size, depth_range, cells):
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
    invalid = (u.abs() >= 1) | (v.abs() >= 1) | (depth.abs() >= 1)
    x = ((u+1)*(cw/2)).floor().long()
    y = ((v+1)*(ch/2)).floor().long()
    index = (y*cw+x).masked_fill(invalid | (x >= cw) | (y >= ch), ch*cw)
    # Out-of-view points have no semantic mass, even at the sampling edge.
    rays = torch.stack((u, v, depth), -1)
    return rays, index


def ground_maps(observations, geometry, frame_to_key, size, grid, shape, mode):
    """Query the nominal z=0 ego plane in the key BEV, before class_surface.

    The returned tensor is [B, 2, Y, X]. Each element of observations holds
    one frame of unwarped probabilities and depth, both flattened over B*N.
    """
    from .ground_history import depth_support

    if mode not in ('absolute', 'relative', 'vertical', 'horizontal'):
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
                                    size, (lo, hi), pair.shape[-2:])
        support = depth_support(depth, rays)
        if mode != 'absolute':
            pair = local_odds(pair, 'both' if mode == 'relative' else mode)
        outputs.append(project(pair, index, support).view(2, ny, nx))
    return torch.stack(outputs)
