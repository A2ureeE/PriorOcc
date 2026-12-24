"""Sparse temporal queries on coarse image priors. No detector state or test labels."""
import torch
import torch.nn.functional as F


def cell_indices(uv, size):
    """Nearest cell to each normalized ray. Sentinel H*W selects a zero patch."""
    h, w = size
    if uv.ndim != 3 or uv.shape[-1] != 2 or min(h, w) <= 0:
        raise ValueError('Expected [frames, sites, 2] and a positive image size')
    cell = ((uv+1)*uv.new_tensor((w/2, h/2))).floor().long()
    x, y = cell.unbind(-1)
    outside = (x < 0) | (x >= w) | (y < 0) | (y >= h)
    return (x+y*w).masked_fill(outside, h*w)


def gather(table, index):
    frames, channels = table.shape[:2]
    if index.ndim != 2 or index.size(0) != frames:
        raise ValueError('One index sequence per frame is required')
    pad = F.pad(table.flatten(2), (0, 1))
    return pad.gather(2, index[:, None].expand(-1, channels, -1))


def patches(pair, index):
    """Training features, in time, class, horizontal then vertical offset order."""
    frames, c, h, w = pair.shape
    table = F.unfold(pair, 3, padding=1).reshape(frames, c, 3, 3, h*w)
    table = table.transpose(2, 3).reshape(frames, c*9, h*w)
    return gather(table, index).permute(2, 0, 1).flatten(1)


def evidence(pair, index, classifier):
    """Fold the first affine map into the three small image planes.

    Mathematically identical to classifier(patches(pair, index)). The sum over
    time must precede the nonlinearity and include the bias just once.
    """
    frames, c, h, w = pair.shape
    first, activation, last = classifier
    if first.in_features != frames*c*9 or first.bias is None:
        raise ValueError('A biased input layer must cover all views and classes')
    k = first.out_features
    kernels = first.weight.reshape(k, frames, c, 3, 3).permute(1, 0, 2, 4, 3)
    table = F.conv2d(pair.reshape(1, frames*c, h, w), kernels.flatten(0, 1),
                     padding=1, groups=frames).reshape(frames, k, h, w)
    # Gather contiguous channel vectors rather than materializing [T,K,M].
    vectors = F.pad(table.flatten(2), (0, 1)).transpose(1, 2).contiguous()
    hidden = vectors[0].index_select(0, index[0])
    for t in range(1, frames):
        hidden.add_(vectors[t].index_select(0, index[t]))
    return last(activation(hidden+first.bias)).squeeze(-1)


def depth_support(depth, uvd):
    """Relative excess above uniform depth at each projected 3D query."""
    if uvd.ndim != 3 or uvd.shape[0] != len(depth) or uvd.size(-1) != 3:
        raise ValueError('Expected normalized [frames, sites, 3] queries')
    mass = F.grid_sample(depth[:, None].float(), uvd[:, None, None].float(),
                         align_corners=False)[:, 0, 0, 0]
    scaled = depth.size(1)*mass
    supported = (scaled-1).relu()/scaled.clamp_min(1.)
    return supported.masked_fill((uvd.abs() >= 1).any(-1), 0.)


def classify(original, road_minus_walk, walk_evidence, gain):
    """Conditional class selection, preserving other labels and exact ties."""
    updated = road_minus_walk-gain*walk_evidence
    ground = (original == 11) | (original == 13)
    new = torch.where(updated > 0, 11, 13).to(original)
    return torch.where(ground & (updated != 0), new, original)


def camera_rays(xyz, camera_to_ego, intrinsic, post_rot, post_trans, size, depth_range):
    """Project ego-frame points to augmented cameras, with explicit metric depth.

    Inputs use a common reference ego frame (undo BEV augmentation first).
    Coordinates are normalized for grid_sample with align_corners=False.
    """
    h, w = size
    lo, hi = depth_range
    if xyz.ndim != 2 or xyz.size(-1) != 3 or min(h, w) <= 0 or hi <= lo:
        raise ValueError('Invalid metric points or camera bounds')
    point = (xyz[None]-camera_to_ego[:, None, :3, 3]) @ camera_to_ego[:, :3, :3]
    uvz = point @ intrinsic.transpose(-1, -2)
    z = point[..., 2:3]
    uv = uvz[..., :2]/z.clamp_min(1.e-6)
    uv = uv @ post_rot[:, :2, :2].transpose(-1, -2)+post_trans[:, None, :2]
    normalized = (uv+.5)*uv.new_tensor((2./w, 2./h))-1.
    return torch.cat([normalized, 2*(z-lo)/(hi-lo)-1], -1).masked_fill(z <= 0, 2.)


def relative_pair(pair, k=4, min_span=.4):
    """Normalize common class confusion across a camera clip, keeping ground mass.

    Only for the probe. Without distinct endpoints, abstain from the correction.
    """
    if pair.ndim != 4 or pair.size(1) != 2 or k < 1 or not 0. < min_span <= 1.:
        raise ValueError('Expected two channels and a positive range threshold')
    mass = pair.sum(1)
    ratio = pair[:, 1]/mass.clamp_min(1.e-8)
    if ratio.numel() < 2*k:
        return pair, ratio.new_tensor(False, dtype=torch.bool)
    lo = ratio.masked_fill(mass < .5, 2.).flatten().kthvalue(k).values
    hi = -(-ratio).masked_fill(mass < .5, 2.).flatten().kthvalue(k).values
    use = (hi-lo) >= min_span
    walk = mass*((ratio-lo)/(hi-lo).clamp_min(min_span)).clamp(0., 1.)
    return torch.where(use, torch.stack((mass-walk, walk), 1), pair), use
