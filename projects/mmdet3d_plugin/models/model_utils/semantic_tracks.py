"""Sparse camera-derived motion proposals. Inputs already share today's ego frame."""
import torch
import torch.nn.functional as F

# nuScenes occupancy ids. Speeds (m/s) are soft scales, not speed limits.
MOBILE_IDS = (2, 3, 4, 5, 6, 7, 9, 10)
SPEED_SCALE = (7., 12., 14., 6., 12., 2.5, 12., 12.)


def _peaks(maps, count):
    """Extract sparse cell centres, breaking flat ties by pooling indices."""
    n, _, h, w = maps.shape
    _, ids = F.max_pool2d(maps, 5, stride=1, padding=2, return_indices=True)
    flat = maps.reshape(n, h * w)
    maxima = ids.reshape_as(flat) == torch.arange(h * w, device=maps.device)
    strength, index = (flat * maxima).topk(min(count, h * w), dim=-1)
    xy = torch.stack((index % w, index // w), dim=-1).float()
    return strength, xy


@torch.no_grad()
def match_three(priors, cell_size, count=32, class_history=True):
    """Match t and t-1 peaks, checking t-.5 along each candidate segment.

    A class-specific distance cost, a null match, and symmetric competition
    downweight weak/ambiguous matches. No instance ID, future pose or label.
    """
    if len(priors) != 3:
        raise ValueError('Tracking requires current, -0.5s and -1s evidence maps')
    key = priors[0]
    batch, _, h, w = key.shape
    maps = torch.cat([p[:, MOBILE_IDS] for p in priors], dim=0).float()
    # Slightly spread patchy lifted mass. Keep normalized scores in [0,1].
    maps = F.avg_pool2d(maps, 3, stride=1, padding=1).clamp(0, 1)
    if not class_history:
        # Geometry control: keep the exact peak values of the strongest
        # foreground class, but hide its identity in both historical frames.
        current, history = maps.split((batch, 2 * batch))
        history = history.amax(dim=1, keepdim=True).expand_as(history)
        maps = torch.cat((current, history))
    now, mid, old = maps.reshape(-1, 1, h, w).chunk(3, dim=0)
    a, xy = _peaks(now, count)
    b, prev = _peaks(old, count)
    delta = xy[:, :, None] - prev[:, None, :]
    size = xy.new_tensor([w, h])
    midpoint = (xy[:, :, None] + prev[:, None, :] + 1) / size - 1
    support = F.grid_sample(mid, midpoint, align_corners=False)[:, 0]
    scale = a.new_tensor(SPEED_SCALE).repeat(batch).view(-1, 1, 1)
    distance2 = delta.square().sum(-1) * (cell_size ** 2)
    affinity = (a[:, :, None] * b[:, None, :] * support).clamp_min(0).pow(1/3)
    affinity *= torch.exp(-.5 * distance2 / scale.square())
    # Sharpen competition but retain an explicit alternative to forced matches.
    mass = affinity.pow(4)
    best, idx = mass.max(dim=-1)
    row = mass.sum(-1)
    col = mass.sum(-2).gather(1, idx)
    confidence = best / (row + col - best + .06 ** 4)
    velocity = xy - prev.gather(1, idx[..., None].expand(-1, -1, 2))
    # A one-cell jump can arise solely from quantizing two noisy peaks.
    # At 3s that spurious track would already be 1.2m from a parked object.
    velocity = velocity * (velocity.square().sum(-1, keepdim=True) > 2)
    return xy, velocity, confidence


def destination_offsets(priors, rigid, cell_size, gain=1., damped=False,
                        class_history=True, step_seconds=1., matches=None):
    """Deposit backward corrections at extrapolated destinations, in t axes.

    rigid maps future coordinates to t. q = x + k*v in those same axes, so
    at q the correction is -k*v, even during an ego turn. A coarse bilinear
    vote and readout extend support to nearby cells. Zero mass = rigid base.
    """
    batch, steps, h, w, _ = rigid.shape
    if matches is not None:
        xy, displacement, certainty = matches.centres, matches.future, matches.confidence
    else:
        xy, velocity, certainty = match_three(priors, cell_size, class_history=class_history)
        dt = torch.arange(1, steps + 1, device=xy.device).view(1, steps, 1, 1)
        dt = dt * step_seconds
        if damped:
            dt = torch.where(dt <= 1., dt, 2 - torch.exp(1. - dt))
        displacement = velocity[:, None] * dt
    # Vote at both endpoints. Voting only at the destination leaves a
    # second copy in the vacated cell. Keep different classes separate.
    start = xy[:, None].expand_as(displacement)
    dest = torch.cat((start, start + displacement), dim=2)
    displacement = displacement.repeat(1, 1, 2, 1)
    certainty = certainty.repeat(1, 2)[:, None, :, None]
    n = xy.size(0)
    rows, cols = (h + 3) // 4, (w + 3) // 4
    size = xy.new_tensor([w, h])
    coarse = xy.new_tensor([cols, rows])
    loc = (dest + .5) * (coarse / size) - .5
    base = loc.floor()
    corners = base.unsqueeze(-2) + xy.new_tensor([[0, 0], [1, 0], [0, 1], [1, 1]])
    weight = (1 - (corners - loc.unsqueeze(-2)).abs()).prod(-1)
    inside = ((corners >= 0) & (corners < coarse)).all(-1)
    in_view = ((dest >= -.5) & (dest < size - .5)).all(-1)
    weight = weight * inside * in_view[..., None] * 0.5
    index = (corners[..., 0] + cols * corners[..., 1]).long().clamp(0, rows * cols - 1)
    # A weak or padded vote must not displace a reliable neighbour.
    weight = weight * certainty
    vote = torch.cat((-2 * displacement / size, torch.ones_like(dest[..., :1])), -1)
    src = (vote.unsqueeze(-2) * weight[..., None]).reshape(n * steps, -1, 3)
    out = src.new_zeros(n * steps, rows * cols, 3)
    out.scatter_add_(1, index.reshape(n * steps, -1, 1).expand_as(src), src)
    out = out.transpose(1, 2).reshape(n * steps, 3, rows, cols)
    # Stack class channels for one readout shared by all categories.
    out = out.reshape(batch, -1, steps, 3, rows, cols).transpose(1, 2)
    out = out.reshape(batch * steps, -1, rows, cols)
    sampled = F.grid_sample(out, rigid.flatten(0, 1).float(), align_corners=False)
    sampled = sampled.reshape(batch, steps, -1, 3, h, w)
    # Split the vote between both endpoints. Each central endpoint retains
    # at least .125 of a unit vote after bilinear re-sampling in the interior.
    # Shrink weak and peripheral votes instead of normalizing them to full speed.
    correction = sampled[:, :, :, :2] / sampled[:, :, :, 2:].clamp_min(.0625)
    return gain * correction.permute(0, 1, 2, 4, 5, 3)


def relative_logits(logits):
    """Make logits from different XY cells comparable without a 3D softmax.

    Subtract the strongest non-mobile logit at each XYZ. Otherwise adding a
    class-independent scalar to an unchanged source distribution could flip
    the winning class after warping. The free class is included in the base.
    """
    if logits.size(-1) != 18:
        raise ValueError('Class-specific sampling requires the nuScenes 18-class order')
    background = torch.maximum(logits[..., :2].amax(-1), logits[..., 8])
    reference = torch.maximum(background, logits[..., 11:].amax(-1))
    return (logits - reference[..., None]).permute(0, 4, 3, 2, 1).contiguous()


def warp_classes(source, shared, mobile, identity):
    """One batched sample. Move each class's entire height profile together."""
    b, classes, z, h, w = source.shape
    shared = shared[:, None]
    if mobile.size(1) == classes - 1:
        grids = torch.cat((mobile, shared), dim=1)
    else:
        grids = torch.cat((shared.expand(-1, 2, -1, -1, -1), mobile[:, :6], shared,
                           mobile[:, 6:], shared.expand(-1, 7, -1, -1, -1)), dim=1)
    # Match the baseline fallback for unseen regions.
    grids = torch.where((grids.abs() > 1).any(-1, keepdim=True),
                        identity[:, None].to(grids), grids)
    warped = F.grid_sample(source.flatten(0, 1), grids.flatten(0, 1),
                           padding_mode='border', align_corners=False)
    return warped.reshape(b, classes, z, h, w).transpose(1, 2)
