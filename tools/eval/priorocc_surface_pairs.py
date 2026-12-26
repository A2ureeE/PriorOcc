"""Training-only anti-swap supervision inside a stride-16 image feature cell."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def first_hit(points, gt, visible, grid):
    """First sampled non-free voxel. Reject invisible hits instead of looking through them."""
    x, y, z = gt.shape
    valid = torch.ones(points.shape[:-1], dtype=torch.bool, device=points.device)
    index = 0
    for a, (axis, size) in enumerate(zip('xyz', (x, y, z))):
        origin, _, step = grid[axis]
        i = ((points[..., a] - origin) / step).floor().long()
        valid &= (i >= 0) & (i < size)
        index = index * size + i.clamp(0, size - 1)
    target = gt.reshape(-1)[index]
    hit = valid & (target != 17)
    depth = hit.float().argmax(1, keepdim=True)
    at = index.gather(1, depth)
    label = gt.reshape(-1)[at].long()
    good = hit.gather(1, depth) & visible.reshape(-1)[at] & (label >= 0) & (label < 17)
    return depth.flatten(), label.masked_fill(~good, -1).flatten()


@torch.no_grad()
def surface_pairs(points, gt, visible, grid):
    """Four quadrant centers per cell. A row is pixel, depth A, depth B, class A, class B."""
    if points.shape[2] < 2 or points.shape[3] < 2:
        raise ValueError('Need two neighboring rays per image axis')
    center = points[:, :, :1, :1]
    dx = (points[:, :, :1, 1:2] - center) * .25
    dy = (points[:, :, 1:2, :1] - center) * .25
    hits = [first_hit(points + delta, gt, visible, grid)
            for delta in (-dx-dy, -dx+dy, dx-dy, dx+dy)]
    d, c = (torch.stack(items) for items in zip(*hits))
    a, b = torch.triu_indices(4, 4, 1, device=points.device)
    live = (c[a] >= 0) & (c[b] >= 0) & (c[a] != c[b]) & (d[a] != d[b])
    k, p = live.nonzero(as_tuple=True)
    l, r = a[k], b[k]
    return torch.stack((p, d[l, p], d[r, p], c[l, p], c[r, p]), 1)


def assignment_margin(u, v, gain, pairs, bins, hw):
    """Log odds of the observed pairing versus crossing the two labels.

    The row and column biases (including arbitrary depth scores, semantic
    logits and per-depth normalization) cancel in the four-term difference.
    Only the low-rank interaction is needed. No dense depth x class tensor.
    """
    pixel, da, db, ca, cb = pairs.unbind(1)
    origin = (pixel // hw) * (bins * hw) + pixel % hw
    du = u[origin + da * hw] - u[origin + db * hw]
    dv = v[pixel, :, ca] - v[pixel, :, cb]
    return gain * (du * dv).sum(1)


def order_margin(v, gain, pairs):
    """Near/far pool log odds for quantile transport, without depth by class storage.

    A class c contributes p_c a_c and p_c (1-a_c) to the two pools.
    In the crossed ratio, both p and the two pool normalizers cancel.
    The ordering of the observed depths selects the sign. This constrains
    class ownership, not the position of the CDF cut.
    """
    pixel, da, db, ca, cb = pairs.unbind(1)
    scores = gain*(v[:, 0]-v[:, 1])
    return (db-da).sign() * (scores[pixel, ca] - scores[pixel, cb])


def pair_loss(pack, pairs, bins, hw):
    _, _, u, v, lifter = pack
    if isinstance(u, tuple):
        score = order_margin(v, lifter.j_scale, pairs)
    else:
        score = assignment_margin(u, v, lifter.j_scale, pairs, bins, hw)
    return F.softplus(-score).sum() / max(1, score.numel())
