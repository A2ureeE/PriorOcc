"""Training-only anti-swap supervision inside a stride-16 image feature cell."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def first_hit(points, gt, visible, grid):
    """First sampled non-free voxel. Reject invisible hits instead of looking through them."""
    x, y, z = gt.shape[-3:]
    batches = gt.shape[0] if gt.ndim==4 else 1
    if gt.ndim not in (3,4) or points.shape[0] % batches or visible.shape != gt.shape:
        raise ValueError('Invalid batch of surface targets')
    valid = torch.ones(points.shape[:-1], dtype=torch.bool, device=points.device)
    index = 0
    for a, (axis, size) in enumerate(zip('xyz', (x, y, z))):
        origin, _, step = grid[axis]
        i = ((points[..., a] - origin) / step).floor().long()
        valid &= (i >= 0) & (i < size)
        index = index * size + i.clamp(0, size - 1)
    if batches > 1:
        n = points.shape[0]
        batch = torch.arange(n,device=points.device)[:,None,None,None] // (n//batches)
        index = index + batch * (x*y*z)
    target = gt.reshape(-1)[index]
    hit = valid & (target != 17)
    depth = hit.float().argmax(1, keepdim=True)
    at = index.gather(1, depth)
    label = gt.reshape(-1)[at].long()
    good = hit.gather(1, depth) & visible.reshape(-1)[at] & (label >= 0) & (label < 17)
    return depth.flatten(), label.masked_fill(~good, -1).flatten()


@torch.no_grad()
def quadrant_hits(points, gt, visible, grid):
    """First visible occupied depth and label at each of four quadrant centers."""
    if points.shape[2] < 2 or points.shape[3] < 2:
        raise ValueError('Need two neighboring rays per image axis')
    center = points[:, :, :1, :1]
    dx = (points[:, :, :1, 1:2] - center) * .25
    dy = (points[:, :, 1:2, :1] - center) * .25
    hits = [first_hit(points + delta, gt, visible, grid)
            for delta in (-dx-dy, -dx+dy, dx-dy, dx+dy)]
    return tuple(torch.stack(items) for items in zip(*hits))


def hit_pairs(d, c):
    """A row is pixel, depth A, depth B, class A, class B."""
    a, b = torch.triu_indices(4, 4, 1, device=c.device)
    live = (c[a] >= 0) & (c[b] >= 0) & (c[a] != c[b]) & (d[a] != d[b])
    k, p = live.nonzero(as_tuple=True)
    l, r = a[k], b[k]
    return torch.stack((p, d[l, p], d[r, p], c[l, p], c[r, p]), 1)


def surface_pairs(points, gt, visible, grid):
    return hit_pairs(*quadrant_hits(points, gt, visible, grid))


@torch.no_grad()
def surface_targets(points, gt, visible, grid, classes=17, *, return_hits=False):
    """Training-only 2D labels and anti-swap pairs from the same visible hits.

    Ignore unsupported quadrants. An entirely unsupported ray receives zero
    supervised mass. No predicted occupancy, external segmentation or future
    frame contributes to the labels.
    """
    d, c = quadrant_hits(points, gt, visible, grid)
    n, _, h, w = points.shape[:4]
    target = points.new_zeros((classes,n*h*w), dtype=torch.float32)
    target.scatter_add_(0, c.clamp_min(0), (c >= 0).float())
    target = target / target.sum(0, keepdim=True).clamp_min(1.)
    parts = target.view(classes,n,h,w).transpose(0,1).contiguous(), hit_pairs(d,c)
    return (*parts,(d,c)) if return_hits else parts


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


def pair_margin(u, v, lifter, pairs, bins, hw):
    if getattr(lifter,'grouped',False):
        return lifter.pairing(u,v,pairs,bins,hw)
    if getattr(lifter, 'density_ratio', False):
        # p0(d), depth-row and class-column normalizers cancel in the odds.
        pixel, da, db, ca, cb = pairs.unbind(1)
        origin = (pixel // hw) * (bins * hw) + pixel % hw
        r = torch.stack((u[origin + da*hw], u[origin + db*hw]), 1)
        a = torch.stack((v[pixel,:,ca], v[pixel,:,cb]), -1)
        a = a / a.sum(1,keepdim=True).clamp_min(1e-30)
        scores = torch.bmm(r,a).clamp_min(1e-30).log()
        return scores[:,0,0] + scores[:,1,1] - scores[:,0,1] - scores[:,1,0]
    if isinstance(u, tuple):
        return order_margin(v, lifter.j_scale, pairs)
    return assignment_margin(u, v, lifter.j_scale, pairs, bins, hw)


def pair_loss(pack, pairs, bins, hw):
    _, _, u, v, lifter = pack
    score = pair_margin(u, v, lifter, pairs, bins, hw)
    return F.softplus(-score).sum() / max(1, score.numel())
