"""Factor a directional joint prior into two spatially distinct nonnegative rays."""
from typing import NamedTuple

import torch


class RayPair(NamedTuple):
    # Leading size 2, then BN, channels, height, width.
    depth: torch.Tensor
    semantic: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor


def separate_rays(depth, semantic, assignment, offsets, spread=.25):
    """Keep class-by-depth mass and each depth's first angular moment.

    The incoming assignment and offsets must come from directional_split.
    Unlike a class correction carried by a single point, the two terms
    here can land in different BEV columns. No D x C materialization.
    """
    p, q = depth.float(), semantic.float()
    rank, tilt = assignment
    dx, dy = offsets
    if (p.ndim != 4 or q.ndim != 4 or p.shape != rank.shape or q.shape != tilt.shape
            or p.shape != dx.shape or dx.shape != dy.shape or p.shape[0] != q.shape[0]
            or p.shape[-2:] != q.shape[-2:] or not 0 <= spread <= .5):
        raise ValueError('Expected aligned camera cells and a spread in [0, .5]')
    lo, hi = rank.amin(1, True), rank.amax(1, True)
    width = hi-lo
    fraction = torch.where(width > 0, (rank-lo)/width.clamp_min(1e-20), .5)
    upper = p*fraction
    masses = torch.stack((p-upper, upper))
    votes = q*(1+torch.stack((lo, hi))*tilt)

    with torch.no_grad():
        # Same axis as directional_split, whose offsets already include 1/4.
        idx = (p*(dx.square()+dy.square())).argmax(1, keepdim=True)
        ax, ay = dx.gather(1, idx), dy.gather(1, idx)
        inv = torch.rsqrt(ax.square()+ay.square()+1.e-6)
        ax, ay = ax*inv, ay*inv

        def limit(center, unit):
            first, last = (lo-rank)*unit, (hi-rank)*unit
            pos = (.5-center)/torch.maximum(first, last).clamp_min(1e-6)
            neg = (.5+center)/(-torch.minimum(first, last)).clamp_min(1e-6)
            return torch.minimum(pos, neg)

        step = torch.minimum(limit(dx, ax), limit(dy, ay)).clamp(0., spread)
        delta = step*(torch.stack((lo, hi))-rank)
        x, y = dx+delta*ax, dy+delta*ay
    return RayPair(masses, votes, x, y)
