"""Project a bounded number of depth samples onto neighbouring BEV cell centres."""
from typing import NamedTuple

import torch


class Footprint(NamedTuple):
    index: torch.Tensor
    depth: torch.Tensor
    ordered: torch.Tensor
    sides: torch.Tensor


def priority(depth, assignment, sides, policy):
    """Compare depth-only, depth with direction, and the strongest class conditional."""
    p = depth.float()
    if policy == 'depth':
        return p
    support = .25*sides.abs()
    if policy == 'mass':
        return p+support
    if policy != 'conditional':
        raise ValueError('Unknown footprint budget policy')
    r, t = assignment
    peak = torch.maximum(r*t.amax(1, True), r*t.amin(1, True))
    return p*(1+peak)+support


def footprint(points, depth, assignment, sides, grid, policy='conditional', bins=None, triangle=False):
    """Shared three- or four-site rasterization for context, joint class and signed evidence.

    Inputs are flattened over cameras. Select depths before expanding each
    to nearby sites. No per-class volume. An invalid BEV address is -1.
    """
    p = depth.float()
    n, d, h, w = p.shape
    if (points.shape != (n, d, h, w, 3) or assignment.rank.shape != p.shape or
            sides.shape != p.shape or assignment.tilt.shape[0] != n or
            assignment.tilt.shape[2:] != (h, w)):
        raise ValueError('Incompatible frustum, depth, class and side tensors')
    k = max(1, d//(3 if triangle else 4)) if bins is None else bins
    if policy not in ('mass', 'conditional', 'depth', 'dense') or (policy == 'dense' and k != d):
        raise ValueError('Invalid footprint policy or dense budget')
    if not 1 <= k <= d:
        raise ValueError('Bad number of retained depths')
    rank = assignment.rank
    with torch.no_grad():
        if k < d:
            sel = priority(p, assignment, sides, policy).topk(k, dim=1, sorted=False).indices
            points = points.gather(1, sel[..., None].expand(-1, -1, -1, -1, 3))
        (x0, x1, dx), (y0, y1, dy), (z0, z1, _) = (grid[key] for key in 'xyz')
        nx, ny = round((x1-x0)/dx), round((y1-y0)/dy)
        x, y, z = points.float().unbind(-1)
        u, v = (x-x0)/dx-.5, (y-y0)/dy-.5
        left, top = u.floor(), v.floor()
        a, b = u-left, v-top
        i, j = left.int(), top.int()
        if triangle:
            # Nearest center with one additional site along each axis.
            right, bottom = a > .5, b > .5
            a, b = torch.where(right, 1-a, a), torch.where(bottom, 1-b, b)
            cx, cy = i+right.int(), j+bottom.int()
            mass = torch.stack((1-a-b, a, b), 1)
            xs = torch.stack((cx, i+(~right).int(), cx), 1)
            ys = torch.stack((cy, cy, j+(~bottom).int()), 1)
        else:
            mass = torch.stack(((1-a)*(1-b), (1-a)*b, a*(1-b), a*b), 1)
            xs = torch.stack((i, i, i+1, i+1), 1)
            ys = torch.stack((j, j+1, j, j+1), 1)
        inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
        inside &= ((z >= z0) & (z < z1))[:, None]
        address = (ys*nx+xs).masked_fill(~inside, -1)
    if k < d:
        p, rank, sides = [x.gather(1, sel) for x in (p, rank, sides)]
    hits = mass*p[:, None]
    return Footprint(address.flatten(1, 2), hits.flatten(1, 2),
                     (hits*rank[:, None]).flatten(1, 2), (mass*sides[:, None]).flatten(1, 2))


def keep_sites(f, assignment, tolerance):
    """Optional inference-only pruning, after the top-k depth selection.

    For each original camera cell we omit at most tolerance of any
    P(depth|class), and of the L1 side weights divided by four, compared
    with the same triangular footprint. This is not a bound on mIoU.
    """
    if not 0 <= tolerance <= 1:
        raise ValueError('Expected a unit-interval tolerance')
    threshold = tolerance/f.index.size(1)
    t = assignment.tilt
    conditional = f.depth+torch.maximum(f.ordered*t.amax(1, True), f.ordered*t.amin(1, True))
    return (f.index >= 0) & ((conditional > threshold) | (f.sides.abs() > 4*threshold))


def nucleus_footprint(points, depth, assignment, sides, grid, eps=.10, triangle=True,
                      max_bins=None):
    """Pre-expansion adaptive per-ray excess-nucleus compaction.

    Eliminates uniform softmax background tails (p <= 1/D and weak side mass)
    BEFORE expanding surviving depth bins to 3 triangular BEV sites. Guarantees
    at least 1 bin per ray and caps at max_bins (default D//3 = 29) so worst-case
    diffuse rays never exceed the fixed footprint budget, while sharp rays keep
    only ~4-10 bins (3x-7x fewer BEV sites to sort and pool).
    """
    p = depth.float()
    n, d, h, w = p.shape
    if (points.shape != (n, d, h, w, 3) or assignment.rank.shape != p.shape or
            sides.shape != p.shape or assignment.tilt.shape[0] != n or
            assignment.tilt.shape[2:] != (h, w)):
        raise ValueError('Incompatible frustum, depth, class and side tensors')
    cap = max(1, d // 3) if max_bins is None else max_bins
    with torch.no_grad():
        scores = priority(p, assignment, sides, 'conditional')
        # Tail-invariant excess test: removes uniform probability floor (<= 1/D).
        keep = (p > (1. / d)) | (sides.abs() > (4. * eps / d))
        # Also keep top-1 bin per ray so no ray disappears on flat distributions.
        top1 = scores.argmax(1, keepdim=True)
        keep.scatter_(1, top1, True)
        # Guarantee worst-case per-ray budget never exceeds `cap`.
        if cap < d and (keep.sum(1).max().item() > cap):
            k_sel = scores.topk(cap, dim=1, sorted=False).indices
            cap_mask = torch.zeros_like(keep).scatter_(1, k_sel, True)
            keep = keep & cap_mask
        live_d = torch.where(keep.flatten())[0]
        if live_d.numel() == 0:
            empty_l = live_d
            empty_f = p.new_zeros((0,))
            return empty_l, empty_f, empty_f, empty_f, empty_l, empty_l
        # Decode (view, d, y, x) -> pixel index (view * H * W + y * W + x)
        hw = h * w
        view = live_d // (d * hw)
        rem = live_d % (d * hw)
        pix = view * hw + (rem % hw)
        pts = points.float().reshape(-1, 3).index_select(0, live_d)
        (x0, x1, dx), (y0, y1, dy), (z0, z1, _) = (grid[key] for key in 'xyz')
        nx, ny = round((x1 - x0) / dx), round((y1 - y0) / dy)
        x, y, z = pts.unbind(-1)
        u, v = (x - x0) / dx - .5, (y - y0) / dy - .5
        left, top = u.floor(), v.floor()
        a, b = u - left, v - top
        i, j = left.int(), top.int()
        if triangle:
            right, bottom = a > .5, b > .5
            a, b = torch.where(right, 1 - a, a), torch.where(bottom, 1 - b, b)
            cx, cy = i + right.int(), j + bottom.int()
            mass = torch.stack((1 - a - b, a, b), 1)
            xs = torch.stack((cx, i + (~right).int(), cx), 1)
            ys = torch.stack((cy, cy, j + (~bottom).int()), 1)
        else:
            mass = torch.stack(((1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b), 1)
            xs = torch.stack((i, i, i + 1, i + 1), 1)
            ys = torch.stack((j, j + 1, j, j + 1), 1)
        inside = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
        inside &= ((z >= z0) & (z < z1))[:, None]
        addr = ys * nx + xs
        # Filter to ONLY inside sites before any weighting or sorting.
        s_row, s_col = torch.where(inside)
        live_d_site = live_d.index_select(0, s_row)
        pix_site = pix.index_select(0, s_row)
        bev_site = addr[s_row, s_col]
        w_site = mass[s_row, s_col]
        # Attach batch offset when flattened views belong to multiple batches.
    p_s = p.flatten().index_select(0, live_d_site)
    r_s = assignment.rank.flatten().index_select(0, live_d_site)
    sd_s = sides.flatten().index_select(0, live_d_site)
    hits = w_site * p_s
    return bev_site, hits, hits * r_s, w_site * sd_s, pix_site, view.index_select(0, s_row)


def pool_footprint(points, depth, features, assignment, grid, passage, policy, pool):
    """One shared sort for the three existing BEVPoolv2 calls, one height plane."""
    from .ray_coupling import surface_sides, passage_code

    b, n, _, h, w = depth.shape
    nx, ny, nz = (round((grid[key][1]-grid[key][0])/grid[key][2]) for key in 'xyz')
    if (nz != 1 or assignment is None or passage not in (None, 'signed')
            or features.shape[:2] != (b, n) or features.shape[-2:] != (h, w)
            or features.size(2) < 17 or assignment.tilt.size(1) != 17):
        raise ValueError('Footprint pooling needs one plane, 17 coupled classes and optional signed sides')
    p = depth.flatten(0, 1)
    sides = surface_sides(p)
    if policy == 'nucleus':
        bev, hits, ordered, side_w, pixel, view = nucleus_footprint(
            points.flatten(0, 1), p, assignment, sides, grid)
        if bev.numel() == 0:
            c = features.size(2) + (17 if passage else 0)
            return features.new_zeros(b, c, ny, nx) + (p.sum() + features.sum()) * 0.
        if b > 1:
            bev = bev + (view // n) * (ny * nx)
        bev, order = bev.sort()
        pixel = pixel[order].int()
        hits = hits[order]
        ordered = ordered[order]
        side_w = side_w[order]
        depth_rank = torch.arange(len(bev), device=bev.device, dtype=torch.int32)
        first = torch.ones_like(bev, dtype=torch.bool)
        first[1:] = bev[1:] != bev[:-1]
        starts = torch.where(first)[0].int()
        ends = torch.cat((starts[1:], starts.new_tensor([len(bev)])))
        lengths = ends - starts
        bev_i = bev.int()

        def apply_n(weights, feat):
            shape = (b, 1, ny, nx, feat.size(-1))
            return pool(weights.reshape(1, 1, -1, 1, 1), feat, depth_rank, pixel, bev_i,
                        shape, starts, lengths).squeeze(2)

        image = features.permute(0, 1, 3, 4, 2)
        main = apply_n(hits, image)
        prior = image[..., -17:]
        tilt = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2)
        hit = (main[:, -17:] + apply_n(ordered, prior * tilt)).clamp_min(0)
        pieces = [main[:, :-17], hit]
        if passage:
            pieces.append(passage_code(apply_n(side_w, prior)))
        return torch.cat(pieces, 1)
    if policy not in ('conditional', 'mass', 'trim'):
        raise ValueError('Expected conditional, mass, trim or nucleus priority')
    score = 'conditional' if policy == 'trim' else policy
    f = footprint(points.flatten(0, 1), p, assignment, sides, grid, score, triangle=True)
    width = f.index.size(1)
    keep = keep_sites(f, assignment, .1) if policy == 'trim' else f.index >= 0
    live = torch.where(keep.flatten())[0]
    if live.numel() == 0:
        c = features.size(2)+(17 if passage else 0)
        return features.new_zeros(b, c, ny, nx)+(p.sum()+features.sum())*0.
    bev = f.index.flatten()[live]
    if b > 1:
        bev = bev+(live//(n*width*h*w))*(ny*nx)
    bev, order = bev.sort()
    live = live[order]
    pixel = (live//(width*h*w))*(h*w)+live % (h*w)
    first = torch.ones_like(bev, dtype=torch.bool)
    first[1:] = bev[1:] != bev[:-1]
    starts = torch.where(first)[0].int()
    ends = torch.cat((starts[1:], starts.new_tensor([len(bev)])))
    ranks = (live.int(), pixel.int(), bev.int())
    lengths = ends-starts

    def apply(weights, feat):
        # The packed address has a unique depth index for every site.
        # Separate indices avoid overwriting repeated contributions in backward.
        shape = (b, 1, ny, nx, feat.size(-1))
        return pool(weights.reshape(b, n, width, h, w), feat, *ranks, shape,
                    starts, lengths).squeeze(2)

    image = features.permute(0, 1, 3, 4, 2)
    main = apply(f.depth, image)
    prior = image[..., -17:]
    tilt = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2)
    hit = (main[:, -17:]+apply(f.ordered, prior*tilt)).clamp_min(0)
    pieces = [main[:, :-17], hit]
    if passage:
        pieces.append(passage_code(apply(f.sides, prior)))
    return torch.cat(pieces, 1)
