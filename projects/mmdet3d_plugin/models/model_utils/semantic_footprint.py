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
                      max_bins=None, return_live_d=False):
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
            if return_live_d:
                return empty_l, empty_f, empty_f, empty_f, empty_l, empty_l, empty_l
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
    if return_live_d:
        return bev_site, hits, hits * r_s, w_site * sd_s, pix_site, view.index_select(0, s_row), live_d_site
    return bev_site, hits, hits * r_s, w_site * sd_s, pix_site, view.index_select(0, s_row)


def _project_live_sites(points, live_d, d, hw, grid, triangle=True):
    """Project ONLY surviving flattened depth indices onto 3 (or 4) BEV sites."""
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
    s_row, s_col = torch.where(inside)
    return (addr[s_row, s_col], mass[s_row, s_col], pix.index_select(0, s_row),
            view.index_select(0, s_row), live_d.index_select(0, s_row))


def dual_nucleus_footprint(points, depth, assignment, sides, grid, eps=.10, triangle=True,
                           max_bins=None, return_live_d=False, fg_prior=None,
                           fg_classes=(2, 6, 7), fg_floor=None):
    """Decoupled dual-budget excess-nucleus compaction.

    Separates the sharp Hit-Nucleus (~5.5% of bins, p > 1/D) from the wider
    signed Side-Support (~25% of bins, |sides| > 4*eps/D) so the expensive
    81-channel visual+semantic BEVPoolv2 call runs ONLY on hit bins, while
    history frames (sides=None) skip side computation and expansion completely.
    When `fg_prior` and `fg_floor` are supplied, rare foreground rays (VRU)
    relax the hit floor to `fg_floor / D`.
    """
    p = depth.float()
    n, d, h, w = p.shape
    if (points.shape != (n, d, h, w, 3) or assignment.rank.shape != p.shape or
            assignment.tilt.shape[0] != n or assignment.tilt.shape[2:] != (h, w)):
        raise ValueError('Incompatible frustum, depth and class tensors')
    cap = max(1, d // 3) if max_bins is None else max_bins
    hw = h * w
    with torch.no_grad():
        # Hit-Nucleus: sharp surface bins only (eliminates 94.5% of depth bins!).
        r, t = assignment
        peak = torch.maximum(r * t.amax(1, True), r * t.amin(1, True))
        hit_scores = p * (1. + peak)
        keep_hit = p > (1. / d)
        if fg_prior is not None and fg_floor is not None:
            fg_mass = fg_prior[:, list(fg_classes)].sum(dim=1, keepdim=True)
            keep_hit = keep_hit | ((fg_mass > 0.25) & (p > (fg_floor / d)))
        keep_hit.scatter_(1, hit_scores.argmax(1, keepdim=True), True)
        if cap < d and (keep_hit.sum(1).max().item() > cap):
            k_sel = hit_scores.topk(cap, dim=1, sorted=False).indices
            keep_hit = keep_hit & torch.zeros_like(keep_hit).scatter_(1, k_sel, True)
        live_hit = torch.where(keep_hit.flatten())[0]
        if live_hit.numel() == 0:
            el = live_hit
            ef = p.new_zeros((0,))
            hit_out = (el, ef, ef, el, el, el) if return_live_d else (el, ef, ef, el, el)
        else:
            bev_h, w_h, pix_h, view_h, ld_h = _project_live_sites(
                points, live_hit, d, hw, grid, triangle)
    if live_hit.numel() > 0:
        p_h = p.flatten().index_select(0, ld_h)
        r_h = assignment.rank.flatten().index_select(0, ld_h)
        hits_h = w_h * p_h
        hit_out = (bev_h, hits_h, hits_h * r_h, pix_h, view_h)
        if return_live_d:
            hit_out += (ld_h,)

    side_out = None
    if sides is not None:
        if sides.shape != p.shape:
            raise ValueError('Incompatible side tensor')
        with torch.no_grad():
            side_abs = sides.abs()
            keep_side = side_abs > (4. * eps / d)
            if cap < d and keep_side.any() and (keep_side.sum(1).max().item() > cap):
                k_s = side_abs.topk(cap, dim=1, sorted=False).indices
                keep_side = keep_side & torch.zeros_like(keep_side).scatter_(1, k_s, True)
            live_side = torch.where(keep_side.flatten())[0]
            if live_side.numel() == 0:
                el = live_side
                ef = p.new_zeros((0,))
                side_out = (el, ef, el, el, el) if return_live_d else (el, ef, el, el)
            else:
                bev_s, w_s, pix_s, view_s, ld_s = _project_live_sites(
                    points, live_side, d, hw, grid, triangle)
        if live_side.numel() > 0:
            sd_s = sides.flatten().index_select(0, ld_s)
            side_out = (bev_s, w_s * sd_s, pix_s, view_s)
            if return_live_d:
                side_out += (ld_s,)
    return hit_out, side_out


def _compute_vertical_batch(pts_live, hits, rank_live, bev, ny, nx, prior_flat, pix,
                            side_w, view, b, n, z_range, *, side_pack=None,
                            return_low_c=False):
    """Compute 47-ch (or 64-ch with return_low_c=True) vertical-visibility features.

    When `side_pack=(pts_s, sw_s, bev_s, view_s)` is supplied (dual-budget nucleus),
    `vis6` and `(vis_low, vis_high)` are pooled strictly on Side-Support sites while
    `(z_mean, z_std, band_mass, [low_c,] mid_c, high_c)` come from Hit-Nucleus sites.
    """
    from .visibility_height import side_vis6_geo, site_tri_band_vis6
    c_vert = 64 if return_low_c else 47

    def _one(pl, hl, rl, bl, pxl, swl, sp_bi):
        if sp_bi is None:
            res = site_tri_band_vis6(
                pl, hl, rl, bl, ny, nx, prior_flat, pxl, z_range=z_range,
                side_w=swl, return_low_c=return_low_c)
            return torch.cat(res, dim=1)
        if return_low_c:
            geo4, _, bm, lc, mc, hc = site_tri_band_vis6(
                pl, hl, rl, bl, ny, nx, prior_flat, pxl, z_range=z_range,
                side_w=None, return_low_c=True)
            vis6, vis_lh = side_vis6_geo(sp_bi[0], sp_bi[1], sp_bi[2], ny, nx)
            geo4 = torch.cat((vis_lh, geo4[:, 2:]), dim=1)
            return torch.cat((geo4, vis6, bm, lc, mc, hc), dim=1)
        geo4, _, bm, mc, hc = site_tri_band_vis6(
            pl, hl, rl, bl, ny, nx, prior_flat, pxl, z_range=z_range, side_w=None)
        vis6, vis_lh = side_vis6_geo(sp_bi[0], sp_bi[1], sp_bi[2], ny, nx)
        geo4 = torch.cat((vis_lh, geo4[:, 2:]), dim=1)
        return torch.cat((geo4, vis6, bm, mc, hc), dim=1)

    if b == 1:
        sp1 = None if side_pack is None else side_pack[:3]
        return _one(pts_live, hits, rank_live, bev, pix, side_w, sp1)
    outs = []
    batch_id = view // n
    n_bev = ny * nx
    for bi in range(b):
        mask = batch_id == bi
        sp_bi = None
        if side_pack is not None:
            sm = (side_pack[3] // n) == bi
            sp_bi = (side_pack[0][sm], side_pack[1][sm], side_pack[2][sm] - bi * n_bev)
        if not mask.any():
            if sp_bi is None:
                outs.append(hits.new_zeros(1, c_vert, ny, nx))
            else:
                v6, vis_lh = side_vis6_geo(sp_bi[0], sp_bi[1], sp_bi[2], ny, nx)
                outs.append(torch.cat((vis_lh, hits.new_zeros(1, 2, ny, nx), v6,
                                       hits.new_zeros(1, c_vert - 10, ny, nx)), dim=1))
            continue
        bev_bi = bev[mask] - bi * n_bev
        sw_bi = None if side_w is None else side_w[mask]
        outs.append(_one(pts_live[mask], hits[mask], rank_live[mask], bev_bi,
                         pix[mask], sw_bi, sp_bi))
    return torch.cat(outs, dim=0)


def pool_footprint(points, depth, features, assignment, grid, passage, policy, pool,
                   return_vertical=False, return_low_c=False, fg_floor=None,
                   fg_classes=(2, 6, 7), return_layered_k4=False):
    """One shared sort for the three existing BEVPoolv2 calls, one height plane."""
    from .ray_coupling import surface_sides, passage_code

    if return_vertical and return_layered_k4:
        raise ValueError('return_vertical and return_layered_k4 are mutually exclusive')
    need_extra = return_vertical or return_layered_k4
    b, n, d, h, w = depth.shape
    c_vert = 64 if return_low_c else 47
    c_extra = (4 * 39) if return_layered_k4 else c_vert
    nx, ny, nz = (round((grid[key][1]-grid[key][0])/grid[key][2]) for key in 'xyz')
    z_range = (grid['z'][0], grid['z'][1])
    if (nz != 1 or assignment is None or passage not in (None, 'signed')
            or features.shape[:2] != (b, n) or features.shape[-2:] != (h, w)
            or features.size(2) < 17 or assignment.tilt.size(1) != 17):
        raise ValueError('Footprint pooling needs one plane, 17 coupled classes and optional signed sides')
    p = depth.flatten(0, 1)
    if policy == 'nucleus':
        # History frames (passage=None) skip surface_sides completely!
        sides = surface_sides(p) if passage else None
        fg_prior = features[:, :, -17:].flatten(0, 1) if fg_floor is not None else None
        hit_out, side_out = dual_nucleus_footprint(
            points.flatten(0, 1), p, assignment, sides, grid,
            return_live_d=need_extra, fg_prior=fg_prior,
            fg_classes=fg_classes, fg_floor=fg_floor)
        if need_extra:
            bev, hits, ordered, pixel, view, live_d_site = hit_out
        else:
            bev, hits, ordered, pixel, view = hit_out
        image = features.permute(0, 1, 3, 4, 2)
        prior = image[..., -17:]
        if bev.numel() == 0:
            c = features.size(2) + (17 if passage else 0)
            empty = features.new_zeros(b, c, ny, nx) + (p.sum() + features.sum()) * 0.
            if need_extra:
                return empty, features.new_zeros(b, c_extra, ny, nx)
            return empty
        if b > 1:
            bev = bev + (view // n) * (ny * nx)
        bev, order = bev.sort()
        pixel = pixel[order].int()
        hits = hits[order]
        ordered = ordered[order]
        depth_rank = torch.arange(len(bev), device=bev.device, dtype=torch.int32)
        first = torch.ones_like(bev, dtype=torch.bool)
        first[1:] = bev[1:] != bev[:-1]
        starts = torch.where(first)[0].int()
        ends = torch.cat((starts[1:], starts.new_tensor([len(bev)])))
        lengths = ends - starts
        bev_i = bev.int()

        def apply_h(weights, feat):
            shape = (b, 1, ny, nx, feat.size(-1))
            return pool(weights.reshape(1, 1, -1, 1, 1), feat, depth_rank, pixel, bev_i,
                        shape, starts, lengths).squeeze(2)

        main = apply_h(hits, image)
        tilt = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2)
        hit = (main[:, -17:] + apply_h(ordered, prior * tilt)).clamp_min(0)
        pieces = [main[:, :-17], hit]
        side_pack = None
        if passage:
            if need_extra:
                bev_s, sw_s, pix_s, view_s, ld_s = side_out
            else:
                bev_s, sw_s, pix_s, view_s = side_out
            if bev_s.numel() == 0:
                pieces.append(features.new_zeros(b, 17, ny, nx))
            else:
                if b > 1:
                    bev_s = bev_s + (view_s // n) * (ny * nx)
                bev_s, ord_s = bev_s.sort()
                pix_s = pix_s[ord_s].int()
                sw_s = sw_s[ord_s]
                dr_s = torch.arange(len(bev_s), device=bev_s.device, dtype=torch.int32)
                f_s = torch.ones_like(bev_s, dtype=torch.bool)
                f_s[1:] = bev_s[1:] != bev_s[:-1]
                st_s = torch.where(f_s)[0].int()
                en_s = torch.cat((st_s[1:], st_s.new_tensor([len(bev_s)])))
                side_raw = pool(sw_s.reshape(1, 1, -1, 1, 1), prior, dr_s, pix_s, bev_s.int(),
                                (b, 1, ny, nx, 17), st_s, en_s - st_s).squeeze(2)
                pieces.append(passage_code(side_raw))
                if need_extra:
                    pts_s = points.float().reshape(-1, 3).index_select(0, ld_s[ord_s])
                    side_pack = (pts_s, sw_s, bev_s.long(), view_s[ord_s])
        out = torch.cat(pieces, 1)
        if return_layered_k4:
            from .priorocc_v4 import compute_layered_k4_batch
            live_d_ord = live_d_site[order]
            view_ord = view[order]
            pts_live = points.float().reshape(-1, 3).index_select(0, live_d_ord)
            rank_live = assignment.rank.reshape(-1).index_select(0, live_d_ord)
            tilt_flat = assignment.tilt.reshape(b, n, 17, h, w).permute(0, 1, 3, 4, 2).reshape(-1, 17)
            layered = compute_layered_k4_batch(
                pts_live, hits, bev.long(), ny, nx,
                prior.reshape(-1, 17), pixel.long(), view_ord, b, n,
                z_range=z_range, side_pack=side_pack, k_layers=4,
                rank_live=rank_live, tilt_flat=tilt_flat)
            return out, layered
        if return_vertical:
            live_d_ord = live_d_site[order]
            view_ord = view[order]
            pts_live = points.float().reshape(-1, 3).index_select(0, live_d_ord)
            rank_live = assignment.rank.reshape(-1).index_select(0, live_d_ord)
            vert = _compute_vertical_batch(
                pts_live, hits, rank_live, bev.long(), ny, nx,
                prior.reshape(-1, 17), pixel.long(), None, view_ord, b, n, z_range,
                side_pack=side_pack, return_low_c=return_low_c)
            return out, vert
        return out
    sides = surface_sides(p)
    if policy not in ('conditional', 'mass', 'trim'):
        raise ValueError('Expected conditional, mass, trim or nucleus priority')
    score = 'conditional' if policy == 'trim' else policy
    f = footprint(points.flatten(0, 1), p, assignment, sides, grid, score, triangle=True)
    width = f.index.size(1)
    keep = keep_sites(f, assignment, .1) if policy == 'trim' else f.index >= 0
    live = torch.where(keep.flatten())[0]
    if live.numel() == 0:
        c = features.size(2)+(17 if passage else 0)
        empty = features.new_zeros(b, c, ny, nx)+(p.sum()+features.sum())*0.
        if return_vertical:
            return empty, features.new_zeros(b, c_vert, ny, nx)
        return empty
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
    out = torch.cat(pieces, 1)
    if return_vertical:
        n_sites = width // 3 if width % 3 == 0 else width // 4
        sel = priority(p, assignment, sides, score).topk(n_sites, dim=1, sorted=False).indices
        pts_sel = points.flatten(0, 1).float().gather(1, sel[..., None].expand(-1, -1, -1, -1, 3))
        rank_sel = assignment.rank.gather(1, sel)
        n_rep = width // n_sites
        pts_live = pts_sel[:, :, None].expand(-1, -1, n_rep, -1, -1, -1).flatten(1, 2).reshape(-1, 3).index_select(0, live)
        rank_live = rank_sel[:, :, None].expand(-1, -1, n_rep, -1, -1).flatten(1, 2).flatten().index_select(0, live)
        hits_s = f.depth.flatten().index_select(0, live)
        sw_s = f.sides.flatten().index_select(0, live)
        view_s = live // (width * h * w)
        vert = _compute_vertical_batch(
            pts_live, hits_s, rank_live, bev.long(), ny, nx,
            prior.reshape(-1, 17), pixel.long(), sw_s, view_s, b, n, z_range,
            return_low_c=return_low_c)
        return out, vert
    return out
