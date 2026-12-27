"""Offline label-leaking diagnostic. Never import this into a student or predictor.

The two coordinates of each positive depth/class table are its class totals
and all log cross ratios. Depth totals always stay at their input values.
"""
import torch


MODES = ('clean', 'marginal', 'pairing', 'both')


def summed(values, pixel, count):
    return values.new_zeros((count, values.shape[1])).index_add_(0, pixel, values)


def rebalance(kernel, wanted, weight, pixel, count):
    """Scale each pixel's table to prescribed class totals and row weights.

    Every update multiplies only a class column or a whole depth row.
    Shrink to unconverged pixels so a single sharp distribution does not
    force a long loop over every camera. Both inputs have full support.
    """
    if kernel.dtype != torch.float64 or wanted.dtype != torch.float64:
        raise ValueError('Balance in float64')
    out = kernel.clone()
    use = torch.arange(len(pixel))
    for iteration in range(1025):
        current = summed(out[use] * weight[use], pixel[use], count)
        bad = (current - wanted).abs().amax(1) > 2.e-10
        use = use[bad[pixel[use]]]
        if len(use) == 0:
            return out, iteration
        if iteration == 1024:
            break
        # Work only on the active rows. There may be empty camera cells.
        group = pixel[use]
        updated = out[use] * (wanted[group] / current[group])
        out[use] = updated / updated.sum(1, keepdim=True)
    raise ArithmeticError('Oracle balancing did not converge')


def cross_error(base, candidate, pixel, count):
    """Bound every 2 by 2 log cross-ratio change without enumerating pairs."""
    ratio = candidate.double().log() - base.double().log()
    residual = ratio - ratio[:, :1]
    # If every row is constant across depth after subtracting its first
    # class, the two matrices differ only by row and column factors.
    last = pixel.new_zeros(count).scatter_reduce_(0, pixel, torch.arange(len(pixel)), 'amax')
    return float(4 * (residual - residual[last[pixel]]).abs().max())


def targets(q, pixel, count, depth, hits):
    """Use the labels of retained visible quadrant endpoints at each depth.

    Different quadrants at the same pixel and depth contribute equal votes.
    No spreading to a nearest depth or to other cells is permitted.
    """
    hd, hc = hits
    if (hd.shape != hc.shape or hd.shape != (4, count) or (depth < 0).any()
            or (depth >= 88).any() or (hc < -1).any() or (hc >= q.shape[1]).any()):
        raise ValueError('Invalid quadrant supervision')
    index = pixel.new_full((count, 88), -1)
    index[pixel, depth] = torch.arange(len(q))
    if int((index >= 0).sum()) != len(q):
        raise ValueError('Duplicate pixel/depth')
    k, p = torch.where(hc >= 0)
    d = hd[k, p]
    if (d < 0).any() or (d >= 88).any():
        raise ValueError('Invalid annotated depth')
    site = index[p, d]
    valid = site >= 0
    pos, cls = site[valid], hc[k, p][valid]
    votes = torch.bincount(pos*q.shape[1] + cls, minlength=q.numel()).view_as(q).double()
    return votes, pos, cls, len(k)


def variants(q, mass, pixel, count, depth, hits):
    """Build all four combinations before any BEV reduction or output readout."""
    if (torch.is_grad_enabled() or q.device.type != 'cpu' or q.ndim != 2
            or q.dtype != torch.float32 or mass.dtype != q.dtype or not len(q)
            or not torch.isfinite(q).all() or not torch.isfinite(mass).all()
            or (q <= 0).any() or (mass <= 0).any() or (q.sum(1)-1).abs().max() > 2.e-6
            or pixel.shape != mass.shape or pixel.shape != depth.shape
            or pixel.shape != (len(q),) or (pixel < 0).any() or (pixel >= count).any()):
        raise ValueError('Require positive sparse CPU probabilities outside autograd')
    votes, pos, cls, total = targets(q, pixel, count, depth, hits)
    seen = votes.sum(1, keepdim=True)
    active = seen[:, 0] > 0
    cells = torch.bincount(pixel[active], minlength=count)
    changed = cells[pixel] > 0
    base = q.double() / q.double().sum(1, keepdim=True)
    both = torch.where(active[:, None], .5*(base + votes/seen.clamp_min(1)), base)
    w = mass.double()[:, None]
    weight = w / summed(w, pixel, count)[pixel]
    original = summed(base*weight, pixel, count)
    target = summed(both*weight, pixel, count)
    m, im = rebalance(base, target, weight, pixel, count)
    a, ia = rebalance(both, original, weight, pixel, count)
    arms = dict(clean=q, marginal=m.float(), pairing=a.float(), both=both.float())
    stats = dict(points=len(q), mass=float(w.sum()), labels=total,
                 retained=len(pos), sites=int(active.sum()), cells=int((cells > 0).sum()),
                 mixed_depth_cells=int((cells > 1).sum()),
                 marginal_iters=im, pairing_iters=ia)
    for key, candidate in arms.items():
        if key != 'clean':
            # Keep untouched cells bit-identical, including any float32 rounding.
            candidate[~changed] = q[~changed]
            if key == 'both':
                candidate[~active] = q[~active]
        prior = q if key in ('clean', 'marginal') else arms['both']
        desired = arms['both'] if key in ('marginal', 'both') else q
        norm = float((candidate.double().sum(1)-1).abs().max())
        mdiff = summed((candidate.double()-desired.double())*weight, pixel, count)
        cdiff = float(mdiff.abs().max())
        odiff = cross_error(prior, candidate, pixel, count)
        if (not torch.isfinite(candidate).all() or (candidate <= 0).any()
                or norm > 2.e-6 or cdiff > 2.e-6 or odiff > 1.e-5):
            raise ArithmeticError('Oracle constraints not satisfied after FP32 roundtrip')
        true = candidate[pos, cls].double()
        values = dict(norm_error=norm, marginal_error=cdiff, odds_error=odiff,
                      moved=float(.5 * (w*(candidate.double()-q.double()).abs()).sum()),
                      correct_mass=float((mass[pos].double()*true).sum()),
                      log_score=float(true.log2().sum()), hit=int((candidate[pos].argmax(1) == cls).sum()))
        stats.update({key+'_'+name: value for name, value in values.items()})
    return arms, stats


def visible_pairs(arms, pixel, depth, count, pairs):
    """Additional cross-check on the exact annotated 2x2 tables of v170."""
    p, a, b, c, f = pairs.unbind(1)
    idx = pixel.new_full((count, 88), -1)
    idx[pixel, depth] = torch.arange(len(pixel))
    i, j = idx[p, a], idx[p, b]
    use = (i >= 0) & (j >= 0)
    i, j, c, f = (k[use] for k in (i, j, c, f))
    stats = dict(pairs=len(pairs), pair_retained=len(i))
    prior = {}
    for name in MODES:
        q = arms[name]
        pos = q[i, c].double().log() + q[j, f].double().log()
        neg = q[i, f].double().log() + q[j, c].double().log()
        odds = pos-neg
        reference = 'both' if name in ('pairing', 'both') else 'clean'
        torch.testing.assert_close(odds, prior.setdefault(reference, odds), rtol=0., atol=1.e-5)
        win = (odds > 1.e-6).double() + .5*(odds.abs() <= 1.e-6).double()
        stats[name+'_wins'] = float(win.sum())
        stats[name+'_true_bits'] = float(pos.sum()/0.6931471805599453)
        stats[name+'_swap_bits'] = float(neg.sum()/0.6931471805599453)
    return stats
