"""Offline current-image interventions using frozen 3D posteriors.

Given retained depth samples, construct every variant without reading labels,
visibility masks, future poses or previous frames. These are not inference
rules. The additional model is used to test a possible training signal.
"""
import torch
from tools.eval import oracle_v181 as balance

MODES = ('clean', 'marginal', 'pairing', 'both', 'ray', 'self', 'physical', 'lidar')
COUNT = 6*16*44


def query(logits, xyz, transform=None):
    """Return occupied class mass, never conditioning on a ground-truth event."""
    if logits.shape != (200, 200, 16, 18) or xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError('Expected XYZC scores and retained world points')
    if transform is not None:
        if transform.shape != (4, 4) or transform.dtype != torch.float64:
            raise ValueError('Require a double-precision rigid ego transform')
        xyz = xyz.double()@transform[:3, :3].T+transform[:3, 3]
    ijk = ((xyz-xyz.new_tensor([-40., -40., -1.]))/.4).floor().long()
    valid = ((ijk >= 0) & (ijk < ijk.new_tensor([200, 200, 16]))).all(-1)
    if transform is None and not valid.all():
        raise ValueError('A selected site is outside the occupancy volume')
    masses = torch.zeros(len(xyz), 17, dtype=torch.float64)
    masses[valid] = logits[tuple(ijk[valid].T)].double().softmax(-1)[:, :17]
    return masses, valid


def alternatives(q, w, idx, ext, own, shifted, lidar, count=COUNT):
    """Separate class totals, depth pairing, occupancy weight and model identity."""
    if (torch.is_grad_enabled() or not q.numel() or q.shape != (len(w), 17)
            or idx.shape != w.shape or q.device.type != 'cpu' or (q <= 0).any() or (w <= 0).any()
            or int(idx.min()) < 0 or int(idx.max()) >= count
            or (q.double().sum(-1)-1.).abs().max() > 2.e-6
            or any(r.shape != q.shape or r.dtype != torch.float64 or (r < 0.).any()
                   or (r.sum(-1) > 1.+1.e-9).any() for r in (ext, own, shifted, lidar))):
        raise ValueError('Malformed occupied mass or active sites')

    def total(value):
        return balance.summed(value, idx, count)

    weights = w.double()[:, None]
    weights = weights/total(weights)[idx]
    base = q.double()/q.double().sum(-1, keepdim=True)

    def mix(r):
        return base*(1.-.5*r.sum(-1, keepdim=True))+.5*r

    full = mix(ext)
    old = total(base*weights)
    requested = total(full*weights)
    marg, im = balance.rebalance(base, requested, weights, idx, count)
    pair, ip = balance.rebalance(full, old, weights, idx, count)
    # Redistribute each ray's teacher classes in proportion to the original
    # site-wise teacher occupancy. This preserves every teacher gate and
    # preserves the depth-weighted total of every class on the ray.
    sums = total(ext*weights)
    mean = sums/sums.sum(-1, keepdim=True).clamp_min(1.e-300)
    ray = mix(mean[idx]*ext.sum(-1, keepdim=True))
    variants = dict(clean=q, marginal=marg.float(), pairing=pair.float(), both=full.float(),
                    ray=ray.float(), self=mix(own).float(), physical=mix(shifted).float(),
                    lidar=mix(lidar).float())
    errors = []
    for name, pred in variants.items():
        if (not pred.isfinite().all() or pred.min() <= 0.
                or (pred.double().sum(-1)-1.).abs().max() > 2.e-6):
            raise ArithmeticError('Broken conditional probability')
        if name in ('marginal', 'ray', 'both', 'pairing'):
            goal = old if name == 'pairing' else requested
            errors.append(float((total(pred.double()*weights)-goal).abs().max()))
    odds = max(balance.cross_error(q, variants['marginal'], idx, count),
               balance.cross_error(variants['both'], variants['pairing'], idx, count))
    if tuple(variants) != MODES or max(errors) > 2.e-6 or odds > 1.e-5:
        raise ArithmeticError('Changed marginals or cross ratios')
    return variants, dict(max_marginal_error=max(errors), max_log_odds_error=odds,
                          iterations=max(im, ip), sites=len(q), pixels=int((old.sum(1) > 0).sum()),
                          kept_mass=float(w.double().sum()),
                          external_gate=float(ext.sum(1).mean()), own_gate=float(own.sum(1).mean()))


def depth_scores(mass, pixels, depth, ext, own, shifted, lidar, count=COUNT):
    """Scores on the same retained support. No free-space product down the ray."""
    if (pixels.shape != mass.shape or mass.shape != depth.shape or (mass <= 0).any()
            or depth.min() < 0 or depth.max() >= 88):
        raise ValueError('Wrong selected depths')
    live = torch.zeros(count, 88, dtype=torch.bool)
    live[pixels, depth] = True
    if live.sum() != len(depth):
        raise ValueError('Repeated depth candidate')
    g, u, v, l = [x.sum(-1) for x in (ext, own, shifted, lidar)]
    e = torch.ones_like(g)
    m = mass.double()
    table = {}
    for name, scores in dict(uniform=e, student=m, teacher=g, product=m*g,
                             own=m*u, physical=m*v, lidar=m*l).items():
        x = torch.zeros_like(live, dtype=torch.float64)
        x[pixels, depth] = scores
        # Missing physical sites cannot provide evidence. A wholly absent
        # ray falls back to the original, as does any underflowed ray.
        total = x.sum(-1, keepdim=True)
        p = x/total.clamp_min(1.e-300)
        table[name] = p if name in ('student', 'uniform') else torch.where(
            total > 0, p, table['student'])
    return live, table
