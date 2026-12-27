"""What part of the teacher's class-depth relation fits in two latent factors?

This is an independent per-ray score fit. Neither a learned projection nor a
claim about the best attainable network accuracy. No GT enters the fit.
"""
import torch
from tools.eval import transfer_v208 as transfer

balance = transfer.balance
FIT = ('rank1', 'rank2', 'rank4', 'fixed_u', 'fixed_v')


def centered(y, w, s):
    """Remove row and column shifts in the product measure w_i s_c."""
    a = y.double().log()
    a = a-(a*s).sum(-1, keepdim=True)
    return a-(a*w).sum(1, keepdim=True)


def approximations(q, b, weights):
    """For equal-length rays, compare flexible and fixed interaction subspaces."""
    if q.shape != b.shape or q.ndim != 3 or weights.shape != (*q.shape[:2], 1):
        raise ValueError('Expected per-ray distributions')
    w = weights.double()/weights.double().sum(1, keepdim=True)
    base = q.double()/q.double().sum(-1, keepdim=True)
    s = (w*base).sum(1, keepdim=True)
    factor = w.sqrt()*s.sqrt()
    old = centered(q, w, s)*factor
    new = centered(b, w, s)*factor
    left, singular, right = torch.linalg.svd(old, full_matrices=False)
    # Floating point round-off cannot become an additional old basis vector.
    good = singular[:, :2] > 1.e-6
    left = left[:, :, :2]*good[:, None, :]
    right = right[:, :2]*good[:, :, None]
    _, spectrum, axes = torch.linalg.svd(new, full_matrices=False)
    scores = {f'rank{k}': (new@axes[:, :k].transpose(1, 2))@axes[:, :k] for k in (1, 2, 4)}
    scores.update(fixed_u=left@(left.transpose(1, 2)@new), fixed_v=(new@right.transpose(1, 2))@right)
    original_error = (left@(left.transpose(1, 2)@old)-old).square().sum((1, 2))
    energy = dict(target=new.square().sum((1, 2)), original=old.square().sum((1, 2)),
                  original_error=original_error, changed=(new-old).square().sum((1, 2)))
    if not torch.allclose(energy['target'], spectrum.square().sum(1), atol=1.e-11, rtol=1.e-10):
        raise ArithmeticError('Inconsistent score energy')
    for key, answer in scores.items():
        energy[key] = (new-answer).square().sum((1, 2))
    if any((energy['rank2'] > energy[key]+1.e-10).any() for key in ('fixed_u', 'fixed_v', 'rank1')):
        raise ArithmeticError('Fixed basis outperformed the unconstrained score fit')
    return {k: (a/factor).softmax(-1) for k, a in scores.items()}, energy


def largest_odds(y):
    """Largest absolute log cross ratio per ray, optimized over depths and classes."""
    l = y.double().log()
    upper = torch.triu_indices(l.shape[-1], l.shape[-1], 1)
    highest = torch.zeros(len(l), dtype=torch.float64)
    for part in upper.split(16, dim=1):
        diff = l[..., part[0]]-l[..., part[1]]
        highest = torch.maximum(highest, (diff.amax(1)-diff.amin(1)).amax(1))
    return highest


def fits(q, b, mass, pixel, gain, count=transfer.COUNT):
    if torch.is_grad_enabled() or q.shape != b.shape or q.shape != (len(pixel), 17):
        raise ValueError('Offline positive retained distributions required')
    w = mass.double()[:, None]
    w = w/balance.summed(w, pixel, count)[pixel]
    old = q.double()/q.double().sum(1, keepdim=True)
    marginal = balance.summed(old*w, pixel, count)
    size = torch.bincount(pixel, minlength=count)
    order = pixel.argsort(stable=True)
    offsets = size.cumsum(0)-size
    scores = {k: torch.empty_like(old) for k in FIT}
    values = {}
    for k in size.unique().tolist():
        if k == 0:
            continue
        use = (size == k).nonzero().flatten()
        site = order[offsets[use, None]+torch.arange(k)]
        if not torch.equal(pixel[site], use[:, None].expand_as(site)):
            raise ValueError('Mixed views')
        projected, stats = approximations(old[site], b[site], w[site])
        stats['old_odds'] = largest_odds(old[site])
        stats['desired_odds'] = largest_odds(b[site])
        for name, data in stats.items():
            if name not in values:
                values[name] = torch.zeros(count, dtype=torch.float64)
            values[name][use] = data
        for name, out in projected.items():
            scores[name][site] = out
    results, summary = {}, {}
    for name, kernel in scores.items():
        values64, n = balance.rebalance(kernel, marginal, w, pixel, count)
        answer = values64.float()
        error = (balance.summed(answer.double()*w, pixel, count)-marginal).abs().max()
        if (not torch.isfinite(answer).all() or (answer <= 0).any() or error > 2.e-6
                or (answer.double().sum(-1)-1.).abs().max() > 2.e-6):
            raise ArithmeticError('Marginal preservation failed')
        results[name] = answer
        summary[name+'_iters'] = n
        summary[name+'_marginal_error'] = float(error)
    # Two factors in [-1,1]^2, hence every interaction cross ratio is
    # bounded by the product of two coordinate differences times two.
    limit = 8.*abs(gain)
    if (values['old_odds'] > limit+1.e-5).any():
        raise ValueError('Current student exceeds the assumed factor bound')
    numeric = {key: float(x.sum()) for key, x in values.items() if not key.endswith('_odds')}
    summary.update(numeric, active=int((size > 0).sum()), multiple=int((size > 1).sum()),
                   threshold=limit, old_max=float(values['old_odds'].max()),
                   desired_max=float(values['desired_odds'].max()),
                   exceeds=int((values['desired_odds'] > limit+1.e-5).sum()))
    return results, summary
