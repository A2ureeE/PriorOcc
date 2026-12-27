"""Read the classes of retained 3D sites and test their relative assignment.

All scores evaluate predictions already computed for both competing depths.
No chosen class pair, support mask, or 3D location label enters the design.
"""
import numpy as np

from tools.eval import features_v184 as f, readout_v184 as fit


def targets(x, y):
    """Two site classifiers fitted only on observed, occupied center voxels."""
    topics, sets = f.observations(x, y)
    # Use exactly the same target supports as v184 for non-site tasks.
    for j in (0, 1):
        label = y['land'][:, j].astype(int)
        valid = (label >= 0) & (label < 17)
        if (valid & (x['candidate'][:, j] < 0)).any():
            raise ValueError('Target on absent candidate')
        truth = np.eye(17)[np.where(valid, label, 0)]
        topics[f'site{j}'] = f.Task((f'site{j}',), valid, truth)
    return topics, sets


def train_moments(store, matrix, x, y):
    """Fit site-specific class residuals relative to the original q(c|d)."""
    tasks, _ = targets(x, y)
    for j in (0, 1):
        name = f'site{j}'
        t = tasks[name]
        tasks[name] = t._replace(target=t.target-x['q'][:, j])
    fit.add_moments(store, matrix, tasks, x['anchor'])


def estimates(matrix, x, fits, arms):
    """Read out all outputs before inspecting any held targets."""
    yield 'raw', dict(labels=x['anchor'].astype(np.float64),
                      site0=x['q'][:, 0].astype(np.float64), site1=x['q'][:, 1].astype(np.float64))
    anchors = dict(labels=x['anchor'], site0=x['q'][:, 0], site1=x['q'][:, 1])
    for arm, ids in arms.items():
        keys, cut, w = fits[arm]
        values = matrix[:, ids].astype(np.float64) @ w
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite held-log estimate')
        outputs = {}
        for name, estimate in zip(keys, np.split(values, cut, axis=1)):
            if name in anchors:
                outputs[name] = fit.project(estimate+anchors[name])
            else:
                outputs[name] = estimate.clip(0., 1.)
        yield arm, outputs


def competing(x, y):
    """Post-hoc ordered label pairs, all predictions are fixed by this point.

    One test uses two actual occupied centers of different classes. A second
    uses two near first-hit bands, accepting a band only if its visible hits
    all have the same class. Neither criterion changes the selected depths.
    """
    truth = y['land'].astype(int)
    valid = ((truth >= 0) & (truth < 17)).all(1) & (truth[:, 0] != truth[:, 1])
    yield 'pair_site', valid, truth[valid]
    labels = y['hc'].astype(int)
    d = x['candidate'].astype(int)
    delta = np.abs(y['hd'].astype(int)[:, :, None]-d[:, None, :])
    near = (delta <= 1) & (labels[:, :, None] >= 0) & (d[:, None, :] >= 0)
    if (near.sum(2) > 1).any():
        raise ValueError('A quadrant hit matched two candidate bands')
    low = np.where(near, labels[:, :, None], 17).min(1)
    high = np.where(near, labels[:, :, None], -1).max(1)
    good = (low == high).all(1) & (low[:, 0] != low[:, 1])
    yield 'pair_first', good, low[good]


def margin(a, b, classes):
    """Positive favors factual pairing. Common additive class shifts cancel."""
    left, right = classes.T
    k = np.arange(len(a))
    if a.shape != b.shape or len(k) != len(left) or (left == right).any():
        raise ValueError('Need two distinct classes at two known sites')
    return .5*((a[k, left]-a[k, right])+(b[k, right]-b[k, left]))


def score_sites(bank, arm, predictions, tasks, groups):
    for j in (0, 1):
        name = f'site{j}'
        _, use, truth = tasks[name]
        if not use.any():
            continue
        score, credit, _ = fit.multi(truth[use], predictions[name][use])
        for category, subset in groups.items():
            test = subset[use]
            if test.any():
                bank[arm, name, category] += [test.sum(), score[test].sum(), credit[test].sum(), 0.]


def score_pairs(bank, arm, predictions, pairs, groups):
    for name, use, classes in pairs:
        if not use.any():
            continue
        gaps = margin(predictions['site0'][use], predictions['site1'][use], classes)
        if (np.abs(gaps) > 1.00001).any():
            raise ValueError('Captured q is not normalized')
        choice = .5+.5*np.sign(gaps)
        for category, subset in groups.items():
            take = subset[use]
            if take.any():
                bank[arm, name, category] += [take.sum(), gaps[take].sum(), choice[take].sum(),
                                              (gaps[take] == 0).sum()]


def evaluate(matrix, x, y, fits, arms):
    """The generator of predictions is label-free, labels only score rows."""
    tasks, groups = targets(x, y)
    pairs = list(competing(x, y))
    results, details, ranks = fit.totals(), fit.totals(), fit.totals()
    for arm, scores in estimates(matrix, x, fits, arms):
        score_sites(results, arm, scores, tasks, groups)
        score_pairs(ranks, arm, scores, pairs, groups)
        other = {k: p for k, p in scores.items() if k not in ('site0', 'site1')}
        fit.score(results, details, arm, other, tasks, groups)
    return results, details, ranks
