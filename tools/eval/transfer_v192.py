"""Train-only residual transfer on fixed original 256-dimensional FPN features.

Use exactly the same regularized solution for the original ground truth in
every arm. The additional target lives in another readout space. Its linear
contribution can be summed into the same weights before prediction.
"""
from typing import NamedTuple

import numpy as np

from tools.eval import assignment_v192 as assign, readout_v184 as fit


SIGNALS = ('row', 'near', 'half_row', 'neighbor', 'aligned', 'local')
TARGETS = (*SIGNALS, 'detail')
ROLES = ('labels', 'site0', 'site1')
PENALTY = .01


def image(net):
    """Original camera FPN and the mean of the 43 *other* cells in this row."""
    if net.ndim != 5 or net.shape[1:] != (6, 256, 16, 44):
        raise ValueError('Expected images, cameras and native FPN geometry')
    full = net.transpose(0, 1, 3, 4, 2).astype(np.float32, copy=False)
    background = (full.sum(3, dtype=np.float64, keepdims=True)-full)/43.
    design = np.column_stack((full.reshape(-1, 256), background.reshape(-1, 256)))
    if not np.isfinite(design).all():
        raise ValueError('Nonfinite FPN')
    return design


def reference_arms(arms):
    selected = {k: arms[k] for k in ('student', *SIGNALS)}
    if {len(indices) for indices in selected.values()} != {378}:
        raise ValueError('Unequal context widths')
    return selected


def reference_targets(store, matrix, x, y):
    """Repeat the same v192 teacher regressions, omitting unused binary tasks."""
    topics, _ = assign.targets(x, y)
    subset = {k: topics[k] for k in ROLES}
    for j in (0, 1):
        name = f'site{j}'
        t = topics[name]
        subset[name] = t._replace(target=t.target-x['q'][:, j])
    fit.add_moments(store, matrix, subset, x['anchor'])


def signals(matrix, x, fitted, arms):
    """Residuals of bounded diagnostic distributions on training examples."""
    values = dict(assign.estimates(matrix, x, fitted, reference_arms(arms)))
    summary = {}
    for role in ROLES:
        pure = values['student'][role]
        items = [values[a][role]-pure for a in SIGNALS]
        items.append(values['aligned'][role]-values['near'][role])
        summary[role] = np.stack(items, 1)
    return summary, values


def contributions(bank, design, x, y, signal):
    """Accumulate one float64 normal matrix per supervision support."""
    tasks, _ = assign.targets(x, y)
    raw = dict(labels=x['anchor'], site0=x['q'][:, 0], site1=x['q'][:, 1])
    for key in ROLES:
        _, use, truth = tasks[key]
        features = np.column_stack((design[use], np.ones(int(use.sum()))))
        values = signal[key][use]
        hit = truth[use]-raw[key][use]
        labels = np.column_stack((hit, values.reshape(len(hit), 17*len(TARGETS))))
        if key not in bank:
            bank[key] = [features.T @ features, features.T @ labels]
        else:
            bank[key][0] += features.T @ features
            bank[key][1] += features.T @ labels


class Solution(NamedTuple):
    beta: np.ndarray
    intercept: np.ndarray
    training_mean: np.ndarray
    n: int
    ridge: float


def solve(gram, rhs, width):
    """Ordinary ridge with unpenalized intercept, at v189's central penalty."""
    if (width not in (256, 512) or gram.shape != (513, 513)
            or rhs.shape != (513, (len(TARGETS)+1)*17) or gram[-1, -1] <= 0.):
        raise ValueError('Missing or incompatible supervision')
    n = gram[-1, -1]
    xm = gram[:width, -1]/n
    ym = rhs[-1]/n
    covariance = gram[:width, :width]/n-np.outer(xm, xm)
    joint = rhs[:width]/n-np.outer(xm, ym)
    scale = np.diag(covariance)[:256].mean()
    if not np.isfinite(scale) or scale <= 0.:
        raise ValueError('Invalid training feature variance')
    ridge = PENALTY*scale
    coeff = np.linalg.solve(covariance+np.eye(width)*ridge, joint)
    bias = ym-xm @ coeff
    return Solution(coeff, bias, ym[17:].reshape(-1, 17), int(n), float(ridge))


def transfer(design, original, model):
    """No SegFormer feature, location annotation or label enters this function."""
    readout = design[:, :len(model.beta)] @ model.beta+model.intercept
    result = readout.reshape(-1, len(TARGETS)+1, 17)
    true_part = original+result[:, 0]
    predictions = dict(direct=fit.project(true_part))
    for j, arm in enumerate(TARGETS):
        predictions[arm] = fit.project(true_part+result[:, j+1])
    return predictions, result[:, 1:]


def deploy(design, x, models):
    raw = dict(labels=x['anchor'], site0=x['q'][:, 0], site1=x['q'][:, 1])
    by_arm, signals = {}, {}
    for role in ROLES:
        estimated, signals[role] = transfer(design, raw[role], models[role])
        for name, probs in estimated.items():
            by_arm.setdefault(name, {})[role] = probs
    return by_arm, signals


def audit_reconstruction(bank, signals, targets, models, tasks, groups):
    """Aggregate first, compare SSE with zero and the training residual mean."""
    for role in ROLES:
        _, use, _ = tasks[role]
        if not use.any():
            continue
        pred, truth = signals[role][use], targets[role][use]
        centered = truth-models[role].training_mean[None]
        prior = (truth*truth).sum(2)
        constant = (centered*centered).sum(2)
        residual = ((truth-pred)**2).sum(2)
        inner = (truth*pred).sum(2)
        for group in ('all', 'mixed', 'single', 'pedestrian', 'dynamic', 'same_vehicle'):
            pick = groups[group][use]
            if not pick.any():
                continue
            parts = np.column_stack((np.full(len(TARGETS), pick.sum()), prior[pick].sum(0),
                                     constant[pick].sum(0), residual[pick].sum(0), inner[pick].sum(0)))
            for j, arm in enumerate(TARGETS):
                key = role, arm, group
                if key in bank:
                    bank[key] += parts[j]
                else:
                    bank[key] = parts[j].copy()


def evaluate(by_arm, x, y, banks):
    """Score the actual held labels for all equal-cost student predictions."""
    tasks, groups = assign.targets(x, y)
    pairs = list(assign.competing(x, y))
    summary, pieces, ranks = banks
    for name, values in by_arm.items():
        fit.score(summary, pieces, name, dict(labels=values['labels']), tasks, groups)
        assign.score_sites(summary, name, values, tasks, groups)
        assign.score_pairs(ranks, name, values, pairs, groups)
    return tasks, groups
