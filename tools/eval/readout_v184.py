"""Fixed ridge probes on frozen features. Never optimized on a held-out scene."""
from collections import defaultdict
from typing import NamedTuple

import numpy as np

from tools.eval import features_v184 as features


class Moments(NamedTuple):
    count: int
    gram: np.ndarray
    rhs: np.ndarray


def add_moments(total, design, tasks, anchor):
    """Accumulate per-scene sufficient statistics. Empty supports are explicit."""
    for name, (topics, use, truth) in tasks.items():
        y = truth-anchor if name == 'labels' else truth
        x = design[use].astype(np.float64)
        part = Moments(len(x), x.T @ x, x.T @ y[use])
        if name in total:
            part = Moments(*(a+b for a, b in zip(total[name], part)))
        total[name] = part


def fit(training, ids, ridge=features.RIDGE):
    """Only training moments are supplied. All arms use the same fixed ridge."""
    size = sum(v.count for v in training)
    if not size:
        raise ValueError('No training support')
    gram = sum(v.gram[np.ix_(ids, ids)] for v in training)
    rhs = sum(v.rhs[ids] for v in training)
    return np.linalg.solve(gram+np.eye(len(ids))*size*ridge, rhs)


def splits(scenes, logs, replay):
    alternatives = {}
    for protocol in ('scene', 'log'):
        held = [s for s in scenes if (s == replay if protocol == 'scene' else logs[s] == logs[replay])]
        train = tuple(s for s in scenes if s not in held)
        if not train or replay in train or (protocol == 'log' and logs[replay] in {logs[s] for s in train}):
            raise ValueError('Overlapping cross fit')
        alternatives[protocol] = train
    return alternatives


def project(x):
    """Euclidean simplex projection for the additive class residual."""
    sorted_scores = np.sort(x, axis=1)[:, ::-1]
    cutoff = (sorted_scores.cumsum(1)-1.)/np.arange(1, x.shape[1]+1)
    return np.maximum(0., x-cutoff.max(1, keepdims=True))


def coefficients(by_scene, train, arms):
    """One independent fit per training split, arm and observation support."""
    result = {}
    keys = tuple(by_scene[train[0]])
    for arm, ids in arms.items():
        taps = []
        for name in keys:
            taps.append(fit([by_scene[s][name] for s in train], ids))
        cut = np.cumsum([w.shape[1] for w in taps])[:-1]
        result[arm] = (keys, cut, np.column_stack(taps))
    return result


def predict(design, anchor, tasks, fits, arms):
    """One matrix multiplication per method for all predeclared readouts."""
    for arm, ids in arms.items():
        keys, cut, w = fits[arm]
        if keys != tuple(tasks):
            raise ValueError('Prediction task order changed')
        values = design[:, ids].astype(np.float64) @ w
        outputs = {}
        for name, est in zip(tasks, np.split(values, cut, axis=1)):
            outputs[name] = project(est+anchor) if name == 'labels' else est.clip(0., 1.)
        if not np.isfinite(values).all():
            raise ArithmeticError('Nonfinite held-out score')
        yield arm, outputs


def multi(y, p):
    """Expected Brier over the visible quadrants. Each cell has weight one."""
    if (y.shape != p.shape or not np.allclose(p.sum(1), 1., rtol=0., atol=2.e-6)
            or not np.allclose(y.sum(1), 1., rtol=0., atol=2.e-6)):
        raise ValueError('Invalid multiclass probabilities')
    by_class = p*p + y*(1.-2.*p)
    correct = y[np.arange(len(y)), p.argmax(1)]
    return by_class.sum(1), correct, by_class


def binary(y, p):
    """Brier and threshold-0.5 accuracy including a half credit for ties."""
    return p*p + y*(1.-2.*p), .5+(y-.5)*np.sign(p-.5)


def totals():
    return defaultdict(lambda: np.zeros(4, np.float64))


def score(bank, parts, arm, predictions, tasks, subsets):
    """Store N, sum of expected Brier, correct counts and positive fractions."""
    for name, output in predictions.items():
        topics, use, truth = tasks[name]
        if not use.any():
            continue
        y, p = truth[use], output[use]
        masks = np.stack([v[use] for v in subsets.values()]).astype(np.float64)
        possible = masks.sum(1)
        if name == 'labels':
            for key, target, estimate in (('class17', y, p),
                    ('group9', *(features.groups(a, features.NU, True) for a in (y, p)))):
                loss, hit, by_class = multi(target, estimate)
                for j, (risk, support) in enumerate(zip(by_class.sum(0), target.sum(0))):
                    parts[arm, key, j] += [len(y), risk, support, 0.]
                for group, n, b, good in zip(subsets, possible, masks @ loss, masks @ hit):
                    if n:
                        bank[arm, key, group] += [n, b, good, 0.]
        else:
            loss, hit = binary(y, p)
            for j, key in enumerate(topics):
                aggregate = masks @ np.stack((loss[:, j], hit[:, j], y[:, j]), 1)
                for group, n, (b, ok, support) in zip(subsets, possible, aggregate):
                    if n:
                        bank[arm, key, group] += [n, b, ok, support]


def score_split(raw, x, y, settings, fits):
    """Apply the fixed fit to all test rows of a scene in the same order."""
    design, arms = raw
    tasks, subsets = features.observations(x, y)
    if any(not np.array_equal(ids, settings[k]) for k, ids in arms.items()):
        raise ValueError('Changed feature order')
    bank, parts = totals(), totals()
    score(bank, parts, 'raw', {'labels': x['anchor'].astype(np.float64)}, tasks, subsets)
    for arm, outputs in predict(design, x['anchor'], tasks, fits, arms):
        score(bank, parts, arm, outputs, tasks, subsets)
    return bank, parts
