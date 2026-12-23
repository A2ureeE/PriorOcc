"""Does depth keep using the front-end prior? Synthetic two-ray CPU study.

Run in the repository with Python and NumPy. No changes to PriorOcc weights.
See doc/early_prior_study.md for the generator and limits of interpretation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from probe_early_prior import CLASSES, FEATURES, fit, sample, softmax


MODES = ('late', 'logits', 'direct', 'gate')
STEPS = (50, 250, 500, 1000, 2000)
AUX = .3


def forward(params, x):
    a, b, c, d = params
    h = np.tanh(x @ a + b)
    return h, h @ c + d


def backward(params, x, h, grad):
    dh = (grad @ params[2].T) * (1. - h * h)
    return [x.T @ dh, dh.sum(0), h.T @ grad, grad.sum(0)], dh @ params[0].T


def adam(params, state, grads, step, rate):
    m, v = state
    for i, g in enumerate(grads):
        m[i] = .9 * m[i] + .1 * g
        v[i] = .999 * v[i] + .001 * g**2
        lr = rate * (.1 if i < 4 else 1.)
        params[i] -= lr * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)


def init(seg, seed):
    rng = np.random.default_rng(seed)
    width, channels = 40, 2 * (FEATURES + 1 + CLASSES)
    return [w.copy() for w in seg] + [
        rng.standard_normal((channels, width)) / np.sqrt(channels), np.zeros(width),
        rng.standard_normal((width, 2)) / np.sqrt(width), np.zeros(2),
        np.zeros((channels, 1)), np.zeros(1)]


def side_input(raw, mode):
    if mode == 'late':
        return np.zeros_like(raw)
    if mode == 'logits':
        return raw
    return (softmax(raw) - 1. / CLASSES) * 2.


def fuse(params, x, cues, side, mode):
    n = len(x)
    pairs = np.concatenate([x.reshape(n, -1), cues, side.reshape(n, -1)], axis=1)
    if mode != 'gate':
        return pairs, pairs, None
    # An experimental, unconstrained gate for the explicit prior, not in Next.
    g = 1. / (1. + np.exp(-(pairs @ params[8] + params[9])))
    tx = pairs.copy()
    tx[:, -2 * CLASSES:] *= g
    return pairs, tx, g


def gradients(params, data, mode):
    x, cues, labels, depth = data
    n = len(x)
    image = x.reshape(-1, FEATURES)
    hidden, raw = forward(params[:4], image)
    p = softmax(raw)
    pairs, tx, gate = fuse(params, x, cues, side_input(raw, mode), mode)
    h, logits = forward(params[4:8], tx)
    err = softmax(logits)
    err[np.arange(n), depth[:, 0]] -= 1.
    geom, dtx = backward(params[4:8], tx, h, err / n)
    side = slice(-2 * CLASSES, None)
    ds = dtx[:, side]
    gate_grad = []
    if gate is not None:
        dg = (ds * pairs[:, side]).sum(1, keepdims=True) * gate * (1 - gate)
        gate_grad = [pairs.T @ dg, dg.sum(0)]
        ds = ds * gate + dg @ params[8][side].T
    ds = ds.reshape(-1, CLASSES)
    dr = p.copy()
    dr[np.arange(2 * n), labels.ravel()] -= 1.
    dr *= AUX / (2 * n)
    if mode == 'logits':
        dr += ds
    elif mode != 'late':
        dr += 2. * p * (ds - (ds * p).sum(1, keepdims=True))
    semantic, _ = backward(params[:4], image, hidden, dr)
    return semantic + geom + gate_grad


def audit(params, data, mode):
    x, cues, labels, depth = data
    _, raw = forward(params[:4], x.reshape(-1, FEATURES))
    side = side_input(raw, mode).reshape(len(x), 2, CLASSES)

    def run(z):
        _, tx, gate = fuse(params, x, cues, z, mode)
        _, logits = forward(params[4:8], tx)
        return softmax(logits)[:, 1], gate

    prob, gate = run(side)
    y = depth[:, 0]
    hit = (prob > .5) == y
    seg = raw.argmax(1).reshape(labels.shape) == labels
    result = dict(acc=100 * hit.mean(), seg=100 * seg.mean())
    if gate is not None:
        result['gate'] = float(gate.mean())
    for name, alt in [('shuffle', np.roll(side, 1, axis=0)), ('zero', np.zeros_like(side))]:
        other, _ = run(alt)
        changed = (prob > .5) != (other > .5)
        result[name + '_pp'] = 100 * (hit.mean() - ((other > .5) == y).mean())
        result[name + '_flip'] = 100 * changed.mean()
        result[name + '_prob'] = 100 * np.abs(prob - other).mean()
    return result


def experiment(seed, steps=STEPS, test_size=4096, train_regime='standard', fresh=False):
    rng = np.random.default_rng(seed)
    bank = rng.normal(size=(CLASSES, 3, FEATURES))
    x, _, labels, _ = sample(rng, bank, 4096)
    seg = fit(x.reshape(-1, FEATURES), labels.ravel(), CLASSES, seed + 200)
    rng.normal(size=(FEATURES, CLASSES))  # match earlier probe's random map draw
    train = sample(rng, bank, 8192, train_regime)
    test = sample(rng, bank, test_size, train_regime)
    gap = sample(rng, bank, test_size, 'same_class_gap')
    rows = []
    for mode in MODES:
        params = init(seg, seed + 400)
        state = ([0] * len(params), [0] * len(params))
        order = np.random.default_rng(seed + 600)
        for step in range(1, max(steps) + 1):
            if fresh:
                batch = sample(order, bank, 128, train_regime)
            else:
                idx = order.integers(len(train[0]), size=128)
                batch = tuple(t[idx] for t in train)
            grads = gradients(params, batch, mode)
            # Warm-started segmentation layers run at a tenth of the depth LR.
            adam(params, state, grads, step, .008)
            if step in steps:
                row = audit(params, test, mode)
                row['gap'] = audit(params, gap, mode)['acc']
                row.update(mode=mode, step=step, seed=seed)
                rows.append(row)
    return rows


def summarize(rows):
    print('Synthetic depth accuracy and sensitivity. Units: % or percentage points.')
    print('  mode step   depth  2D-acc  vs-late  shuffle   flips   abs-dp    zero   gap-acc  gate')
    for step in sorted({r['step'] for r in rows}):
        base = {r['seed']: r['acc'] for r in rows if r['mode'] == 'late' and r['step'] == step}
        for mode in MODES:
            current = [r for r in rows if r['step'] == step and r['mode'] == mode]
            gain = np.mean([r['acc'] - base[r['seed']] for r in current])
            def avg(key):
                return np.mean([r[key] for r in current])
            gate = f"{avg('gate'):.3f}" if mode == 'gate' else '-'
            print(f"{mode:>6} {step:4} {avg('acc'):7.2f} {avg('seg'):7.2f} {gain:+8.2f} "
                  f"{avg('shuffle_pp'):+8.2f} {avg('shuffle_flip'):7.2f} "
                  f"{avg('shuffle_prob'):8.2f} {avg('zero_pp'):+7.2f} {avg('gap'):9.2f}  {gate}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=0)
    parser.add_argument('--train-regime', choices=('standard', 'independent'), default='standard')
    parser.add_argument('--fresh', action='store_true',
                        help='Generate new examples each step instead of resampling 8192 pairs')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.seeds <= 0 or args.start_seed < 0:
        parser.error('Need positive --seeds and nonnegative --start-seed')
    rows = []
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        rows.extend(experiment(seed, train_regime=args.train_regime, fresh=args.fresh))
    summarize(rows)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(regime=args.train_regime, fresh=args.fresh, rows=rows),
                                          indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
