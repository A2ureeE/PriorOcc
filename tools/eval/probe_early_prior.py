"""A two-ray CPU control for early semantic cues. Synthetic data only.

Two adjacent image features have noisy depth cues. The query is less certain
than its neighbour. Both true depth layers are equally likely for every class.
A shared image classifier is trained separately and frozen for all arms.
A tiny depth classifier places the query onto one of those layers. Every arm
uses the same predicted class when scoring the placed query. No real images,
occupancy decoder, temporal model or ground-truth semantics at inference.
"""
import argparse

import numpy as np


CLASSES, FEATURES = 6, 10


def softmax(x):
    y = np.exp(x - x.max(axis=-1, keepdims=True))
    return y / y.sum(axis=-1, keepdims=True)


def logits(weights, x):
    a, b, c, d = weights
    return np.tanh(x @ a + b) @ c + d


def predict(weights, x):
    return softmax(logits(weights, x))


def fit(x, y, out, seed, steps=500, weight=None):
    """Minibatch cross-entropy, same initialization and example order across arms."""
    gen = np.random.default_rng(seed)
    width = 40
    a = gen.standard_normal((x.shape[1], width)) / np.sqrt(x.shape[1])
    c = gen.standard_normal((width, out)) / np.sqrt(width)
    params = [a, np.zeros(width), c, np.zeros(out)]
    m = [np.zeros_like(t) for t in params]
    v = [np.zeros_like(t) for t in params]
    for step in range(1, steps + 1):
        idx = gen.integers(len(x), size=128)
        xx = x[idx]
        h = np.tanh(xx @ a + params[1])
        err = softmax(h @ c + params[3])
        err[np.arange(len(idx)), y[idx]] -= 1.
        if weight is not None:
            err *= weight[idx, None]
        err /= len(idx)
        dh = (err @ c.T) * (1. - h * h)
        grads = [xx.T @ dh, dh.sum(0), h.T @ err, err.sum(0)]
        for i, g in enumerate(grads):
            m[i] = .9 * m[i] + .1 * g
            v[i] = .999 * v[i] + .001 * g**2
            params[i] -= .008 * (m[i] / (1 - .9**step)) / (np.sqrt(v[i] / (1 - .999**step)) + 1e-8)
    return params


def sample(gen, bank, n, regime='standard'):
    # Distinct surfaces may share a semantic class. Two unrelated depths
    # can also quantize to the same layer. The surface ID is never an input.
    same = gen.random(n) < .6
    label = gen.integers(CLASSES, size=(n, 2))
    label[same, 1] = label[same, 0]
    depth = gen.integers(2, size=(n, 2))
    depth[same, 1] = depth[same, 0]
    if regime == 'independent':
        depth[:, 1] = gen.integers(2, size=n)
    if regime == 'class_edge_flat':
        label[:, 1] = (label[:, 0] + gen.integers(1, CLASSES, size=n)) % CLASSES
        depth[:, 1] = depth[:, 0]
    if regime == 'same_class_gap':
        label[:, 1] = label[:, 0]
        depth[:, 1] = 1 - depth[:, 0]
    cues = (2 * depth - 1) + gen.normal(size=(n, 2)) * [1.75, .65]
    style = gen.integers(3, size=(n, 2))
    noise = 1.20 if regime == 'noisy' else .65
    x = bank[label, style] + noise * gen.normal(size=(n, 2, FEATURES))
    return x, cues, label, depth


def inputs(data, seg, random_map, scale):
    x, cues, _, _ = data
    raw = logits(seg, x)
    q = softmax(raw)
    # Fixed-width side channels. The late arm zeros them, so the appearance
    # control also supplies 12 active but semantically unsupervised channels.
    visual = np.tanh(x @ random_map)
    prob = (q - 1. / CLASSES) * 2.
    pooled = np.broadcast_to(prob.mean(1, keepdims=True), prob.shape)

    def join(side):
        return np.concatenate([x.reshape(len(x), -1), cues, side.reshape(len(x), -1)], 1)

    features = dict(late=join(np.zeros_like(visual)), appearance=join(visual),
                    logits=join(raw), scaled=join(raw / scale),
                    pooled=join(pooled), prob=join(prob))
    return features, q[:, 0].argmax(1)


def experiment(seed, steps=500, test_size=4096):
    gen = np.random.default_rng(seed)
    bank = gen.normal(size=(CLASSES, 3, FEATURES))
    x, _, labels, _ = sample(gen, bank, 4096)
    seg = fit(x.reshape(-1, FEATURES), labels.ravel(), CLASSES, seed + 200, steps)
    projection = gen.normal(size=(FEATURES, CLASSES)) / np.sqrt(FEATURES)
    train = sample(gen, bank, 8192)
    scale = logits(seg, train[0]).std()
    features, _ = inputs(train, seg, projection, scale)
    target = train[3][:, 0]
    models = {k: fit(v, target, 2, seed + 400, steps) for k, v in features.items()}
    # Only this arm uses the training class/depth pair to change loss weights.
    hard = (train[2][:, 0] == train[2][:, 1]) & (train[3][:, 0] != train[3][:, 1])
    weight = 1. + hard
    models['double'] = fit(features['prob'], target, 2, seed + 400, steps,
                           weight / weight.mean())
    scores = {}
    for regime in ('standard', 'noisy', 'independent', 'same_class_gap', 'class_edge_flat'):
        data = sample(gen, bank, test_size, regime)
        features, cls = inputs(data, seg, projection, scale)
        correct = cls == data[2][:, 0]
        target = data[3][:, 0]
        features['double'] = features['prob']
        hits = {k: predict(model, features[k]).argmax(1) == target
                for k, model in models.items()}
        # Move only the two prior vectors across examples. Keep the raw features,
        # cues, final semantic decision and trained geometry weights fixed.
        shifted = features['prob'].copy()
        shifted[:, -2 * CLASSES:] = np.roll(shifted[:, -2 * CLASSES:], 1, axis=0)
        hits['shuffled'] = predict(models['prob'], shifted).argmax(1) == target
        scores[regime] = {k: np.array([v.mean(), (correct & v).mean()]) * 100
                          for k, v in hits.items()}
        scores[regime]['class'] = np.array([correct.mean(), correct.mean()]) * 100
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--start-seed', type=int, default=0)
    args = parser.parse_args()
    if args.seeds <= 0 or args.start_seed < 0:
        parser.error('Need positive --seeds and nonnegative --start-seed')
    results = [experiment(s) for s in range(args.start_seed, args.start_seed + args.seeds)]
    print('Synthetic only. Each entry is depth / (depth AND class) accuracy in %.')
    print('Seeds %d..%d, 4096 test pairs per seed per condition.' %
          (args.start_seed, args.start_seed + args.seeds - 1))
    names = [k for k in results[0]['standard'] if k != 'class']
    print(f'{"condition":16} {"class":>6}', ' '.join(f'{k:>12}' for k in names))
    for regime in results[0]:
        values = {k: np.stack([r[regime][k] for r in results]) for k in names}
        acc = np.mean([r[regime]['class'][0] for r in results])
        print(f'{regime:16} {acc:6.2f}', ' '.join(
            '%6.2f/%5.2f' % tuple(values[k].mean(0)) for k in names))
        for a, b in [('prob', 'late'), ('prob', 'appearance'), ('prob', 'logits'),
                     ('prob', 'pooled'), ('double', 'prob')]:
            diff = (values[a] - values[b])[:, 0]
            sd = diff.std(ddof=1) if len(diff) > 1 else float('nan')
            print(f'  {a} - {b}: depth {diff.mean():+.3f} pp, '
                  f'seed SD {sd:.3f}, wins {(diff > 0).sum()}/{len(diff)}')


if __name__ == '__main__':
    main()
