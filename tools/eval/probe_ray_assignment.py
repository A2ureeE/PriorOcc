"""CPU experiments on the actual ray operators. No dataset or model scores."""
import argparse
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F


RAY = runpy.run_path(str(Path(__file__).resolve().parents[2] /
                        'projects/mmdet3d_plugin/models/model_utils/ray_coupling.py'))
OPS = (RAY['couple'], RAY['ordered_split'])


def pairs(n, generator, signal):
    """Two observed classes and depths. Independent errors on both marginals."""
    def noise():
        return torch.randn(n, generator=generator)

    side = torch.randint(2, (n,), generator=generator)
    sign = 2 * side - 1
    share = torch.randint(1, 10, (n,), generator=generator).float() / 10
    # The observed class at the near bin is side. No labels go to the operator.
    depth = (torch.logit(share) + .55 * noise()).sigmoid()
    cls = (-sign * torch.logit(share) + .55 * noise()).sigmoid()
    cue = sign * signal + noise()
    return (torch.stack((depth, 1 - depth), 1), torch.stack((cls, 1 - cls), 1),
            cue, torch.stack((side, 1 - side), 1))


def scores(op, data, weight):
    p, q, cue, y = data
    order = weight * torch.stack((cue, -cue), 1)
    r, t = op(p, q, order)
    prob = q[:, None, :] * (1 + r[:, :, None] * t[:, None, :])
    observed = prob.gather(2, y[:, :, None]).squeeze(-1)
    return -observed.clamp_min(1e-6).log().mean(), (prob.argmax(2) == y).float().mean()


def train(seed, signal):
    """Fit one scale per operator with identical batches, then freeze it."""
    rng = torch.Generator().manual_seed(seed)
    train_set = pairs(4096, rng, signal)
    test = pairs(8192, rng, signal)
    reverse = (*test[:2], -test[2], test[3])
    weights = [torch.zeros((), requires_grad=True) for _ in OPS]
    for _ in range(200):
        ids = torch.randint(4096, (256,), generator=rng)
        batch = tuple(a[ids] for a in train_set)
        for op, w in zip(OPS, weights):
            loss, _ = scores(op, batch, w)
            grad, = torch.autograd.grad(loss, w)
            with torch.no_grad():
                w.sub_(.1 * grad)
    with torch.no_grad():
        rows = []
        for op, w in zip(OPS, weights):
            nll, acc = scores(op, test, w)
            bad, bad_acc = scores(op, reverse, w)
            rows.append([nll, 100 * acc, bad, 100 * bad_acc])
        return torch.tensor(rows)


def stress(scale, n=8192):
    """Intentionally unrelated random labels, including low-mass bins."""
    rng = torch.Generator().manual_seed(102)
    d, q, s = [(scale * torch.randn(n, c, 1, 1, generator=rng)).requires_grad_()
               for c in (88, 17, 17)]
    bins = torch.randint(88, (n, 1, 1), generator=rng)
    label = torch.randint(17, (n, 1, 1), generator=rng)
    for op in OPS:
        assoc = op(d.softmax(1), q.softmax(1), s)
        logits = RAY['conditional_logits'](q, assoc, bins)
        loss = F.cross_entropy(logits, label, reduction='sum')
        grads = torch.autograd.grad(loss, (d, q, s))
        peak = [g.abs().max().item() for g in grads]
        print(f'{op.__name__:14} scale={scale} max |gradient| depth, class, order:',
              [round(x, 4) for x in peak])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', type=int, default=10)
    args = ap.parse_args()
    if args.seeds < 2:
        ap.error('Use at least two seeds for paired standard deviations')
    torch.set_num_threads(1)
    p = torch.tensor([[.5, .5]])
    for op in OPS:
        for sign in (1, -1):
            r, t = op(p, p, torch.tensor([[-10., 10.]]) * sign)
            correct = .25 * (1 + r * t).sum().item()
            print(f'{op.__name__:14} order={sign:+} correct joint mass {correct:.6f}')
    for scale in (1, 3, 8):
        stress(scale)
    print('Two-endpoint synthetic test: NLL / accuracy % / inverted NLL / inverted accuracy %')
    for signal in (0., .8, 2.):
        rows = torch.stack([train(seed, signal) for seed in range(args.seeds)])
        diff = rows[:, 1] - rows[:, 0]
        print(f'signal={signal:g}, seeds={args.seeds}')
        for name, values in [(op.__name__, rows[:, i].mean(0)) for i, op in enumerate(OPS)] + [
                ('paired delta', diff.mean(0)), ('paired std', diff.std(0))]:
            print(f'{name:14}', ' '.join(f'{x:8.4f}' for x in values))


if __name__ == '__main__':
    main()
