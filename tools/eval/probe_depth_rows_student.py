"""Matched train/test use of inferred subrows. No subrow pixels at inference."""
import argparse
from functools import partial
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_depth_rows.py'))))
p, s, probe, m = study.p, study.s, study.probe, study.m
TRAIN = range(364000, 364048)
TEST = range(365000, 365064)


def train_student(ids=TRAIN, steps=1000):
    """Use the same grouped 1x1 projection and centered supervision as the Next variant.

    Replace unavailable image features by coarse semantic and depth distributions.
    Train on key views disjoint from readout training and validation.
    """
    torch.manual_seed(3134)
    patches, labels, frequencies = [], [], []
    for seed in ids:
        item = p.sim.scene(seed, layout=m.training_cross)
        depth, q, _ = s.perturb(item.p[None], item.q[None], seed)
        depth = .9*depth+.05*depth.mean((-2, -1), keepdim=True)+.05/p.sim.D
        q = .95*q+.05/17
        patches.append(F.unfold(torch.cat((depth, q), 1), 3, padding=1)[0].T)
        _, label = p.sim.render(seed, layout=m.training_cross)
        sparse = label.masked_fill(~p.sim.pixel_split(seed)[1], 255)
        labels.append(sparse.reshape(p.sim.H, 8, p.sim.W, 8).transpose(1, 2).reshape(-1, 8, 8))
        frequencies.append(item.q.flatten(1).T)
    x, y, target = map(torch.cat, (patches, labels, frequencies))
    hidden = nn.Conv2d(p.sim.D+17, 64, 3, padding=1)
    last = nn.Conv2d(64, 17, 1)
    params = list(hidden.parameters())+list(last.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    for step in range(1, steps+1):
        patch = torch.randint(len(x), (256,))
        h = F.linear(x[patch], hidden.weight.flatten(1), hidden.bias).relu()
        logits, margin = m.kernel.grouped_logits(h[:, :, None, None], last.weight, last.bias, rows=4)
        coarse = -(target[patch]*logits.flatten(1).log_softmax(1)).sum(1).mean()
        loss = coarse+m.kernel.subrow_loss(m.kernel.subrow_contrast(margin), y[patch])
        for param in params:
            param.grad = None
        loss.backward()
        with torch.no_grad():
            for param, (mu, var) in zip(params, moments):
                mu.lerp_(param.grad, .1)
                var.lerp_(param.grad.square(), .001)
                rate = .004*(1-.999**step)**.5/(1-.9**step)
                param.addcdiv_(mu, var.sqrt()+1.e-8, value=-rate)

    @torch.no_grad()
    def estimate(depth, q):
        x = hidden(torch.cat((depth, q), 1)).relu()
        _, margin = m.kernel.grouped_logits(x, last.weight, last.bias, rows=4)
        return m.kernel.subrow_contrast(margin)
    return estimate


def observe(seed, depth, q, layout, modes, alter, offset, *, predict, previous, relative_rows=False):
    # No call to observed() or to the key-frame label renderer here.
    stride = p.speed(seed)
    frames = [(depth, q)]+[p.past(seed, layout, i, stride*i, all_classes=True)
                           for i in (1, 2)]
    d, semantic = (torch.cat(field) for field in zip(*frames))
    pair = semantic[:, 11:14:2]
    geom, poses, grid = study.stress.calibration(seed, stride)
    detail = predict(d, semantic)
    old = previous(d, semantic).unflatten(1, (4, 2)).mean(2) if previous else detail
    variants = dict(student=detail, flipped=detail.flip(1), flat=detail*0, plain=detail*0,
                    previous=old-old.mean(1, True), relative=detail*0)
    if relative_rows:
        variants['combined'] = detail
    fields = []
    for mode in modes:
        camera = list(zip(pair.split(1), d.split(1), variants[mode].split(1)))
        kind = 'relative' if mode == 'relative' else 'rows'
        if relative_rows and mode in ('combined', 'flat', 'flipped'):
            kind = 'relative_rows'
        fields.append(probe.lift.ground_maps(camera, geom, poses, (256, 704), grid, (s.NY, s.NX), kind))
    return torch.cat(fields)


def run(weights, output, combine=False):
    # The reference, previous temporal baseline and plain ablation share the
    # exact same three head fits as probe_depth_rows.py.
    source = torch.load(weights, map_location='cpu', weights_only=True)
    models = {}
    for name in ('base', 'relative', 'plain'):
        models[name] = []
        for state in source[name]:
            net = s.Readout(height=False, width=36, grouped=True)
            net.load_state_dict(state)
            models[name].append(net.eval())
    callback = partial(observe, predict=train_student(), relative_rows=combine,
                       previous=None if combine else m.fit_estimator(layout=m.training_cross))
    fits = ('student', 'combined' if combine else 'previous')
    data, maps = probe.dataset(study.TRAIN, 'train', fits, observer=callback)
    for name in fits:
        models[name] = probe.g.road.fit(probe.feature(data, maps, name))
        print('Fitted', name, flush=True)
    del data, maps
    target = 'combined' if combine else 'student'
    models.update(flipped=models[target], flat=models[target])
    ids = range(366000, 366064) if combine else TEST
    refs = tuple(name for name in models if name != target)
    probe.report(output, models, ids, p.a.CASES, refs, target, observer=callback,
                 extra_metrics=partial(study.stress.errors, comparison=(target, 'relative')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('weights', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--combine', action='store_true', help='Correct local class odds instead of the raw difference')
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.weights, args.output, args.combine)
