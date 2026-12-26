"""Change only the vehicle-conditional term of the v13.3 six-class teacher.

The unfiltered exchange gradient equals the original three-vehicle CE gradient.
Protection and balancing restrict each pair before summing contributions.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import learn_groups_v133 as v

t = v.base
MODES = ('raw', 'protect', 'balance', 'both', 'budget', 'both_row', 'both_wrong')
LEFT = (0, 0, 1)
RIGHT = (1, 2, 2)
A = tuple(v.VEHICLE[k] for k in LEFT)
B = tuple(v.VEHICLE[k] for k in RIGHT)
PAIRS = tuple(zip(A, B))
FIELDS = ('raw_abs', 'raw_signed', 'raw_conflict', 'kept_abs', 'kept_signed', 'kept_conflict')
DEFAULT = Path('experiment_reports/v133_pairs_heads')


def vehicle_target(q, mode):
    if q.ndim != 4 or q.size(1) != 6 or mode not in MODES:
        raise ValueError('Expected six aligned teacher channels and a pair mode')
    vehicle = q[:, v.VEHICLE_COLS]
    if mode == 'both_wrong':
        if q.size(3) % 2:
            raise ValueError('Expected even width for the half shift')
        return vehicle.roll(q.size(3)//2, 3)
    if mode == 'both_row':
        total = vehicle.sum(3, keepdim=True)
        return vehicle.sum(1, keepdim=True)*(total/total.sum(1, keepdim=True).clamp_min(1.e-30))
    return vehicle


@torch.no_grad()
def gain(grad, blocked, mode):
    """Separate budgets for each camera and each unordered vehicle pair."""
    if mode not in MODES:
        raise ValueError('Unknown intervention')
    if mode == 'raw':
        return torch.ones_like(grad)
    allowed = torch.ones_like(grad) if mode == 'balance' else (~blocked).float()
    if mode == 'protect':
        return allowed
    g = allowed*grad
    pos = g.clamp_min(0).sum((2, 3), keepdim=True)
    neg = (-g).clamp_min(0).sum((2, 3), keepdim=True)
    budget = torch.minimum(pos, neg)
    if mode == 'budget':
        return 2.*budget/grad.abs().sum((2, 3), keepdim=True).clamp_min(1.e-30)
    return allowed*(budget/torch.where(grad > 0., pos, neg).clamp_min(1.e-30))


def pair_term(z, target, y, mode):
    """Return an unscaled CE with the specified pair gradient and its accounting."""
    if z.ndim != 4 or z.size(1) != 17 or y.shape != z.shape or target.shape != (len(z), 3, *z.shape[2:]):
        raise ValueError('Expected vehicle masses and aligned surface support')
    with torch.no_grad():
        p = z[:, v.VEHICLE].float().softmax(1)
        pa, pb = p[:, LEFT], p[:, RIGHT]
        qa, qb = target[:, LEFT].float(), target[:, RIGHT].float()
        grad = qb*pa - qa*pb
        blocked = ((grad > 0.) & (y[:, A] > 0.)) | ((grad < 0.) & (y[:, B] > 0.))
        scale = gain(grad, blocked, mode)
        weight = (pa+pb)*scale
        def mass(g):
            return g.sum((0, 2, 3), dtype=torch.float64)
        def stats(g):
            return mass(g.abs()), mass(g), mass(g.abs()*blocked)
        totals = torch.stack([*stats(grad), *stats(grad*scale)], 1)
    delta = z[:, A].float()-z[:, B].float()
    value = (weight*(qa*F.softplus(-delta)+qb*F.softplus(delta))).sum(1).mean()
    return value, totals


def fit(frames, seed, mode):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = torch.nn.Linear(256, 17)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t.EPOCHS*len(frames))
    targets = {i: vehicle_target(f.within, mode) for i, f in frames.items()}
    curve = []
    totals = torch.zeros((len(PAIRS), len(FIELDS)), dtype=torch.float64)
    for _ in range(t.EPOCHS):
        total = 0.
        for i in rng.permutation(list(frames)):
            f = frames[i]
            z = model(f.x).movedim(-1, 1)
            pair, stats = pair_term(z, targets[i], f.surface, mode)
            value = t.training_loss(z, f, 'coarse') + .25*(v.group_loss(z, f.within, 'ordinary') + pair)
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
            totals += stats
            total += value.item()
        if not np.isfinite(total):
            raise ValueError('Nonfinite training objective')
        curve.append(total/len(frames))
    return model.eval(), curve, totals.tolist()


def run(reference, out):
    v.setup()
    prior = json.loads((reference/'manifest.json').read_text())
    out.mkdir()
    plan = Path('experiment_reports/v133_pairs_plan.md')
    src = [Path(__file__), Path(v.__file__), Path(t.__file__), Path(t.cs.__file__),
           Path(t.guard.__file__), Path(t.b.__file__), Path(t.b.surface.__file__),
           Path('tests/test_learn_pairs_v133.py'), plan, t.RGB]
    meta = dict(started=datetime.now(timezone.utc).isoformat(), argv=sys.argv, torch=torch.__version__,
                numpy=np.__version__, python=sys.version, device='cpu', threads=torch.get_num_threads(),
                seeds=prior['seeds'], arms=['pair_'+m for m in MODES], epochs=t.EPOCHS, pairs=PAIRS,
                base_sha256=t.digest(reference/'manifest.json'),
                sha256={str(f.resolve().relative_to(Path.cwd())): t.digest(f) for f in src},
                folds={}, runs={}, outputs={})
    ids, scenes, x, y, city = t.load(meta)
    if (meta['targets'] != prior['targets'] or meta['epochs'] != prior['epochs'] or
            any(meta['sha256'][str(p)] != prior['sha256'][str(p)] for p in (t.RGB, t.TEACHER))):
        raise ValueError('The reference used different data or epochs')
    with (out/'training.csv').open('x', newline='') as f, (out/'gradients.csv').open('x', newline='') as g:
        scores = csv.DictWriter(f, fieldnames=['scene', 'seed', 'arm', 'cells', 'bus_tp', 'bus_fp',
                                               'ped_tp', 'ped_fp', 'ped_iou'], lineterminator='\n')
        grads = csv.DictWriter(g, fieldnames=['scene', 'seed', 'arm', 'a', 'b', *FIELDS],
                               lineterminator='\n')
        scores.writeheader()
        grads.writeheader()
        for held in sorted({scenes[i] for i in ids}):
            train, test = t.split(ids, scenes, held)
            meta['folds'][held] = dict(train=train, test=test)
            if meta['folds'][held] != prior['folds'][held]:
                raise ValueError('Leave-one-scene-out membership changed')
            frames = t.prepare_train(train, x, y, city, extended=True)
            target = torch.cat([y[i].movedim(1, -1).reshape(-1, 17) for i in test])
            for seed in meta['seeds']:
                weights = {}
                for mode in MODES:
                    arm = 'pair_'+mode
                    start = time.perf_counter()
                    model, curve, totals = fit(frames, seed, mode)
                    seconds = time.perf_counter()-start
                    matrix = v.head_matrix(model)
                    p = v.probabilities(matrix, [x[i] for i in test])
                    if not torch.isfinite(p).all():
                        raise ValueError('Nonfinite outputs')
                    key = f'{held}_{seed}_{arm}'
                    meta['runs'][key] = dict(seconds=seconds, curve=curve, prediction_sha256=v.prediction_hash(p))
                    weights[arm] = matrix.numpy()
                    row = v.quick_scores(target, p)
                    scores.writerow(dict(scene=held, seed=seed, arm=arm, **row))
                    for (a, b), values in zip(PAIRS, totals):
                        grads.writerow(dict(scene=held, seed=seed, arm=arm, a=a, b=b, **dict(zip(FIELDS, values))))
                    f.flush()
                    g.flush()
                    print(held, seed, arm, round(seconds, 2), 's',
                          'TP bus/ped', round(row['bus_tp'], 1), round(row['ped_tp'], 1), flush=True)
                name = f'{held}_{seed}.npz'
                np.savez_compressed(out/name, **weights)
                meta['outputs'][name] = t.digest(out/name)
            del frames
    meta['outputs'].update({k: t.digest(out/k) for k in ('training.csv', 'gradients.csv')})
    meta['ended'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(len(meta['runs']), 'paired-vehicle heads fitted')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=v.ROOT)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    run(args.reference, args.out)
