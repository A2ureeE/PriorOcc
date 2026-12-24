"""Fixed-budget 3D readout comparisons on synthetic camera observations only."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


people = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_pedestrian_coverage.py'))))
study = people.study
ray = study.sim.ray
TRAIN, TEST = range(170000, 170040), range(172000, 172064)
SEEDS, STEPS = 3, 1000
MODES = ('balanced', 'smooth', 'point', 'direction', 'context')
NOISE = ('clean', 'yaw', 'depth', 'weak', 'missing')
BANDS = ('full', 'near', 'mid', 'far')


def corrupt(p, q, condition):
    """Only intervene on camera inputs. Keep targets and projection calibration unchanged."""
    if condition == 'depth':
        # One extra bin of systematic bias, in addition to ordinary blur and random error.
        shifted = F.pad(p[:, :-1], (0, 0, 0, 0, 1, 0))
        shifted[:, -1] += p[:, -1]
        return shifted, q
    if condition not in ('weak', 'missing'):
        return p, q
    # Remove a fraction of the pedestrian observations before simulated blur.
    # Reassign to nearby non-pedestrian classes, with global context as fallback.
    other = q.clone()
    other[:, 7] = 0.
    near = F.avg_pool2d(other, 5, 1, 2, count_include_pad=False)
    mass = torch.where(near.sum(1, keepdim=True) > 0, near, other.mean((-2, -1), keepdim=True))
    uniform = torch.ones_like(mass)
    uniform[:, 7] = 0.
    mass = torch.where(mass.sum(1, keepdim=True) > 0, mass, uniform)
    lost = q[:, 7:8] * (.75 if condition == 'weak' else 1.)
    out = q.clone()
    out[:, 7:8] -= lost
    return p, out + lost * F.normalize(mass, p=1, dim=1)


def read(mode, prior, sides):
    if mode == 'context':
        return ray.surface_context(prior, sides)
    if mode == 'direction':
        # Preserve the front/back total, strip the class information only here.
        return ray.surface_context(prior, F.pad(sides[:, :1], (0, 0, 0, 0, 0, 16)))
    if mode == 'smooth':
        prior = F.avg_pool2d(prior, 3, 1, 1, count_include_pad=False)
    hit = ray.class_surface(prior)
    if mode == 'point':
        return torch.cat((hit, hit - 2*sides), 1)
    if mode not in ('balanced', 'smooth'):
        raise ValueError(mode)
    return torch.cat((hit + sides, hit - sides), 1)


def dataset(ids, mode, condition):
    return study.prepare(ids, 'subcell-balanced-lean', condition, perturbed=True,
                         dense=True, volume=True,
                         input_transform=lambda p, q: corrupt(p, q, condition),
                         surface_reader=lambda h, s: read(mode, h, s))


def run(mode, directory, *, prepare=dataset, train_ids=TRAIN, test_ids=TEST, conditions=NOISE,
        train_data=None):
    train = prepare(train_ids, mode, 'clean') if train_data is None else train_data()
    nets = [study.fit(train, seed, STEPS, grouped=True, stratified=True) for seed in range(SEEDS)]
    del train
    result = dict(scenes=np.asarray(test_ids), train=np.asarray(train_ids), steps=STEPS)
    for condition in conditions:
        test = prepare(test_ids, mode, condition)
        bands, voxels = [], []
        hist = np.stack([study.evaluate(net, test, range_reports=bands, pedestrian_rows=voxels)
                         for net in nets])
        result[condition] = np.stack(bands)
        args = SimpleNamespace(start=test_ids.start, test=len(test_ids), perturbed=True)
        ids = people.people(args, condition, test)
        # Count represented pedestrians and those with zero correct voxels by scene.
        misses = np.zeros((SEEDS, len(test_ids), 2), dtype=np.int64)
        for seed, correct in enumerate(voxels):
            for scene, _, _, _, tp in people.coverage(ids, correct):
                misses[seed, scene-test_ids.start] += (1, int(tp == 0))
        result[condition+'_misses'] = misses
        summary = study.metrics(hist.sum(1))
        print(mode, condition, *(f'{k}={summary[k].mean():.3f}' for k in
              ('miou', 'geometry', 'pedestrian', 'ped_precision', 'ped_recall')),
              'missed', misses[:, :, 1].sum(1).mean(), flush=True)
        del test
    np.savez_compressed(directory/(mode+'.npz'), **result)


def paired_rate(before, after, scale=100., draws=2048):
    """Aggregate numerator and support by scene before computing paired rates."""
    if not np.array_equal(before[..., 0], after[..., 0]):
        raise ValueError('Inconsistent pedestrian support')
    n = before.shape[1]
    counts = np.random.default_rng(9381).multinomial(n, np.full(n, 1./n), size=draws)
    counts = np.vstack((np.ones(n), counts))
    total = counts @ before[..., 0].T
    if not total.all():
        raise ValueError('Empty pedestrian sample')
    a, b = (scale*(counts @ values[..., 1].T)/total for values in (before, after))
    change = b-a
    return dict(before=a[0].mean(), after=b[0].mean(), delta=change[0].mean(),
                seeds=change[0], interval=np.quantile(change[1:].mean(1), [.025, .975]))


def false_people(hist):
    """False pedestrian voxels per scene. Include free space and other classes."""
    pred = hist[..., :, 7].sum(-1)
    return np.stack((np.ones_like(pred), pred-hist[..., 7, 7]), axis=-1)


def summarize(directory, output, *, modes=MODES, train_ids=TRAIN, test_ids=TEST,
              conditions=NOISE, pairs=None):
    data = {}
    for mode in modes:
        with np.load(directory/(mode+'.npz'), allow_pickle=False) as f:
            if not (np.array_equal(f['train'], train_ids) and np.array_equal(f['scenes'], test_ids)
                    and f['steps'] == STEPS and f['clean'].shape == (SEEDS, len(test_ids), 3, 18, 18)):
                raise ValueError('Mismatched protocol for ' + mode)
            data[mode] = dict(f)
    if pairs is None:
        pairs = [(m, 'context') for m in MODES if m != 'context'] + [('balanced', 'smooth')]
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['condition', 'band', 'base', 'candidate', 'metric', 'before', 'after',
                         'delta', 'low95', 'high95', *[f'seed{i}' for i in range(SEEDS)]])
        for noise in conditions:
            for left, right in pairs:
                a, b = data[left], data[right]
                for i, band in enumerate(BANDS):
                    if i and left != modes[0]:
                        continue
                    h = [x[noise][:, :, i-1] if i else x[noise].sum(2) for x in (a, b)]
                    stats = study.paired_metrics(*h)
                    if i:
                        stats = {k: stats[k] for k in ('geometry', 'pedestrian', 'ped_precision', 'ped_recall')}
                    else:
                        stats['zero_hits'] = paired_rate(a[noise+'_misses'], b[noise+'_misses'])
                        stats['ped_fp_per_scene'] = paired_rate(*map(false_people, h), scale=1.)
                        drops = [k for k in study.NAMES if stats[k]['delta'] < 0]
                        print(noise, left, right, 'mIoU', round(stats['miou']['delta'], 3),
                              'drops', drops)
                    for name, row in stats.items():
                        if row['interval'] is None:
                            continue
                        numbers = (row['before'], row['after'], row['delta'], *row['interval'], *row['seeds'])
                        writer.writerow([noise, band, left, right, name, *[f'{v:.5f}' for v in numbers]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('modes', nargs='*')
    parser.add_argument('--summary', type=Path)
    args = parser.parse_args()
    if (not args.modes and not args.summary) or set(args.modes)-set(MODES):
        parser.error('Specify modes from ' + ', '.join(MODES))
    args.directory.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        run(mode, args.directory)
    if args.summary:
        summarize(args.directory, args.summary)
