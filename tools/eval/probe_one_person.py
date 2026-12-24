"""Paired stress test: suppress just one visible person in the 2D input.

All interventions reuse the exact same weights, current geometry and test labels.
Object identities select corruption and evaluation only, never the correction.
"""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


video = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_history_surface.py'))))
bench, sim, ray = video.bench, video.sim, video.ray
study = video.study
TEST = range(202000, 202096)
MODES = ('base', 'scene', 'local', 'fixed_gain', 'source_gain')
CASES = ('intact', 'one', 'wrong_history')


def select(seed):
    _, labels, owner = sim.render(seed, instances=True)
    _, keep, _ = sim.pixel_split(seed)
    people = torch.unique(owner[keep & (labels == 7)]).tolist()
    if not people:
        return -1, torch.zeros(1, 1, sim.H, sim.W), 0
    person = random.Random(22137+seed).choice(people)
    pixels = keep & (owner == person)
    removed = torch.bincount(sim.CELL[pixels], minlength=sim.H*sim.W).view(1, 1, sim.H, sim.W)
    return person, removed.float()/20, len(people)


def remove_one(q, removed):
    # Reassign only the selected observations. Other people's mass is retained.
    if (q[:, 7:8]+1e-6 < removed).any():
        raise ValueError('Cannot remove more than the observed pedestrian mass')
    nongroup = q.clone()
    nongroup[:, 7] = 0.
    nearby = F.avg_pool2d(nongroup, 5, 1, 2, count_include_pad=False)
    fallback = nongroup.mean((-2, -1), keepdim=True)
    background = torch.where(nearby.sum(1, keepdim=True) > 0, nearby, fallback)
    uniform = torch.ones_like(background)
    uniform[:, 7] = 0.
    background = torch.where(background.sum(1, keepdim=True) > 0, background, uniform)
    out = q + removed*F.normalize(background, p=1, dim=1)
    out[:, 7:8] = (q[:, 7:8]-removed).clamp_min(0)
    return out


def inputs(choices, intact):
    masks = iter(choices)
    def transform(p, q):
        return p, q if intact else remove_one(q, next(masks)[1])
    data = study.prepare(TEST, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                         volume=True, input_transform=transform,
                         surface_reader=lambda h, s: torch.cat((h, s), 1))
    grid = data.features.view(len(TEST), study.NX+2, study.NY+2, -1)[:, 1:-1, 1:-1, 2:]
    prior, side = grid.permute(0, 3, 2, 1).clone().chunk(2, 1)
    return data, grid, prior, side


def object_counts(ids, predictions, choices):
    # Per scene, count people, zero-hit people, annotated voxels and correct voxels.
    out = np.zeros((len(predictions), len(TEST), 3, 4), dtype=np.int64)
    for seed, correct in enumerate(predictions):
        for scene, obj, _, n, tp in bench.people.coverage(ids, correct):
            i = scene - TEST.start
            who, _, total = choices[i]
            if obj == who:
                out[seed, i, 0] += (1, int(tp == 0), n, tp)
                if total > 1:
                    out[seed, i, 1] += (1, int(tp == 0), n, tp)
            else:
                out[seed, i, 2] += (1, int(tp == 0), n, tp)
    return out


def surface(now, past, sides, mode):
    if mode == 'base':
        return bench.read('balanced', now, sides)
    if mode not in MODES:
        raise ValueError(mode)
    if mode == 'source_gain':
        hit = ray.recover_prior(now, past, local=True, source_gain=True)
        return torch.cat((hit + sides, hit - sides), 1)
    changed = ray.recover_prior(now, past, local=mode != 'scene')
    if mode == 'fixed_gain':
        # Isolate scene-wide rescaling as a cause of distant regressions.
        # Use exactly the same column update, but hold each original gain fixed.
        hit = ray.class_surface(changed, reference=now)
        return torch.cat((hit + sides, hit - sides), 1)
    return bench.read('balanced', changed, sides)


@torch.no_grad()
def assess(nets, result, case, choices):
    data, grid, now, sides = inputs(choices, case == 'intact')
    ids = bench.people.people(SimpleNamespace(start=TEST.start, test=len(TEST), perturbed=True),
                              'clean', data)
    condition = 'stale' if case == 'wrong_history' else 'clean'
    past = torch.cat([video.previous(i, condition) for i in TEST])
    for mode in MODES:
        grid.copy_(surface(now, past, sides, mode).permute(0, 3, 2, 1))
        correct = []
        hist = np.stack([study.evaluate(net, data, pedestrian_rows=correct) for net in nets])
        counts = object_counts(ids, correct, choices)
        result[case+'_'+mode] = hist
        result[case+'_'+mode+'_people'] = counts
        print(case, mode, 'mean mIoU', study.metrics(hist.sum(1))['miou'].mean(),
              'selected, missed, voxels, hits', counts.sum(1).mean(0)[0], flush=True)


def run(directory):
    train = video.dataset(video.TRAIN, 'current', 'clean')
    nets = [study.fit(train, seed, bench.STEPS, grouped=True, stratified=True)
            for seed in range(bench.SEEDS)]
    del train
    choices = [select(i) for i in TEST]
    result = {}
    for case in CASES:
        assess(nets, result, case, choices)
    if not np.array_equal(result['one_base'], result['wrong_history_base']):
        raise ValueError('Negative control changed current inputs')
    np.savez_compressed(directory/'one_person.npz', **result)


def summarize(directory, output):
    with np.load(directory/'one_person.npz', allow_pickle=False) as f, output.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['condition', 'base', 'candidate', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'support', *[f'seed{i}' for i in range(bench.SEEDS)]])
        for case in CASES:
            for left, right in [('base', 'scene'), ('base', 'local'), ('scene', 'local'),
                                ('base', 'fixed_gain'), ('local', 'fixed_gain'),
                                ('base', 'source_gain'), ('local', 'source_gain'),
                                ('fixed_gain', 'source_gain')]:
                keys = [case+'_'+mode for mode in (left, right)]
                hist = [f[key] for key in keys]
                stats = study.paired_metrics(*hist)
                stats['ped_fp_per_scene'] = bench.paired_rate(*map(bench.false_people, hist), scale=1.)
                support = {'ped_fp_per_scene': len(TEST)}
                obj = [f[key+'_people'] for key in keys]
                for i, name in enumerate(('selected', 'multiple', 'others')):
                    for j, kind in enumerate(('zero_hits', 'recall')):
                        sub = [x[:, :, i, 2*j:2*j+2] for x in obj]
                        label = name+'_'+kind
                        stats[label] = bench.paired_rate(*sub)
                        support[label] = int(sub[0][0, :, 0].sum())
                for name, row in stats.items():
                    if row['interval'] is not None:
                        values = (row['before'], row['after'], row['delta'], *row['interval'])
                        writer.writerow([case, left, right, name, *[f'{v:.5f}' for v in values],
                                         support.get(name, ''), *[f'{v:.5f}' for v in row['seeds']]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--summary', type=Path, help='Summarize an already completed run')
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(args.directory, args.summary)
    else:
        run(args.directory)
