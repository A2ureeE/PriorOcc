"""Check simulated person coverage with exactly the saved scene-level fits.

Replays the readout protocol from its archive. Instance IDs are only used
after training. A match here does not imply a correct object detection.
"""
import argparse
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


study = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_occ_readout.py'))))


def people(args, noise, test):
    persons = []
    offset = 0
    for j, seed in enumerate(range(args.start, args.start + args.test)):
        shift = (0., 0.)
        if args.perturbed:
            shift = .4 * torch.rand(2, generator=torch.Generator().manual_seed(843105 + seed)) - .2
        ids, labels, owner = study.volume_targets(seed, shift, noise == 'yaw', instances=True)
        end = offset + len(ids)
        assert test.counts[j] == len(ids) and torch.equal(labels, test.target[offset:end, 1])
        assert torch.equal(labels == 7, owner > 0)
        take = owner > 0
        persons.extend(zip([seed] * int(take.sum()), owner[take].tolist(),
                           (ids[take] // study.NZ % study.NY).tolist()))
        offset = end
    return np.asarray(persons, dtype=np.int64).reshape(-1, 3)


def coverage(persons, correct):
    """One row per represented pedestrian, irrespective of box volume."""
    if not len(persons):
        return
    keys, inv = np.unique(persons[:, :2], axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    size = np.bincount(inv)
    hits = np.bincount(inv, weights=correct).astype(int)
    y = .4 * (np.bincount(inv, weights=persons[:, 2])/size + .5)
    for (scene, obj), distance, n, tp in zip(keys, y, size, hits):
        yield scene, obj, round(distance, 3), n, tp


def replay(path, writer):
    with np.load(path, allow_pickle=False) as ref:
        a = SimpleNamespace(**json.loads(str(ref['args'])))
        if not a.volume or not a.grouped:
            raise ValueError('Expected a grouped solid-volume evaluation')
        for mode in a.modes:
            train = study.prepare(range(a.train_start, a.train_start+a.train), mode, 'clean',
                                  a.perturbed, volume=True, dense=a.dense)
            nets = [study.fit(train, seed, a.steps, True, a.stratified) for seed in range(a.seeds)]
            del train
            for noise in a.noise:
                test = study.prepare(range(a.start, a.start+a.test), mode, noise,
                                     a.perturbed, volume=True, dense=a.dense)
                persons = people(a, noise, test)
                correct = []
                hist = np.stack([study.evaluate(net, test, pedestrian_rows=correct) for net in nets])
                if not np.array_equal(hist, ref[f'{mode}/{noise}/on']):
                    raise ValueError('Replayed predictions differ from reference confusion matrices')
                for seed, mask in enumerate(correct):
                    for row in coverage(persons, mask):
                        writer.writerow((mode, noise, int(a.stratified), seed, *row))
                print(path.name, mode, noise, 'verified', len(persons), 'pedestrian voxels', flush=True)
                del test


@lru_cache(maxsize=None)
def visibility(scene, noise):
    """Partition boxes by direct evidence before pooling or synthetic blur."""
    if noise not in ('clean', 'yaw'):
        raise ValueError('Visibility audit expects clean or yaw scenes')
    sim = study.sim
    _, labels, owner = sim.render(scene, varied=noise == 'yaw', instances=True)
    _, semantic, _ = sim.pixel_split(scene)
    result = {}
    boxes = sorted(sim.oriented_objects(scene, noise == 'yaw'), key=lambda b: -b[4])
    for i, box in enumerate(boxes, 1):
        if box[0] != 7:
            continue
        visible = owner == i
        assert (labels[visible] == 7).all()
        cells = sim.CELL[visible & semantic]
        if not visible.any():
            result[i] = 'no_ray'
        elif not len(cells):
            result[i] = 'no_sample'
        elif torch.bincount(cells).max() < 10:
            result[i] = 'below_half'
        else:
            result[i] = 'half_or_more'
    return result


def summarize(paths, writer, split_visibility=False):
    """Mean missed boxes per initialization. Check target identity first."""
    groups = defaultdict(dict)
    for path in paths:
        with path.open() as source:
            for row in csv.DictReader(source):
                key = (int(row['stratified']), row['noise'], row['mode'], int(row['init']))
                obj = (int(row['scene']), int(row['box']))
                if obj in groups[key]:
                    raise ValueError('Duplicate object in coverage report')
                groups[key][obj] = (float(row['forward_m']), int(row['size']), int(row['hits']))
    extra = ['visibility'] if split_visibility else []
    writer.writerow(['stratified', 'noise', 'mode', 'forward_m', *extra, 'initializations',
                     'boxes', 'zero_hits', 'quarter_or_more', 'mean_coverage_pct'])
    reference = {}
    results = defaultdict(list)
    for (scheme, noise, mode, init), boxes in groups.items():
        labels = {obj: values[:2] for obj, values in boxes.items()}
        if labels != reference.setdefault(noise, labels):
            raise ValueError('Coverage experiments used different targets')
        distance, size, hits = np.asarray(list(boxes.values())).T
        partitions = {(): np.ones(len(boxes), dtype=bool)}
        if split_visibility:
            status = np.array([visibility(scene, noise)[obj] for scene, obj in boxes])
            partitions = {(name,): status == name for name in np.unique(status)}
        for label, use in (('all', distance >= 0), ('under20', distance < 20),
                           ('20to30', (distance >= 20) & (distance < 30)), ('30plus', distance >= 30)):
            for suffix, mask in partitions.items():
                take = use & mask
                if take.any():
                    ratios = hits[take]/size[take]
                    results[(scheme, noise, mode, label) + suffix].append(
                        (len(ratios), np.sum(ratios == 0), np.sum(ratios >= .25), 100*ratios.mean()))
    for key, values in sorted(results.items()):
        writer.writerow([*key, len(values), *np.mean(values, axis=0)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archives', type=Path, nargs='+')
    parser.add_argument('--summarize', action='store_true', help='Combine per-box CSV files')
    parser.add_argument('--visibility', action='store_true', help='Split summaries by simulated image support')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.visibility and not args.summarize:
        parser.error('--visibility requires --summarize')
    torch.set_num_threads(1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        if args.summarize:
            summarize(args.archives, writer, args.visibility)
            return
        writer.writerow(['mode', 'noise', 'stratified', 'init', 'scene', 'box', 'forward_m', 'size', 'hits'])
        for path in args.archives:
            replay(path, writer)


if __name__ == '__main__':
    main()
