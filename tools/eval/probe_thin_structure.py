"""Controlled thin-ground edits with triangular lifting and a small 3D readout.

The observed-row condition uses pixel positions from the synthetic sensor.
The student controls see only coarse semantic and depth inputs at inference.
"""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch


def module(name):
    return SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name(name))))


c = module('probe_footprint_context.py')
student = module('probe_depth_rows_student.py')
s, probe, rows = c.s, c.probe, c.suite.study
FITS = ('sharp', 'plain', 'partition', 'student', 'rows', 'clipped', 'clip_student')
# Each item specifies the source of the fitted weights and the test-time maps.
CONTROLS = dict(flat=('partition', 'plain'), flip=('partition', 'flip'),
                weak=('partition', 'weak'), student_flat=('student', 'plain'),
                transfer=('sharp', 'partition'), undo=('partition', 'sharp'),
                clip_weak=('clipped', 'clip_weak'), clip_flip=('clipped', 'clip_flip'),
                clip_flat=('clipped', 'clip_flat'), clip_transfer=('sharp', 'clipped'),
                clip_undo=('clipped', 'sharp'))
EDITS = ('transverse', 'median', 'narrow', 'diagonal', 'reverse')
CASES = ('bend', 'junction', *EDITS)


def split_ids(repeat):
    start = 389000 if repeat else 387000
    return range(start, start+48), range(start+1000, start+1064)


def layout_for(case):
    if case in ('narrow', 'diagonal', 'reverse'):
        def edited(seed, x, y):
            center = random.Random(seed+9187).uniform(12., 32.)
            slope = -.85 if case == 'diagonal' else .18
            band = (y-center-slope*x).abs() < (.4 if case == 'narrow' else .8)
            road = probe.g.bend(seed, x, y)
            return road | band if case == 'reverse' else road & ~band
        return edited
    return dict(train=c.m.training_cross, bend=probe.g.bend, junction=probe.g.junction,
                median=probe.g.median, transverse=c.m.span.transverse)[case]


def dataset(ids, case, predict):
    layout = layout_for(case)
    maps = []

    def split(seed, depth, semantic):
        d, q, labels = rows.measurements(seed, depth, semantic, layout)
        geom, poses, grid = rows.stress.calibration(seed, probe.p.speed(seed))
        pair = q[:, 11:14:2]
        observed = rows.observed(labels)
        empty = torch.zeros_like(observed)
        inferred = predict(d, q)
        variants = dict(sharp=empty, plain=empty, partition=observed, student=inferred,
                        rows=observed, clipped=observed, clip_student=inferred)
        if case != 'train':
            variants.update(flip=observed.flip(1), weak=.5*observed, clip_flat=empty,
                            clip_flip=observed.flip(1), clip_weak=.5*observed)
        values = {}
        for name, detail in variants.items():
            cameras = list(zip(pair.split(1), d.split(1), detail.split(1)))
            if name in ('sharp', 'rows'):
                mode = name
            else:
                mode = 'clipped' if name.startswith('clip') else 'partition'
            values[name] = probe.lift.ground_maps(cameras, geom, poses, (256, 704), grid,
                                                  (s.NY, s.NX), mode)
        maps.append(values)
        return c.a.r.directional_split(depth, semantic)

    def project(*args):
        return c.a.lift(*args, 'tri')

    data = s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True,
                     volume=True, layout=layout, split_override=split, lift_override=project)
    planes = {name: torch.cat([item[name] for item in maps]) for name in maps[0]}
    return data, planes


def edit_masks(original, target, before, after, reverse=False):
    """Count successes and collateral errors, with different denominators."""
    src, dst = (13, 11) if reverse else (11, 13)
    changed = (original == src) & (target == dst)
    unchanged = (original == src) & (target == src)
    if not torch.equal(changed, original != target):
        raise ValueError('Edit changed unrelated ground or geometry')
    return dict(both_correct=(changed, (before == src) & (after == dst)),
                spill=(unchanged, (before == src) & (after == dst)))


@torch.no_grad()
def evaluate(nets, data, count, case, anchor):
    truth = data.target[:, 1]
    pred = torch.stack([torch.cat([net(data, idx).argmax(1)
                                   for idx in torch.arange(len(truth)).split(16384)]) for net in nets])
    result = {case: np.stack([probe.g.histograms(data, y, count) for y in pred])}
    if case == 'bend':
        anchor.update(truth=truth, pred=pred, col=data.col, z=data.target[:, 0])
    if case in EDITS:
        if not (torch.equal(anchor['col'], data.col) and torch.equal(anchor['z'], data.target[:, 0])):
            raise ValueError('The edit must preserve the same ordered voxels')
        scene = data.col//((s.NX+2)*(s.NY+2))
        masks = edit_masks(anchor['truth'], truth, anchor['pred'], pred, case == 'reverse')
        for label, (valid, ok) in masks.items():
            prefix = case+'_'+label
            result[prefix+'_total'] = torch.bincount(scene[valid], minlength=count).numpy()
            result[prefix+'_paired'] = np.stack([torch.bincount(scene[valid & hit], minlength=count)
                                                 for hit in ok])
    return result


def run(folder, repeat):
    train, test = split_ids(repeat)
    predict = student.train_student()
    models = {}
    data, maps = dataset(train, 'train', predict)
    for name in FITS:
        models[name] = probe.g.road.fit(probe.feature(data, maps, name))
        print('Fitted', name, flush=True)
    del data, maps
    results = {key: dict(train=np.array(train), test=np.array(test)) for key in (*FITS, *CONTROLS)}
    anchors = {key: {} for key in results}
    for case in CASES:
        data, maps = dataset(test, case, predict)
        for name, output in results.items():
            weights, source = CONTROLS.get(name, (name, name))
            item = probe.feature(data, maps, source)
            output.update(evaluate(models[weights], item, len(test), case, anchors[name]))
            metrics = s.metrics(output[case].sum(1))
            paired = ''
            if case in EDITS:
                def ratio(key):
                    field = case+'_'+key
                    return 100*output[field+'_paired'].sum(1).mean()/output[field+'_total'].sum()
                paired = ' '.join(f'{k}={ratio(k):.3f}' for k in ('both_correct', 'spill'))
            print(name, case, *(f'{k}={metrics[k].mean():.3f}' for k in
                                ('miou', 'road', 'sidewalk', 'pedestrian')), paired, flush=True)
            del item
        del data, maps
    for name, output in results.items():
        np.savez_compressed(folder/f'thin_{name}.npz', **output)


def summarize(folder, repeat, dest):
    train, test = split_ids(repeat)
    results = {}
    for name in (*FITS, *CONTROLS):
        with np.load(folder/f'thin_{name}.npz', allow_pickle=False) as src:
            if not np.array_equal(train, src['train']) or not np.array_equal(test, src['test']):
                raise ValueError('Unmatched scene IDs')
            results[name] = dict(src)
    pairs = [('sharp', name) for name in ('plain', 'partition', 'student', 'weak', 'flip')]
    pairs += [('transfer', 'partition'), ('rows', 'partition'), ('clipped', 'partition'),
              ('plain', 'partition'), ('plain', 'student'), ('flat', 'partition'),
              ('student_flat', 'student'), ('sharp', 'transfer'), ('undo', 'partition')]
    pairs += [('sharp', name) for name in ('clipped', 'clip_student', 'clip_weak', 'clip_flip', 'clip_transfer')]
    pairs += [(ref, 'clipped') for ref in ('plain', 'rows', 'clip_flat', 'clip_transfer', 'clip_undo')]
    with dest.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after', 'delta',
                         'low95', 'high95', 'seed0', 'seed1', 'seed2', 'sites'])
        for case in CASES:
            for ref, alt in pairs:
                a, b = results[ref], results[alt]
                stats = s.paired_metrics(a[case], b[case])
                counts = {}
                if case in EDITS:
                    for label in ('both_correct', 'spill'):
                        field = case+'_'+label
                        stats[label] = c.suite.paired_change(a, b, field)
                        counts[label] = a[field+'_total'].sum()
                for metric, val in stats.items():
                    if val['interval'] is None:
                        continue
                    scores = [val['before'], val['after'], val['delta'], *val['interval'], *val['seeds']]
                    writer.writerow([case, ref, alt, metric, *[f'{v:.5f}' for v in scores],
                                     counts.get(metric, '')])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--repeat', action='store_true')
    ap.add_argument('--summary', type=Path, help='Summarize previously saved results')
    args = ap.parse_args()
    torch.set_num_threads(1)
    if args.summary:
        summarize(args.folder, args.repeat, args.summary)
    else:
        args.folder.mkdir(parents=True, exist_ok=True)
        run(args.folder, args.repeat)
