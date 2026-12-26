"""Re-pool fixed_flux confusion counts by seed, horizon and omitted scene.

Each class contributes 100*TP/union/17 percentage points (zero for an empty
union). The *_pp contrasts are v101_assign minus each reference. Sum classes
within each seed/step first, then average seeds and steps 1..4 for 4D. Step 0
uses all 162 development frames. These are accounting identities, not voxel
transitions or causal estimates. Only archived counts and metadata are read.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.decompose_priorocc_iou import NAMES
from tools.eval.report_priorocc_joint import bench, score_folder, write


MODEL = 'v101_assign'
CONTROLS = ('v101_pooled', 'v101_surface', 'v96_both', 'v95_credit', 'v90_early')
SCENES = tuple(bench.FULL_VAL_MINI)
SEEDS = (0, 1)
METHOD = 'fixed_flux'


def pooled(path, reference):
    # Verify split, per-target class support, complete anchors, route identity
    # and recorded metrics before extracting the class-level decomposition.
    scores = {(r['scene'], r['seed']): r for r in score_folder(path, reference, leave_one_out=True)
              if r['method'] == METHOD}
    for seed in SEEDS:
        meta = json.loads((path / f'Real_{path.name}_{seed}.json').read_text())
        if (meta['ego'], meta['epochs'], meta['samples']) != ('acceleration', 8, 2048):
            raise ValueError(f'Unexpected temporal protocol in {path}')
        if METHOD not in meta['routes'] or scores['all', seed]['model'] != 'Real_' + path.name:
            raise ValueError(f'Missing or mismatched fixed_flux model in {path}')
    matrices = defaultdict(lambda: np.zeros((18, 18), dtype=np.int64))
    counts = Counter()
    with gzip.open(path / 'counts.csv.gz', 'rt') as f:
        rows = csv.reader(f)
        next(rows)
        for row in rows:
            if row[4] == METHOD:
                key = row[1], int(row[0]), int(row[5])
                matrices[key] += np.asarray(row[6:], dtype=np.int64).reshape(18, 18)
                counts[key] += 1
    for omitted in (None, *SCENES):
        split = 'all' if omitted is None else 'without/' + omitted
        for seed in SEEDS:
            for step in range(5):
                keys = [(scene, seed, step) for scene in SCENES if scene != omitted]
                n = sum(counts[k] for k in keys)
                if n != sum(bench.MINI_SIZES[s] - (6 if step else 0) for s, _, _ in keys):
                    raise ValueError('Incomplete scene in pooled counts')
                cm = sum(matrices[k] for k in keys)
                gt, tp = cm.sum(1)[:17], cm.diagonal()[:17]
                union = gt + cm.sum(0)[:17] - tp
                iou = 100. * tp / np.maximum(union, 1)
                np.testing.assert_allclose(iou.mean(), scores[split, seed][f'f{step}' if step else 'miou3d'],
                                           atol=1e-10, rtol=0)
                yield (split, seed, step), (n, gt, tp, union, iou)


def contributions(root):
    reference = {}
    data = {model: dict(pooled(root / model, reference)) for model in (MODEL, *CONTROLS)}
    for key, (n, gt, _, _, assign) in data[MODEL].items():
        split, seed, step = key
        rows = [dict(subset=split, seed=seed, step=step, seconds=step / 2, anchors=n,
                     class_id=i, label=name, gt=int(gt[i])) for i, name in enumerate(NAMES)]
        for model, scores in data.items():
            count, support, tp, union, iou = scores[key]
            if count != n or not np.array_equal(support, gt):
                raise ValueError('Inconsistent support across models')
            for i, row in enumerate(rows):
                row[model + '_tp'] = int(tp[i])
                row[model + '_union'] = int(union[i])
                row[model + '_iou'] = iou[i]
                row[model + '_pp'] = iou[i] / 17
                if model != MODEL:
                    row['assign_minus_' + model + '_pp'] = (assign[i] - iou[i]) / 17
        yield from rows


def summarize(rows):
    for split in dict.fromkeys(r['subset'] for r in rows):
        for task, steps in (('3d', (0,)), ('4d', (1, 2, 3, 4))):
            selected = [r for r in rows if r['subset'] == split and r['step'] in steps]
            denom = len(steps) * len(SEEDS)
            for model in CONTROLS:
                k = 'assign_minus_' + model + '_pp'
                delta = sum(r[k] for r in selected) / denom
                cone = sum(r[k] for r in selected if r['class_id'] == 8) / denom
                print(split, task, MODEL, 'minus', model, 'pp', round(delta, 6),
                      'cone', round(cone, 6), 'other 16 combined', round(delta - cone, 6))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('experiment_reports'))
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v101_contributions.csv'))
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = list(contributions(args.root))
    write(args.out, rows)
    summarize(rows)
