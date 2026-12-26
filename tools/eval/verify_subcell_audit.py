"""CPU-only audit of v10.1 training signal. Contains no model predictions.

Count the examples that can change the teacher loss and the examples that
can supervise depth-specific assignment. Use fold 5 development GT only to
report which classes are absent for the fixed-17 metric.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b


def count_targets(counts, hits):
    """Independent count-space calculation, order TL, BL, TR, BR."""
    d, y = (a.numpy() for a in hits)
    data = counts.numpy()
    if data.dtype != np.uint8 or data.shape != (6, 17, 32, 88) or data.sum(1).max() > 64:
        raise ValueError('Expected stride-8 PNG counts in six-view order')
    q = np.stack([data[:, :, j::2, i::2].transpose(0, 2, 3, 1).reshape(-1, 17)
                  for i in range(2) for j in range(2)])
    legacy = np.any(q[:, :, 8:10], axis=-1)
    q[:, :, 8:10] = 0
    mass = q.sum(-1, dtype=np.int32)
    good = y >= 0
    # With a visible hit, the semantic target is (onehot + trust*q)/(1+trust).
    # Its distance in total variation from onehot is trust*(1-trust)/(1+trust).
    trust = np.take_along_axis(q, y.clip(min=0)[..., None], axis=-1)[..., 0] / mass.clip(min=1)
    change = trust * (1. - trust) / (1. + trust)
    active = good & (good.sum(0) >= 2)
    i, j = np.triu_indices(4, 1)
    both = good[i] & good[j]
    diff_d = both & (d[i] != d[j])
    diff_y = both & (y[i] != y[j])
    paired = diff_d & diff_y
    stats = Counter(
        cells=y.shape[1], quadrants=y.size, legacy_quadrants=int(legacy.sum()),
        teacher_available=int((mass > 0).sum()),
        surface=int(good.sum()), teacher_only=int((~good & (mass > 0)).sum()),
        teacher_only_one_or_two_pixels=int((~good & (mass > 0) & (mass <= 2)).sum()),
        surface_with_teacher=int((good & (mass > 0)).sum()),
        surface_changed=int((good & (change > 0)).sum()),
        surface_tv_sum=float(change[good].sum()),
        assigned_quadrants=int(active.sum()),
        assigned_cells=int(active.any(0).sum()),
        assigned_all_same_depth_cells=int((active.any(0) & ~diff_d.any(0)).sum()),
        assigned_all_same_class_cells=int((active.any(0) & ~diff_y.any(0)).sum()),
        paired_cells=int(paired.any(0).sum()), pairs=int(paired.sum()))
    return stats


def report(stats):
    data = dict(stats)
    for out, numerator, denominator in (
            ('pct_surface_changed', 'surface_changed', 'surface'),
            ('pct_mean_surface_tv', 'surface_tv_sum', 'surface'),
            ('pct_assigned_cells_with_pairs', 'paired_cells', 'assigned_cells'),
            ('pct_assigned_cells_one_class', 'assigned_all_same_class_cells', 'assigned_cells'),
            ('pct_assigned_cells_one_depth', 'assigned_all_same_depth_cells', 'assigned_cells')):
        data[out] = 100 * stats[numerator] / max(stats[denominator], 1)
    data['pct_teacher_only_among_targets'] = (100 * stats['teacher_only'] /
                                               max(1, stats['teacher_only'] + stats['surface']))
    return data


@torch.inference_mode()
def audit(root, verify_content=False):
    torch.set_num_threads(1)
    train = b.input_cache(root / 'v101_inputs.json', mmap=True)
    deploy = b.input_cache(root / 'v101_rgb.json', mmap=True)
    tr, va = b.scene_split(train['scenes'], 5)
    if (train['gt_paths'] != deploy['gt_paths'] or train['scenes'] != deploy['scenes'] or
            train['scale_sha256'] != deploy['scale_sha256'] or
            set(train['subcell_labels']) != set(tr) or set(tr) & set(va) or
            set(deploy).intersection(('subcell_labels', 'segs', 'layout'))):
        raise ValueError('Mismatched feature identities or split leakage')
    if verify_content:
        checked = set()
        for filename in ('v101_inputs.json', 'v101_rgb.json'):
            file = root / json.loads((root / filename).read_text())['scales']
            if file.resolve() in checked:
                continue
            digest = hashlib.sha256()
            with file.open('rb') as reader:
                for chunk in iter(lambda: reader.read(1 << 22), b''):
                    digest.update(chunk)
            if digest.hexdigest() != train['scale_sha256']:
                raise ValueError('Multiscale RGB feature content differs')
            checked.add(file.resolve())
    stats, scenes = Counter(), {}
    for idx in tr:
        with np.load(train['gt_paths'][idx]) as gt:
            labels = torch.from_numpy(gt['semantics'])
            mask = torch.from_numpy(gt['mask_camera'].astype(bool))
        points = b.make_frustum_ego(train['s2e'][idx], train['K'][idx], 'cpu')
        hits = b.surface.quadrant_hits(points, labels, mask, b.GRID_CFG)
        counts = count_targets(train['subcell_labels'][idx], hits)
        if counts['pairs'] != len(b.surface.hit_pairs(*hits)):
            raise ValueError('Independent pair count differs')
        stats.update(counts)
        scenes.setdefault(train['scenes'][idx], Counter()).update(counts)
    support = np.zeros(18, dtype=np.int64)
    for idx in va:
        with np.load(deploy['gt_paths'][idx]) as gt:
            labels = gt['semantics'][gt['mask_camera'].astype(bool)]
        support += np.bincount(labels, minlength=18)
    return dict(fold=5, training_frames=len(tr), development_frames=len(va),
                scale_file_verified=verify_content, teacher_train_only=True,
                development_visible_voxels_by_class=support.tolist(),
                training=report(stats), training_by_scene={k: report(v) for k, v in scenes.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root', type=Path, default=Path('work_dirs'))
    cli.add_argument('--verify-content', action='store_true')
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    result = audit(args.root, args.verify_content)
    print(json.dumps(result['training'], indent=2))
    print('Development support:', result['development_visible_voxels_by_class'])
    if args.out:
        with args.out.open('x') as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write('\n')
