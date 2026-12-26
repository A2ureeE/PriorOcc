"""Bridge the registered CPU loader to a separate torch runtime using plain CPU tensors.

The training batch has 8 anchors in two groups of four from distinct scenes.
The evaluation batch is (cold, warm), without teacher or future supervision.
Load with torch.load(path, map_location='cpu', weights_only=True).
"""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.check_camera_detector import batch, datasets


def anchors(dataset):
    """Cover all six mini train scenes. Repeated scenes use disjoint 3+4 windows."""
    scenes = defaultdict(list)
    for i in dataset.anchor_indices:
        scenes[dataset.window_infos[i]['scene_token']].append(i)
    if len(scenes) != 6:
        raise ValueError('Expected the six mini training scenes')
    rng = np.random.default_rng(101)
    order = list(rng.permutation(sorted(scenes)))
    selected = []
    for scene in order + order[:2]:
        choices = [i for i in scenes[scene] if all(abs(i-j) >= 7 for j in selected)]
        selected.append(int(rng.choice(choices)))
    return selected


def class_weights(dataset):
    """Match the detector's training-only inverse-frequency weighting, free class last."""
    from projects.mmdet3d_plugin.datasets.priorocc_student_dataset import _occupancy
    counts = np.zeros(18, dtype=np.float64)
    for row in dataset.window_infos:
        gt, mask = _occupancy(row['occ_path'], row['token'], Path(dataset.data_root))
        counts += np.bincount(gt[mask], minlength=18)
    occupied = torch.from_numpy(counts[:-1])
    freq = (occupied.mean()/occupied.clamp_min(1)).pow(1/3).clamp(.6, 3.)
    weights = torch.ones(18, dtype=torch.float32)
    weights[:-1] = freq * (occupied.sum()/(occupied * freq).sum().clamp_min(1e-8))
    return weights


def check_batch(item, n):
    for key, value in item.items():
        if key in ('token', 'lidar_path'):
            if type(value) is not list or len(value) != n or any(type(s) is not str for s in value):
                raise ValueError(f'Invalid CPU metadata: {key}')
        elif (type(value) is not torch.Tensor or value.device.type != 'cpu' or
              value.shape[0] != (6*n if key == 'lidar_depth' else n)):
            raise ValueError(f'Unexpected batch field: {key}')


def export(root, out):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CUDA_VISIBLE_DEVICES=-1 for the CPU bridge')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    from projects.mmdet3d_plugin.models.model_utils.priorocc_student_inputs import (
        INPUT_KEYS, LidarProjector, prepare_targets)

    with tempfile.TemporaryDirectory(prefix='student_batches_') as tmp:
        (ds, _), validation, _ = datasets(root, Path(tmp))
        positions = anchors(ds)
        train = batch(ds, positions)
        projector = LidarProjector.from_infos(ds.data_infos, ds.sensors, ds.data_root)
        train['lidar_depth'] = prepare_targets(train, projector, 'cpu').lidar_depth
        weights = class_weights(ds)
        denied = AssertionError('Test sample attempted to read a target')
        with patch('numpy.load', side_effect=denied), patch('numpy.fromfile', side_effect=denied), \
                patch('projects.mmdet3d_plugin.datasets.priorocc_student_dataset.load_subcells',
                      side_effect=denied):
            test = batch(*validation)
    extra = {'gt', 'mask', 'subcell_target', 'lidar_path', 'lidar_depth'}
    if set(train) != INPUT_KEYS | extra or set(test) != INPUT_KEYS:
        raise ValueError('Invalid supervision boundary')
    check_batch(train, 8)
    check_batch(test, 2)
    if (train['lidar_depth'].shape != (48, 16, 44) or not (train['gaps'] > 0).all() or
            train['subcell_target'].shape != (8, 6, 17, 32, 88) or
            (test['gaps'] > 0).sum(1).tolist() != [0, 2] or torch.cuda.is_initialized()):
        raise ValueError('Invalid student bridge')
    with out.open('xb') as f:
        torch.save(dict(train=train, test=test, weights=weights), f)
    print('Saved', out, out.stat().st_size, 'bytes')
    print('Training positions', positions, 'visible depth cells', int((train['lidar_depth'] > 0).sum()))
    print('Training tokens', train['token'])
    print('Test tokens', test['token'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    parser.add_argument('--out', type=Path, default=Path('work_dirs/student_batches.pt'))
    args = parser.parse_args()
    export(args.root, args.out)
