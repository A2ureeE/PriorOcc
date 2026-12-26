"""Exercise the registered RGB detector on mini with one CPU backward and mixed histories.

This is an integration test, not a trained checkpoint evaluation or a speed estimate.
Run under the MMDetection3D environment with CUDA_VISIBLE_DEVICES=-1 and one CPU thread.
"""
import argparse
from collections import Counter
import gc
import json
import os
from pathlib import Path
import pickle
import resource
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONFIG = dict(type='PriorOccCameraStudent', variant='Real_v101_assign',
              backbone='work_dirs/student_backbone.npz', samples=128, checkpointing=False)


def datasets(root, tmp, prior_usage='subcell'):
    from mmdet3d.datasets.builder import build_dataset
    from projects.mmdet3d_plugin.datasets import PriorOccStudentDataset
    from tools.eval.check_student_dataset import make_split
    from tools.eval.check_student_windows import build_infos

    infos, sensors = build_infos(root)
    train = make_split(infos, root, False)
    test = make_split(infos, root, True)
    # The mini RGB fixture omits BEVDet's two LiDAR calibration fields.
    meta = root/'v1.0-mini'
    cal = {r['token']: r for r in json.loads((meta/'calibrated_sensor.json').read_text())}
    lidar = {r['sample_token']: cal[r['calibrated_sensor_token']]
             for r in json.loads((meta/'sample_data.json').read_text())
             if r['is_key_frame'] and Path(r['filename']).parent.name == 'LIDAR_TOP'}
    for row in train:
        sensor = lidar[row['token']]
        row.update(lidar2ego_rotation=sensor['rotation'], lidar2ego_translation=sensor['translation'])

    def build(rows, testing):
        path = tmp/('test.pkl' if testing else 'train.pkl')
        with path.open('xb') as f:
            pickle.dump(dict(infos=rows, metadata=dict(version='v1.0-mini')), f)
        ds = build_dataset(dict(type='PriorOccStudentDataset', ann_file=str(path), data_root=str(root),
                                sensors=sensors, test_mode=testing, prior_usage=prior_usage, pipeline=[],
                                mmcv_collate=True))
        if not isinstance(ds, PriorOccStudentDataset) or len(ds) != (162 if testing else 206):
            raise ValueError('Expected full mini fold 5')
        starts = [i for i, row in enumerate(rows) if not row['prev']]
        positions = [starts[0], starts[1]+2] if testing else [starts[0]+2]
        return ds, positions

    return build(train, False), build(test, True), test


def batch(dataset, positions):
    from mmdet3d.datasets import build_dataloader
    from mmcv.parallel import scatter
    indices = [dataset.anchor_indices.index(i) for i in positions]
    loader = build_dataloader(torch.utils.data.Subset(dataset, indices), samples_per_gpu=len(indices),
                              workers_per_gpu=0, num_gpus=1, dist=False, shuffle=False)
    item, = scatter(next(iter(loader)), [-1])
    if item['token'] != [dataset.window_infos[i]['token'] for i in positions]:
        raise ValueError('MMCV scatter changed sample order')
    return item


def backward(model, ds, indices):
    model.train()
    model.set_training_data(ds)
    item = batch(ds, indices)
    if item['gt'].shape != (1, 5, 200, 200, 16) or item['subcell_target'].shape != (1, 6, 17, 32, 88):
        raise ValueError('Expected five GT volumes and six teacher maps')
    losses = model(return_loss=True, **item)
    if not isinstance(losses, dict) or not losses:
        raise ValueError('Empty detector loss dictionary')
    if not all(torch.is_tensor(x) and x.ndim == 0 and torch.isfinite(x) for x in losses.values()):
        raise ValueError('Expected finite scalar losses')
    terms = {k: x for k, x in losses.items() if k.startswith('loss_')}
    if not terms or not all(x.requires_grad for x in terms.values()):
        raise ValueError('Detached or missing training loss')
    print('Losses', {k: float(x.detach()) for k, x in terms.items()}, flush=True)
    sum(terms.values()).backward()
    active = Counter()
    missing = []
    zero = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing.append(name)
        elif not torch.isfinite(p.grad).all():
            raise ValueError(f'Nonfinite gradient of {name}')
        elif p.grad.abs().max() > 0:
            active[name.split('.')[0]] += 1
        else:
            zero.append(name)
        p.grad = None
    if not active or missing:
        raise ValueError(f'Disconnected parameters, active={active}, missing={missing}')
    return dict(token=item['token'][0], losses={k: float(v.detach()) for k, v in terms.items()},
                nonzero_grad_tensors=active, zero_grad_tensors=zero, missing_grad_tensors=missing,
                optimizer_step=False, teacher_shape=list(item['subcell_target'].shape))


@torch.no_grad()
def predict(model, ds, positions, rows):
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import CAM_ORDER

    model.eval()
    # Limit RGB reads independently of student_window. No forecast or target metadata
    # survives on the dataset, and no future sensor calibrations are available.
    cold, warm = positions
    allowed = [cold, warm-1, warm]
    paths = Counter(Path(ds.data_root)/ds.sensors[rows[i]['token']][c]['filename']
                    for i in allowed for c in CAM_ORDER)
    history = {cold, warm-2, warm-1, warm}
    ds.sensors = {rows[i]['token']: ds.sensors[rows[i]['token']] for i in history}
    for i, row in enumerate(ds.window_infos):
        for key in ('forecast', 'next', 'occ_path', 'lidar_path'):
            row.pop(key, None)
        if i not in history:
            row.clear()
    original = Image.open

    def only_rgb(path, *args, **kwargs):
        if paths[Path(path)] <= 0:
            raise ValueError(f'Unexpected image {path}')
        paths[Path(path)] -= 1
        return original(path, *args, **kwargs)

    denied = AssertionError('Inference attempted to load LiDAR, GT or a teacher')
    forbidden = ('gt', 'mask', 'subcell_target', 'lidar_path', 'future_poses', 'seg_input')
    with patch('PIL.Image.open', side_effect=only_rgb), patch('numpy.load', side_effect=denied), \
            patch('numpy.fromfile', side_effect=denied), \
            patch('projects.mmdet3d_plugin.datasets.priorocc_student_dataset.load_subcells',
                  side_effect=denied):
        item = batch(ds, positions)
        if set(item) != {'K', 's2e', 'rgb', 'token', 'image_valid', 'gaps', 'prev2cur'}:
            raise ValueError('Unexpected test fields')
        if (item['gaps'] > 0).sum(1).tolist() != [0, 2] or any(paths.values()):
            raise ValueError('Expected cold start and a complete two-pose history')
        outputs = model(return_loss=False, rescale=True, **item)
        # Fail if a future-aware entry point can silently bypass the inference whitelist.
        for key in forbidden:
            try:
                model(return_loss=False, **item, **{key: None})
            except ValueError:
                continue
            raise ValueError(f'Inference accepted a forbidden field: {key}')
    if not isinstance(outputs, list) or len(outputs) != 2:
        raise ValueError('Expected one output dictionary per sample')
    return outputs, dict(rgb_views=18, history_lengths=[0, 2], test_fields=sorted(item),
                         rejected_test_fields=forbidden, xyz=[200, 200, 16], horizons_sec=[0, .5, 1, 1.5, 2],
                         target_reads_blocked=True, future_sensor_metadata_removed=True)


def validate(outputs, rows, positions):
    """Open labels only after decoding. Count visible voxels using the actual evaluator."""
    from projects.mmdet3d_plugin.core.evaluation.priorocc_joint import HORIZONS, histogram
    results = []
    for entry, i in zip(outputs, positions):
        if (not isinstance(entry, dict) or entry.get('sample_token') != rows[i]['token'] or
                tuple(entry.get('horizons_sec', HORIZONS)) != HORIZONS or len(entry['occ_future']) != 4):
            raise ValueError('Wrong detector sample token or horizon order')
        counts = []
        for step, pred in enumerate([entry['occ_current'], *entry['occ_future']]):
            if rows[i+step]['scene_token'] != rows[i]['scene_token']:
                raise ValueError('Fixture must stay inside one scene')
            with np.load(Path(rows[i+step]['occ_path'])/'labels.npz', allow_pickle=False) as ref:
                gt, mask = ref['semantics'], ref['mask_camera']
                cm = histogram(pred, gt, mask)
                if gt.shape != (200, 200, 16) or not cm.sum() or cm.sum() != ((gt < 18) & (mask != 0)).sum():
                    raise ValueError('Invalid class volume or camera mask')
                counts.append(int(cm.sum()))
        results.append(dict(token=entry['sample_token'], visible_voxels=counts,
                            eligible_for_4d_metric=rows[i]['forecast'] is not None))
    return results


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Run with CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    if args.out and args.out.exists():
        raise ValueError('Use a fresh --out or omit for a dry run')
    from mmdet3d.models import build_detector
    from projects.mmdet3d_plugin.models.detectors.priorocc_camera_student import PriorOccCameraStudent

    with tempfile.TemporaryDirectory(prefix='camera_detector_') as tmp:
        train, test, rows = datasets(args.root, Path(tmp))
        model = build_detector(CONFIG.copy())
        model.init_weights()
        if not isinstance(model, PriorOccCameraStudent) or any(p.is_cuda for p in model.parameters()):
            raise ValueError('Expected a CPU camera detector')
        print('Registered training and evaluation datasets and detector', flush=True)
        training = backward(model, *train)
        print('Backward OK', training['nonzero_grad_tensors'], flush=True)
        gc.collect()
        outputs, inference = predict(model, *test, rows)
        inference['outputs'] = validate(outputs, rows, test[1])
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    report = dict(config=CONFIG, dataset='PriorOccStudentDataset', split=5, prior_usage='subcell',
                  dataloader='mmdet3d.datasets.build_dataloader', mmcv_collate=True, scatter_targets=[-1],
                  torch=str(torch.__version__), device='cpu', threads=torch.get_num_threads(), seed=0,
                  peak_process_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1),
                  training=training, inference=inference,
                  note='Integration smoke only. No optimizer, GPU, mIoU or throughput measurement.')
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if args.out:
        with args.out.open('x') as handle:
            handle.write(data+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    parser.add_argument('--out', type=Path)
    run(parser.parse_args())
