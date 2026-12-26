"""Check actual camera configs, train-only image labels and causal RGB predictions on mini."""
import argparse
from collections import Counter
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import check_camera_detector as smoke

VARIANTS = {96: 'Real_v96_both', 103: 'Real_v103_correct', 105: 'Real_v105_paired'}


def training_step(model, ds, positions, teacher):
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import CAM_ORDER
    from projects.mmdet3d_plugin.models.model_utils.priorocc_student_inputs import INPUT_KEYS
    root = Path(ds.data_root)
    anchor, = positions
    prev, now = (ds.window_infos[i]['token'] for i in (anchor-1, anchor))
    rgb = [root/ds.sensors[t][c]['filename'] for t in (prev, now) for c in CAM_ORDER]
    png = [root/'seg_2d_labels'/p.relative_to(root).with_suffix('.png') for p in rgb[6:]] if teacher else []
    expected = Counter(rgb + png)
    original = Image.open

    def read(path, *args, **kwargs):
        if expected[Path(path)] <= 0:
            raise ValueError(f'Unexpected training image read: {path}')
        expected[Path(path)] -= 1
        return original(path, *args, **kwargs)

    model.train()
    with patch('PIL.Image.open', side_effect=read):
        model.set_training_data(ds)
        item = smoke.batch(ds, positions)
        fields = INPUT_KEYS | {'gt', 'mask', 'lidar_path'} | ({'seg_target'} if teacher else set())
        if set(item) != fields or any(expected.values()):
            raise ValueError('Unexpected inputs or missing image reads')
        if teacher:
            q = item['seg_target']
            if q.shape != (1, 6, 17, 16, 44) or not torch.isfinite(q).all() or q.sum() <= 0:
                raise ValueError('Incorrect six-camera target')
        out = model.train_step(item, optimizer=None)
    logs = out['log_vars']
    if (out['num_samples'] != 1 or not out['loss'].requires_grad or not np.isfinite(list(logs.values())).all()
            or ('loss_teacher' in logs) != teacher or (teacher and logs['loss_teacher'] <= 0)
            or not {'loss_occ', 'loss_depth', 'loss_temporal'}.issubset(logs)):
        raise ValueError(f'Unexpected train_step result: {logs}')
    out['loss'].backward()
    active = Counter()
    zero = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError(f'Disconnected or nonfinite gradient: {name}')
        if p.grad.abs().max() > 0:
            active[name.split('.')[0]] += 1
        else:
            zero.append(name)
        p.grad = None
    if not {'head', 'encoder', 'spatial'}.issubset(active):
        raise ValueError(f'Inactive training branches: {active}')
    return dict(token=now, fields=sorted(item), num_samples=out['num_samples'], losses=logs,
                rgb_reads=len(rgb), current_png_reads=len(png), previous_png_reads=0,
                nonzero_grad_tensors=active, zero_grad_tensors=zero, missing_grad_tensors=[])


def run_variant(version, root, tmp, train, test, rows):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from projects.mmdet3d_plugin.models.detectors import PriorOccCameraStudent

    path = Path(f'projects/configs/priorocc/priorocc-camera-v{version}.py')
    cfg = Config.fromfile(str(ROOT/path))
    teacher = version == 103
    if (cfg.model.variant != VARIANTS[version] or
            cfg.data.train.prior_usage != ('supervise' if teacher else 'none') or
            any(cfg.data[k].get('prior_usage', 'none') != 'none' for k in ('test', 'val'))):
        raise ValueError('Wrong model or prior usage in the inherited configuration')
    # Keep the actual dataset options and substitute only the fold-5 mini metadata.
    def split(name, fixture):
        ds, positions = fixture
        return build_dataset(dict(cfg.data[name], data_root=str(root), ann_file=str(tmp/f'{name}.pkl'),
                                  sensors=ds.sensors)), positions

    training = split('train', train)
    testing = split('test', test)
    torch.manual_seed(0)
    np.random.seed(0)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    if not isinstance(model, PriorOccCameraStudent) or model.spatial.variant != VARIANTS[version]:
        raise ValueError('Wrong registry entry')
    stats = training_step(model, *training, teacher)
    print(version, 'train_step + backward', stats['losses'], stats['nonzero_grad_tensors'], flush=True)
    deny = AssertionError('Inference attempted to load a prior image')
    with patch('projects.mmdet3d_plugin.datasets.priorocc_student_dataset.load_prior', side_effect=deny):
        predictions, inference = smoke.predict(model, *testing, rows)
    inference['outputs'] = smoke.validate(predictions, rows, testing[1])
    digest = hashlib.sha256()
    for pred in predictions:
        for volume in [pred['occ_current'], *pred['occ_future']]:
            digest.update(np.asarray(volume).tobytes())
    inference.update(png_reads=0, sha256=digest.hexdigest())
    print(version, 'cold + warm, all ten volumes OK', flush=True)
    return dict(config=str(path), variant=cfg.model.variant, samples=cfg.model.samples,
                prior_usage=cfg.data.train.prior_usage, training=stats, inference=inference)


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CUDA_VISIBLE_DEVICES=-1')
    if args.out and args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    records = []
    with tempfile.TemporaryDirectory(prefix='camera_variants_') as tmp:
        tmp = Path(tmp)
        fixtures = smoke.datasets(args.root, tmp)
        for version in VARIANTS:
            records.append(run_variant(version, args.root, tmp, *fixtures))
            gc.collect()
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    report = dict(torch=str(torch.__version__), device='cpu', threads=torch.get_num_threads(),
                  seed=0, split=5, variants=records,
                  note='One training window and two inference anchors per config. No optimizer or GPU. '
                       'Untrained output hashes identify these smoke runs only. No mIoU or speed estimate.')
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.out:
        with args.out.open('x') as handle:
            handle.write(text+'\n')
    else:
        print(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    parser.add_argument('--out', type=Path)
    run(parser.parse_args())
