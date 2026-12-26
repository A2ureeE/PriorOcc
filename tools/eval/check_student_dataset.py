"""Build the registered student Dataset in CPU-only flash and collate mini windows."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import pickle
import sys
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.create_4d_forecast_infos import build_forecast
from tools.eval.check_joint_entry import SCENES


def make_split(infos, root, test):
    rows = [r for r in infos if (Path(r['occ_path']).parent.name in SCENES) == test]
    errors = Counter()
    for i, row in enumerate(rows):
        if ((row['prev'] and (not i or rows[i-1]['token'] != row['prev'])) or
                (row['next'] and (i+1 == len(rows) or rows[i+1]['token'] != row['next']))):
            raise ValueError('Nonconsecutive sample tokens in split')
        row['forecast'] = build_forecast(rows, i, str(root), errors)
    return rows


def check_batch(dataset, rows, indices, sensors, root, training):
    import torch
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import student_window
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, sampler=indices, num_workers=0)
    if training:
        batch = next(iter(loader))
    else:
        # A test batch must be complete even when no labels can be opened.
        with patch('numpy.load', side_effect=AssertionError('Inference tried to read a label archive')):
            batch = next(iter(loader))
    fields = dict(rgb=(torch.uint8, (2, 6, 256, 704, 3)),
                  K=(torch.float32, (2, 6, 3, 3)), s2e=(torch.float32, (2, 6, 4, 4)),
                  prev2cur=(torch.float32, (2, 4, 4)), gaps=(torch.float64, (2,)),
                  image_valid=(torch.bool, (2,)))
    if training:
        fields.update(gt=(torch.uint8, (5, 200, 200, 16)), mask=(torch.bool, (5, 200, 200, 16)))
    if dataset.prior_usage in ('prior','both'):
        fields['seg_input'] = (torch.float32, (2, 6, 17, 16, 44))
    if training and dataset.prior_usage in ('supervise','both'):
        fields['seg_target'] = (torch.float32, (6, 17, 16, 44))
    if set(batch) != set(fields) | {'token'} | ({'lidar_path'} if training else set()):
        raise ValueError('Unexpected fields in registered student sample')
    for key, (dtype, dims) in fields.items():
        t = batch[key]
        if t.device.type != 'cpu' or t.dtype != dtype or tuple(t.shape) != (2, *dims):
            raise ValueError(f'Wrong collated shape, device or dtype for {key}')
    inspected = []
    for b, idx in enumerate(indices):
        pos = dataset.anchor_indices[idx]
        row = rows[pos]
        w = student_window(rows, pos, sensors, data_root=root)
        if batch['token'][b] != row['token']:
            raise ValueError('Collation changed sample identity')
        for name in ('K', 's2e', 'prev2cur', 'gaps', 'image_valid'):
            np.testing.assert_array_equal(batch[name][b].numpy(), w[name], err_msg=name)
        loaded = batch['rgb'][b].numpy().any(axis=(1, 2, 3, 4))
        np.testing.assert_array_equal(loaded, w['image_valid'])
        if 'seg_input' in batch:
            q = batch['seg_input'][b]
            np.testing.assert_array_equal(q.numpy().any(axis=(1,2,3,4)), w['image_valid'])
            if q[:, :, 8:10].any():
                raise ValueError('Legacy Cityscapes IDs survived')
            if 'seg_target' in batch and not torch.equal(q[1], batch['seg_target'][b]):
                raise ValueError('Expected current-only classification labels')
        record = dict(token=row['token'], scene=Path(row['occ_path']).parent.name,
                      original_index=pos, history_length=w['history_length'])
        if training:
            if (w['history_length'] != 2 or
                    Path(batch['lidar_path'][b]) != root / row['lidar_path'] or
                    not Path(batch['lidar_path'][b]).is_file()):
                raise ValueError('Missing train history or wrong LiDAR path')
            # Derive reference paths from the raw scene and next-token chain,
            # independent of the forecast paths supplied to the dataset.
            visible = []
            for k in range(5):
                token = rows[pos + k]['token']
                path = root / 'gts' / record['scene'] / token / 'labels.npz'
                with np.load(path, allow_pickle=False) as ref:
                    np.testing.assert_array_equal(batch['gt'][b, k].numpy(), ref['semantics'])
                    np.testing.assert_array_equal(batch['mask'][b, k].numpy(), ref['mask_camera'].astype(bool))
                visible.append(int(batch['mask'][b, k].sum()))
            record['visible_voxels'] = visible
        inspected.append(record)
    if len({r['scene'] for r in inspected}) != 2:
        raise ValueError('Expected two different scenes per batch')
    return dict(samples=inspected, fields=sorted(batch), rgb_shape=list(batch['rgb'].shape))


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('-1', ''):
        raise ValueError('Run with CUDA_VISIBLE_DEVICES=-1')
    import torch
    import mmcv
    import mmdet
    import mmdet3d
    from mmdet3d.datasets.builder import DATASETS, build_dataset
    from projects.mmdet3d_plugin import datasets
    from projects.mmdet3d_plugin.core.evaluation.priorocc_joint import timeline
    from tools.eval.check_student_windows import build_infos
    torch.set_num_threads(1)
    name = 'PriorOccStudentDataset'
    if DATASETS.get(name) is not datasets.PriorOccStudentDataset:
        raise ValueError('Student dataset registry mismatch')
    infos, sensors = build_infos(args.root)
    report = dict(dataset=name, fold=5, mmcv=mmcv.__version__, mmdet=mmdet.__version__,
                  mmdet3d=mmdet3d.__version__, torch=str(torch.__version__), device='cpu',
                  source='BEVDet-style infos rebuilt from raw mini metadata',
                  collate='torch.utils.data.DataLoader default, two distinct scenes, workers=0')
    with tempfile.TemporaryDirectory(prefix='priorocc_dataset_') as tmp:
        for test, split in ((False, 'train'), (True, 'test')):
            rows = make_split(infos, args.root, test)
            anchors = sorted(timeline(rows))
            first = [i for i, r in enumerate(rows) if not r['prev']]
            expected = (162, 138, 4) if test else (242, 206, 6)
            if (len(rows), len(anchors), len(first)) != expected:
                raise ValueError(f'Wrong fold 5 {split} timeline')
            ann_file = Path(tmp) / (split + '_forecast_2s.pkl')
            with ann_file.open('xb') as f:
                pickle.dump(dict(infos=rows, metadata=dict(version='v1.0-mini')), f)
            cfg = dict(type=name, ann_file=str(ann_file), data_root=str(args.root),
                       test_mode=test, pipeline=[], prior_usage=args.prior_usage)
            ds = build_dataset(cfg)
            selection = list(range(len(rows))) if test else anchors
            if (len(ds) != len(selection) or list(ds.anchor_indices) != selection
                    or [r['token'] for r in ds.data_infos] != [rows[i]['token'] for i in selection]):
                raise ValueError(f'Wrong registered {split} indices')
            if test:
                # One cold start and one complete window in a different scene.
                indices = [first[0], first[1] + 2]
            else:
                # Both previous images belong to rows filtered out for training.
                indices = [anchors.index(i + 2) for i in first[:2]]
            details = check_batch(ds, rows, indices, sensors, args.root, not test)
            report[split] = dict(frames=len(rows), anchors=len(anchors), dataset_size=len(ds),
                                 scenes=len(first), batch=details)
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    report.update(train_gt_and_masks_exact=10, test_label_reads=0,
                  test_history_lengths=[s['history_length'] for s in report['test']['batch']['samples']])
    if report['test_history_lengths'] != [0, 2]:
        raise ValueError('Cold and complete test histories required')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--prior-usage', choices=['none','supervise','prior','both'], default='none')
    run(parser.parse_args())
