"""Build the registered student Dataset in CPU-only flash and collate mini windows."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.create_4d_forecast_infos import build_forecast
from tools.eval.check_joint_entry import SCENES


def fingerprint(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def cache_digests(cache):
    """Read-only CPU reference under a PyTorch version supporting weights_only and mmap."""
    import torch
    from tools.eval import eval_real_nuscenes_v7 as bench
    torch.set_num_threads(1)
    pack = bench.input_cache(cache, mmap=True)
    entries = {}
    for i, path in enumerate(pack['gt_paths']):
        token = Path(path).parent.name
        if 'subcell_labels' in pack:
            if i in pack['subcell_labels']:
                entries[token] = fingerprint(pack['subcell_labels'][i])
            continue
        prob = bench.pv7.mapped_cityscapes(pack['segs'][i])
        x = bench.pack_prior(prob, pack['layout'][i])
        if x.shape != (6, 51, 16, 44) or token in entries:
            raise ValueError('Unexpected v9.8 cache or repeated token')
        entries[token] = fingerprint(x)
    if torch.cuda.is_initialized():
        raise RuntimeError('Cache reference initialized CUDA')
    return dict(torch=str(torch.__version__), entries=entries)


def check_all_priors(args, infos, sensors):
    """Compare real PNG pooling on all cameras to the independently packed cache."""
    from projects.mmdet3d_plugin.datasets.priorocc_student_dataset import load_prior, load_subcells
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import student_window
    if args.reference_python:
        # flash uses PyTorch 1.10. Transfer only per-token hashes from avnl.
        command = [str(args.reference_python), '-B', str(Path(__file__).resolve()),
                   '--reference-only', '--layout-cache', str(args.layout_cache)]
        ref = json.loads(subprocess.check_output(command, text=True))
    else:
        ref = cache_digests(args.layout_cache)
    entries = ref['entries']
    if args.prior_usage=='subcell':
        train = make_split(infos,args.root,False)
        if len(entries)!=242 or set(entries)!={r['token'] for r in train}:
            raise ValueError('Teacher must cover exactly the training frames')
        for i,row in enumerate(train):
            w = student_window(train,i,sensors,data_root=args.root)
            if fingerprint(load_subcells(w['paths'][1],args.root))!=entries[row['token']]:
                raise ValueError('Mismatched per-camera subcell labels')
        return entries,dict(frames=len(entries),camera_views=6*len(entries),reference_torch=ref['torch'],
                            cache=str(args.layout_cache),counts_shape=[6,17,32,88],
                            verification='SHA256 of contiguous uint8 counts matched for each train token',
                            digest_of_token_hashes=hashlib.sha256(json.dumps(entries,sort_keys=True).encode()).hexdigest())
    if len(entries) != 404 or set(entries) != {r['token'] for r in infos}:
        raise ValueError('Cache and dataset tokens differ')
    supported = 0
    for i, row in enumerate(infos):
        w = student_window(infos, i, sensors, data_root=args.root)
        x = load_prior(w['paths'][1], args.root, use_prior_layout=True)
        if fingerprint(x) != entries[row['token']]:
            raise ValueError(f'Full 51-channel mismatch for {row["token"]}')
        supported += int(x[:, 17:].ne(0).any(1).sum())
    if not supported:
        raise ValueError('No nonzero first moments in the student dataset')
    combined = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    return entries, dict(cache=str(args.layout_cache), reference_torch=ref['torch'],
                         verification='SHA256 of contiguous FP32 tensors matched for each sample token',
                         digest_of_token_hashes=combined, frames=len(entries), camera_views=6*len(entries),
                         channels=['q', 'q*dx', 'q*dy'], nonzero_moment_cells=supported)


def make_split(infos, root, test):
    rows = [r for r in infos if (Path(r['occ_path']).parent.name in SCENES) == test]
    errors = Counter()
    for i, row in enumerate(rows):
        if ((row['prev'] and (not i or rows[i-1]['token'] != row['prev'])) or
                (row['next'] and (i+1 == len(rows) or rows[i+1]['token'] != row['next']))):
            raise ValueError('Nonconsecutive sample tokens in split')
        row['forecast'] = build_forecast(rows, i, str(root), errors)
    return rows


def check_batch(dataset, rows, indices, sensors, root, training, reference=None):
    import torch
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import student_window
    loader = torch.utils.data.DataLoader(dataset, batch_size=2, sampler=indices, num_workers=0)
    if training:
        batch = next(iter(loader))
    else:
        # A test batch must be complete even when no labels can be opened.
        with patch('numpy.load', side_effect=AssertionError('Inference tried to read a label archive')), \
                patch('projects.mmdet3d_plugin.datasets.priorocc_student_dataset.load_subcells',
                      side_effect=AssertionError('Inference tried to access the teacher')):
            batch = next(iter(loader))
    fields = dict(rgb=(torch.uint8, (2, 6, 256, 704, 3)),
                  K=(torch.float32, (2, 6, 3, 3)), s2e=(torch.float32, (2, 6, 4, 4)),
                  prev2cur=(torch.float32, (2, 4, 4)), gaps=(torch.float64, (2,)),
                  image_valid=(torch.bool, (2,)))
    if training:
        fields.update(gt=(torch.uint8, (5, 200, 200, 16)), mask=(torch.bool, (5, 200, 200, 16)))
    if dataset.prior_usage in ('prior','both'):
        fields['seg_input'] = (torch.float32, (2, 6, 51 if dataset.use_prior_layout else 17, 16, 44))
    if training and dataset.prior_usage in ('supervise','both'):
        fields['seg_target'] = (torch.float32, (6, 17, 16, 44))
    if training and dataset.prior_usage=='subcell':
        fields['subcell_target'] = (torch.uint8,(6,17,32,88))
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
        if 'subcell_target' in batch and fingerprint(batch['subcell_target'][b])!=reference[row['token']]:
            raise ValueError('Teacher count order changed during collation')
        for name in ('K', 's2e', 'prev2cur', 'gaps', 'image_valid'):
            np.testing.assert_array_equal(batch[name][b].numpy(), w[name], err_msg=name)
        loaded = batch['rgb'][b].numpy().any(axis=(1, 2, 3, 4))
        np.testing.assert_array_equal(loaded, w['image_valid'])
        if 'seg_input' in batch:
            q = batch['seg_input'][b]
            np.testing.assert_array_equal(q.numpy().any(axis=(1,2,3,4)), w['image_valid'])
            if q.reshape(2, 6, -1, 17, 16, 44)[:, :, :, 8:10].any() or not torch.isfinite(q).all():
                raise ValueError('Legacy Cityscapes IDs survived')
            if 'seg_target' in batch and not torch.equal(q[1, :, :17], batch['seg_target'][b]):
                raise ValueError('Expected current-only classification labels')
            if reference is not None:
                for slot in np.flatnonzero(w['image_valid']):
                    key = rows[pos - 1 + slot]['token']
                    if fingerprint(q[slot]) != reference[key]:
                        raise ValueError(f'Incorrect collated prior at {key}')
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
    details = dict(samples=inspected, fields=sorted(batch), rgb_shape=list(batch['rgb'].shape))
    for key in ('seg_input', 'seg_target','subcell_target'):
        if key in batch:
            details[key + '_shape'] = list(batch[key].shape)
    return details


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('-1', ''):
        raise ValueError('Run with CUDA_VISIBLE_DEVICES=-1')
    if args.reference_only:
        print(json.dumps(cache_digests(args.layout_cache)))
        return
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
                  prior_usage=args.prior_usage, use_prior_layout=args.use_prior_layout,
                  source='BEVDet-style infos rebuilt from raw mini metadata',
                  collate='torch.utils.data.DataLoader default, two distinct scenes, workers=0')
    reference = None
    if args.prior_usage=='subcell' and not args.use_prior_layout:
        reference, report['subcells'] = check_all_priors(args, infos, sensors)
    if args.use_prior_layout:
        if args.prior_usage not in ('prior', 'both'):
            raise ValueError('Layout requires direct prior input')
        reference, report['layout'] = check_all_priors(args, infos, sensors)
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
                       test_mode=test, pipeline=[], prior_usage=args.prior_usage,
                       use_prior_layout=args.use_prior_layout)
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
            details = check_batch(ds, rows, indices, sensors, args.root, not test, reference)
            report[split] = dict(frames=len(rows), anchors=len(anchors), dataset_size=len(ds),
                                 scenes=len(first), batch=details)
            if args.use_prior_layout and args.prior_usage == 'both' and not test:
                # Prior-only has the identical live channels and no classifier target.
                control = build_dataset(dict(cfg, prior_usage='prior'))
                report['prior_only_train'] = check_batch(control, rows, indices, sensors,
                                                         args.root, True, reference)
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
    parser.add_argument('--out', type=Path)
    parser.add_argument('--prior-usage', choices=['none','supervise','prior','both','subcell'], default='none')
    parser.add_argument('--use-prior-layout', action='store_true')
    parser.add_argument('--layout-cache', type=Path, default=Path('work_dirs/v98_inputs.json'))
    parser.add_argument('--reference-python', type=Path, help='Optional CPU Python for mmap cache checks')
    parser.add_argument('--reference-only', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.reference_only and args.out is None:
        parser.error('Dataset verification requires --out')
    run(args)
