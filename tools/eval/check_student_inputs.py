"""CPU parity audit for registered RGB windows, causal motion and LiDAR supervision."""
import argparse
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import runpy
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
student = runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/models/model_utils/priorocc_student_inputs.py'))


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def reference(cache):
    from tools.eval import eval_real_nuscenes_v7 as b
    pack = b.input_cache(cache, mmap=True)
    train, _ = b.scene_split(pack['scenes'], 5)
    return {Path(pack['gt_paths'][i]).parent.name: pack['lidar_d'][i].float().numpy()
            for i in train}


def check_rgb(batch, inputs):
    from tools.eval.check_priorocc_v7_images import normalized
    from tools.eval.eval_real_nuscenes_v7 import make_frustum_ego
    for t, rows, frame in [(0, inputs.history_rows, inputs.previous),
                           (1, range(len(inputs.tokens)), inputs.current)]:
        for j, i in enumerate(rows):
            actual = slice(6*j, 6*j+6)
            rgb = normalized(batch['rgb'][i, t], 'cpu')
            geometry = make_frustum_ego(batch['s2e'][i, t], batch['K'][i, t], 'cpu')
            if not torch.equal(frame.rgb[actual], rgb) or not torch.equal(frame.points[actual], geometry):
                raise ValueError('Raw six-view encoder input or frustum drift')
            if frame.prior is not None:
                raise ValueError('Predictions should never receive teacher pixels')


def check_motion(inputs):
    from tools.eval import ego_motion
    ids = torch.arange(len(inputs.tokens)) + 10
    prev = ids[list(inputs.history_rows)] - 10 if inputs.history_rows else None
    visits = []
    for i, ((old, now), result, cold) in enumerate(
            inputs.observations(ids, prev, ego_motion.extrapolate)):
        length = int((inputs.gaps[i] > 0).sum())
        visits.append(length)
        if cold != (length == 0) or int(old) != (i if length else i+10) or int(now) != i+10:
            raise ValueError('History probability assigned to the wrong sample')
        delta, forecast = ego_motion.unpack(result)
        np.testing.assert_array_equal(delta, inputs.prev2cur[i, 1])
        if length < 2:
            if forecast is not None:
                raise ValueError('No acceleration estimate for short history')
        else:
            ref = ego_motion.predict(inputs.prev2cur[i], inputs.gaps[i], 'acceleration')
            np.testing.assert_array_equal(forecast, ref)
    return visits


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU audit requires CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(1)
    if args.reference_only:
        np.savez(sys.stdout.buffer, **reference(args.cache))
        return
    if not args.verify and (not args.out or args.out.exists()):
        raise ValueError('Use a fresh --out report or --verify to replay an existing audit')
    from mmdet3d.datasets.builder import build_dataset
    from projects.mmdet3d_plugin import datasets
    from projects.mmdet3d_plugin.datasets.priorocc_student_window import student_window
    from tools.eval.check_student_dataset import make_split
    from tools.eval.check_student_windows import build_infos
    from tools.eval import ego_motion

    if args.reference_python:
        command = [str(args.reference_python), '-B', str(Path(__file__).resolve()),
                   '--cache', str(args.cache), '--reference-only']
        with np.load(io.BytesIO(subprocess.check_output(command)), allow_pickle=False) as data:
            ref = {k: data[k] for k in data.files}
    else:
        ref = reference(args.cache)
    infos, sensors = build_infos(args.root)
    train = make_split(infos, args.root, False)
    test = make_split(infos, args.root, True)
    if len(ref) != 242 or set(ref) != {r['token'] for r in train} or len(test) != 162:
        raise ValueError('Expected the complete mini fold 5')
    projector = student['LidarProjector'](args.root, 'v1.0-mini', ref)
    start = time.perf_counter()
    labels = 0
    exact = changed = bin_error = valid_error = 0
    maximum = 0.
    hashes = {}
    for i, info in enumerate(train):
        token = info['token']
        path = args.root / sensors[token]['LIDAR_TOP']['filename']
        w = student_window(train, i, sensors, data_root=args.root)
        depth = projector.frame(token, path, w['K'][1], w['s2e'][1])
        hashes[token] = digest(depth)
        other = torch.from_numpy(ref[token])
        exact += int(torch.equal(other, depth))
        maximum = max(maximum, float((depth-other).abs().max()))
        changed += int((depth != other).sum())
        valid_error += int(((depth>0) != (other>0)).sum())
        bin_error += int(((depth*2).long() != (other*2).long()).sum())
        labels += int((depth > 0).sum())
    stats = dict(train_scans=len(train), camera_views=len(train)*6, valid_depth_cells=labels,
                 sha256_of_token_hashes=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                 exact_frames=exact, changed_fp32_cells=changed, max_difference_m=maximum,
                 valid_disagreement=valid_error, depth_bin_disagreement=bin_error,
                 method='Nearest LiDAR depth at 16x44, per training token and camera',
                 cache=str(args.cache), host_seconds_including_window_calibration=time.perf_counter()-start)
    print('Depth parity:', stats, flush=True)
    if valid_error or bin_error or changed:
        raise ValueError('Measured depth targets differ from FP32 reference')

    # Populate standard fields omitted by the mini RGB-only metadata fixture.
    meta = args.root/'v1.0-mini'
    calibrated = {r['token']: r for r in json.loads((meta/'calibrated_sensor.json').read_text())}
    lidars = {r['sample_token']: calibrated[r['calibrated_sensor_token']]
              for r in json.loads((meta/'sample_data.json').read_text())
              if r['is_key_frame'] and Path(r['filename']).parent.name=='LIDAR_TOP'}
    for row in train:
        sensor = lidars[row['token']]
        row.update(lidar2ego_rotation=sensor['rotation'], lidar2ego_translation=sensor['translation'])

    def batch(rows, testing):
        ann = Path(tmp)/('test.pkl' if testing else 'train.pkl')
        with ann.open('xb') as f:
            pickle.dump(dict(infos=rows, metadata=dict(version='v1.0-mini')), f)
        ds = build_dataset(dict(type='PriorOccStudentDataset', ann_file=str(ann),
                                data_root=str(args.root), test_mode=testing, pipeline=[],
                                prior_usage='subcell'))
        if not isinstance(ds, datasets.PriorOccStudentDataset):
            raise ValueError('Wrong registry entry')
        starts = [i for i, row in enumerate(rows) if not row['prev']]
        positions = ([starts[0]+2, starts[1], starts[2]+1, starts[3]]
                     if testing else [i+2 for i in starts[:4]])
        indices = [ds.anchor_indices.index(i) for i in positions]
        loader = torch.utils.data.DataLoader(ds, batch_size=4, sampler=indices, num_workers=0)
        item = next(iter(loader))
        if item['token'] != [rows[i]['token'] for i in positions]:
            raise ValueError('Collation changed frame order')
        return item, ds

    with tempfile.TemporaryDirectory(prefix='student_inputs_') as tmp:
        current, dataset = batch(train, False)
        indexed = student['LidarProjector'].from_infos(dataset.data_infos, dataset.sensors, args.root)
        if len(indexed.entries)!=206:
            raise ValueError('Unexpected number of forecast anchors')
        for token, entry in indexed.entries.items():
            original = projector.entries[token]
            if entry[0]!=original[0] or any(not np.array_equal(u,v) for u,v in zip(entry[1:],original[1:])):
                raise ValueError('BEVDet and raw sensor metadata differ')
        print('Matched BEVDet and raw metadata at',len(indexed.entries),'anchors',flush=True)
        x = student['prepare_inputs'](current, 'cpu', training=True)
        y = student['prepare_targets'](current, indexed, 'cpu')
        check_rgb(current, x)
        for j, token in enumerate(x.tokens):
            if digest(y.lidar_depth[6*j:6*j+6]) != hashes[token]:
                raise ValueError('Wrong LiDAR scan after training collation')
        if y.subcell_target.shape != (24, 17, 32, 88) or y.seg_target is not None:
            raise ValueError('Incorrect train-only teacher assignment')
        tables = x.training_maps(ego_motion.predict, lambda p, nx, ny, dev, fc: torch.from_numpy(fc), 'cpu')
        assert tables.shape == (4, 5, 3, 3)
        stats['train_batch'] = dict(views_per_frame=len(x.current.rgb), previous_views=len(x.previous.rgb),
                                    histories=check_motion(x), gt=list(y.gt.shape), mask=list(y.mask.shape),
                                    lidar=list(y.lidar_depth.shape), teacher=list(y.subcell_target.shape),
                                    forecast=list(tables.shape))
        del x, y, current
        gc.collect()
        deny = AssertionError('Evaluation attempted a label read')
        with patch('numpy.load', side_effect=deny), patch('numpy.fromfile', side_effect=deny), \
                patch('projects.mmdet3d_plugin.datasets.priorocc_student_dataset.load_subcells', side_effect=deny):
            current, _ = batch(test, True)
            x = student['prepare_inputs'](current, 'cpu')
            check_rgb(current, x)
            stats['test_batch'] = dict(views_per_frame=len(x.current.rgb), previous_views=len(x.previous.rgb),
                                       histories=check_motion(x), fields=sorted(current),
                                       previous_rows=x.history_rows, label_access_blocked=True)
    if stats['test_batch']['histories'] != [2, 0, 1, 0] or torch.cuda.is_initialized():
        raise ValueError('Missing mixed history or unexpected CUDA initialization')
    stats.update(dataset='PriorOccStudentDataset', torch=str(torch.__version__), device='cpu',
                 threads=torch.get_num_threads(), pixels_frustum_exact=True, split=5,
                 note='CPU input/target adapter only. The full detector and fused CUDA paths were not executed.')
    if args.verify:
        expected = json.loads(args.verify.read_text())
        check = json.loads(json.dumps(stats))
        for item in (expected, check):
            item.pop('host_seconds_including_window_calibration')
        if expected != check:
            raise ValueError('Replay differs from the archived input audit')
        print('Reproduced',args.verify)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(stats, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    p.add_argument('--cache', type=Path, default=Path('work_dirs/v85_geometry.pt'))
    p.add_argument('--reference-python', type=Path)
    p.add_argument('--reference-only', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--out', type=Path)
    mode.add_argument('--verify', type=Path)
    run(p.parse_args())
