"""Verify mini camera metadata and segmentation files against the frozen cache.

An optional new cache uses LiDAR-time ego coordinates, PIL pixel centers and
new depth projections. Dropping legacy label IDs is a separate intervention.
The original cache, pseudo-labels and Occ3D ground truth remain untouched.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval import eval_real_nuscenes_v7 as bench


def relative_pose(reference, capture):
    """Transform camera-time ego to reference-time ego, subtracting in FP64."""
    ref = source._quat_to_rot(reference['rotation']).astype(np.float64)
    rot = source._quat_to_rot(capture['rotation']).astype(np.float64)
    out = np.eye(4)
    out[:3, :3] = ref.T @ rot
    out[:3, 3] = ref.T @ (np.array(capture['translation']) - reference['translation'])
    return out


def drop_unmapped(q):
    # Only a diagnostic under the repository's current Cityscapes mapping.
    out = q.float().clone()
    out[..., [8, 9], :, :] = 0.
    return (out / out.sum(-3, keepdim=True).clamp_min(1e-6)).to(q.dtype)


def run(args):
    torch.set_num_threads(1)
    pack = torch.load(args.cache, map_location='cpu', weights_only=True)
    records = source.build_index()
    if [r['gt_path'] for r in records] != pack['gt_paths'] or len(records) != 404:
        raise ValueError('mini cache and local record order differ')
    meta = source.DATA_ROOT / 'v1.0-mini'
    poses = {p['token']: p for p in json.loads((meta/'ego_pose.json').read_text())}
    by_path = {r['filename']: r for r in json.loads((meta/'sample_data.json').read_text())
               if r['is_key_frame']}
    def lookup(path):
        return by_path[Path(path).relative_to(source.DATA_ROOT).as_posix()]
    shifts, lags, png_ids = [], [], []
    counts = torch.zeros(17, dtype=torch.long)
    depth_changes = 0
    for i, record in enumerate(records):
        lidar = lookup(record['lidar_path'])
        ref = poses[lidar['ego_pose_token']]
        for j, camera in enumerate(record['cams']):
            image = lookup(camera['img_path'])
            if image['sample_token'] != record['token'] or lidar['sample_token'] != record['token']:
                raise ValueError('Sensor and sample do not match')
            pose = relative_pose(ref, poses[image['ego_pose_token']])
            calibrated = (pose @ camera['s2e']).astype(np.float32)
            shifts.append(np.linalg.norm(calibrated[:3, 3] - camera['s2e'][:3, 3]))
            lags.append((image['timestamp'] - lidar['timestamp']) / 1e3)
            np.testing.assert_allclose(pack['s2e'][i, j].numpy(), camera['s2e'], atol=1e-6)
            if not Path(camera['seg_path']).is_file():
                raise FileNotFoundError(camera['seg_path'])
            seg = torch.from_numpy(source._load_seg_prob(camera['seg_path'])).half()
            if not torch.equal(seg, pack['segs'][i, j]):
                raise ValueError(f'PNG/cache mismatch at frame {i} view {j}')
            counts += (seg > 0).sum((1, 2))
            png_ids.append([bool((seg[c] > 0).any()) for c in (8, 9)])
            if args.align:
                h, w = image['height'], image['width']
                scale = torch.tensor([source.IMG_W/w, source.IMG_H/h])
                pack['K'][i, j, :2, 2] += (scale - 1.) * .5
                pack['s2e'][i, j] = torch.from_numpy(calibrated)
                z = source._project_lidar_depth(record['lidar_path'], record['lidar_s2e'],
                                                dict(camera, s2e=calibrated), (h, w), pixel_center=True)
                depth_changes += int((np.abs(z - pack['lidar_d'][i, j].numpy()) > .25).sum())
                pack['lidar_d'][i, j] = torch.from_numpy(z)
    if args.drop_unmapped:
        pack['segs'] = drop_unmapped(pack['segs'])
    report = dict(views=len(lags), align=args.align, drop_unmapped=args.drop_unmapped,
                  source_cells_per_id=counts.tolist(), source_views_with_8_9=np.sum(png_ids, 0).tolist(),
                  signed_camera_minus_lidar_ms_min_median_max=np.percentile(lags, [0, 50, 100]).tolist(),
                  camera_origin_shift_m_p50_p90_p99_max=np.percentile(shifts, [50, 90, 99, 100]).tolist(),
                  views_shift_above_0_4m=int((np.asarray(shifts) > .4).sum()),
                  lidar_cells_changed_over_0_25m=depth_changes if args.align else None,
                  lidar_cells_total=pack['lidar_d'].numel())
    if args.out:
        with args.out.open('xb') as f:
            torch.save(pack, f)
    with args.json.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    parser.add_argument('--align', action='store_true')
    parser.add_argument('--drop-unmapped', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--json', type=Path, required=True)
    run(parser.parse_args())
