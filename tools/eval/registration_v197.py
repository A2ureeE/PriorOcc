"""Verify camera and depth registration from the raw nuScenes JSONs, independent of the runtime math."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as PIL_VERSION
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import windows_v173 as windows, provenance_v167
from tools.eval.export_rgb_windows import digest

CAMERAS = windows.CAMERAS
SENSORS = (*CAMERAS, 'LIDAR_TOP')
MODES = ('full', 'bottom')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pose(row):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(row['rotation'], -1)).as_matrix()
    t[:3, 3] = row['translation']
    return t


def transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def by_id(path):
    data = json.loads(path.read_text())
    rows = {r['token']: r for r in data}
    require(len(rows) == len(data), 'Repeated key in '+str(path.name))
    return rows


class Raw:
    """Reconstruct sensor identities from sensor tokens, not folder inference."""
    def __init__(self, root, ds):
        self.root = root
        self.meta = root/'v1.0-mini'
        sensor = by_id(self.meta/'sensor.json')
        self.calib = by_id(self.meta/'calibrated_sensor.json')
        self.poses = by_id(self.meta/'ego_pose.json')
        self.samples = by_id(self.meta/'sample.json')
        self.keys = {row['token']: {} for row in ds.infos}
        for r in json.loads((self.meta/'sample_data.json').read_text()):
            t = r['sample_token']
            if t not in self.keys or not r['is_key_frame']:
                continue
            channel = sensor[self.calib[r['calibrated_sensor_token']]['sensor_token']]['channel']
            if channel in SENSORS:
                require(channel not in self.keys[t], 'Repeated camera sample')
                self.keys[t][channel] = r
        require(all(set(k) == set(SENSORS) for k in self.keys.values()), 'Missing camera or LiDAR')

    def frame(self, token):
        shots = [self.keys[token][k] for k in SENSORS]
        cs = [self.calib[s['calibrated_sensor_token']] for s in shots]
        e = [self.poses[s['ego_pose_token']] for s in shots]
        stamp = np.array([s['timestamp'] for s in shots], dtype=np.int64)
        pose_stamp = np.array([row['timestamp'] for row in e], dtype=np.int64)
        world = np.stack(list(map(pose, e)))
        calibration = np.stack(list(map(pose, cs)))
        lidar_ego_from_camera = np.linalg.inv(world[-1]) @ world[:6] @ calibration[:6]
        return dict(paths=[str(self.root/s['filename']) for s in shots], time=stamp, pose_time=pose_stamp,
                    K=np.array([c['camera_intrinsic'] for c in cs[:6]]),
                    hw=np.array([(r['height'], r['width']) for r in shots[:6]]),
                    s2e=lidar_ego_from_camera, static=calibration[:6], lidar_s2e=calibration[-1],
                    world=world)


def intrinsics(raw_k, mode):
    """Preserve v175's pixel-center convention while changing only the vertical image map."""
    require(mode in MODES, 'Unknown camera raster')
    sx, sy, crop = 704/1600, 256/900, 0
    if mode == 'bottom':
        sy, crop = 396/900, 140
    A = np.array([[sx, 0., (sx-1)*.5], [0., sy, (sy-1)*.5-crop], [0., 0., 1.]])
    return A @ raw_k


def lidar(raw):
    scan = np.fromfile(raw['paths'][-1], dtype='<f4')
    require(scan.size and not scan.size % 5 and np.isfinite(scan).all(), 'Bad point cloud')
    return transform(raw['lidar_s2e'], scan.reshape(-1, 5)[:, :3])


def nearest_depth(ego, poses, k):
    """Reference using FP64 K and rigid transforms. Resolve occlusion by sorting nearest Z first."""
    output = np.zeros((6, 16, 44), np.float64)
    for zmap, pose_m, intr in zip(output, poses, k):
        xyz = transform(np.linalg.inv(pose_m), ego)
        xyz = xyz[(xyz[:, 2] >= 1) & (xyz[:, 2] < 45)]
        pix = xyz @ intr.T
        uv = np.floor((pix[:, :2]/pix[:, 2:] + .5)/16).astype(np.int64)
        x, y = uv.T
        keep = (0 <= x) & (x < 44) & (0 <= y) & (y < 16)
        hit, z = (y*44+x)[keep], xyz[keep, 2]
        order = np.argsort(z)
        cells, first = np.unique(hit[order], return_index=True)
        zmap.ravel()[cells] = z[order[first]]
    return output


def bins(x):
    return np.where(x > 0., np.floor((x-1)*2), -1).astype(np.int32)


def support(points, gt, mask):
    """Occupancy agreement on the current camera mask. Count points, not distinct voxels."""
    ijk = np.floor((points+np.array([40., 40., 1.]))/.4).astype(np.int64)
    valid = ((ijk >= 0) & (ijk < np.asarray(gt.shape))).all(-1)
    index = tuple(ijk[valid].T)
    visible = mask[index]
    return Counter(visible=int(visible.sum()), occupied=int(((gt[index] < 17) & visible).sum()))


def stats(values):
    x = np.asarray(values, dtype=float)
    return dict(min=float(x.min()), p50=float(np.median(x)), p95=float(np.percentile(x, 95)),
                max=float(x.max()), n=x.size, positive=int((x > 0).sum()))


def verify_source(checkpoint):
    original = json.loads(Path('experiment_reports/v167_inventory/inventory.json').read_text())['pretrain']
    export = Path('work_dirs/student_backbone.npz')
    require(digest(checkpoint) == original['sha256'] and digest(export) == original['export'],
            'Checkpoint changed')
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    state = ck['state_dict']
    matched = provenance_v167.compare_export(state, export)
    return dict(checkpoint=original['sha256'], export=original['export'], verified=matched,
                keys=sorted(ck), epoch=int(ck['epoch']), updates=int(ck['updates']),
                occ_head={k: list(w.shape) for k, w in state.items() if k.startswith('occ_head.')},
                depth_shape=list(state['img_view_transformer.depth_net.weight'].shape))


def verify_images(ds, index):
    from mmcv import __version__ as mmcv_version
    from mmcv.image.photometric import imnormalize
    import cv2
    cv2.setNumThreads(1)
    meta = ds.geometry(index)
    images = windows.window['load_rgb'](meta)[1]
    normalized = windows.adapter['normalize_views'](torch.from_numpy(images[None]), 'cpu').numpy()
    mean = np.array([123.675, 116.28, 103.53], np.float32)
    std = np.array([58.395, 57.12, 57.375], np.float32)
    mismatch, orig_error, rgb_error = [], [], []
    for i, path in enumerate(meta['paths'][1]):
        with Image.open(path) as im:
            require(im.mode == 'RGB' and im.size == (1600, 900), 'Expected RGB JPEG')
            expected = np.array(im.resize((704, 256), Image.BILINEAR))
            require(np.array_equal(images[i], expected), 'Unexpected student interpolation')
            rgb_error.append(float(np.abs(normalized[i].transpose(1, 2, 0)-(expected-mean)/std).max()))
            bottom = np.array(im.resize((704, 396)).crop((0, 140, 704, 396)))
            mismatch.append(int(np.count_nonzero(bottom != np.array(
                im.resize((704, 396), Image.BICUBIC).crop((0, 140, 704, 396))))))
            mm = imnormalize(bottom, mean, std, True)
            orig_error.append(float(np.abs(mm-(bottom[..., ::-1]-mean)/std).max()))
    return dict(mmcv=mmcv_version, pillow=PIL_VERSION, jpeg_count=6,
                default_vs_bicubic_changed=sum(mismatch), normalized_bgr_max_error=max(orig_error),
                normalized_rgb_max_error=max(rgb_error))



def registration(root, checkpoint):
    windows.worker_init(0)
    source = verify_source(checkpoint)
    ds, _ = windows.build_datasets(root, 'v1.0-mini', check_files=False)
    raw = Raw(root, ds)
    image = {scene: verify_images(ds, ds.scenes.index(scene)) for scene in ds.ordered_scenes}
    times, metrics = defaultdict(list), defaultdict(list)
    for i, row in enumerate(ds.infos):
        token = row['token']
        r = raw.frame(token)
        require(tuple(r['paths'][:6]) == tuple(ds._images[i]) and r['paths'][6] == ds._lidar[i]
                and (r['hw'] == (900, 1600)).all() and r['time'][6] == row['lidar_timestamp']
                and raw.samples[token]['timestamp'] == row['timestamp'], 'Sensor identity mismatch')
        for name, evaluated, expected in (
                ('raw_K', ds._raw_k[i], r['K']), ('full_K', ds._k[i], intrinsics(r['K'], 'full')),
                ('s2e', ds._s2e[i], r['s2e']), ('lidar_pose', ds._lidar_pose[i], r['lidar_s2e'])):
            metrics[name].append(float(np.max(np.abs(evaluated-expected))))
        for c, channel in enumerate(CAMERAS):
            times[channel].append(int(r['time'][c]-r['time'][6]))
        metrics['sample_minus_lidar_us'].append(int(row['timestamp']-r['time'][6]))
        metrics['max_abs_pose_minus_sensor_us'].append(int(np.abs(r['pose_time']-r['time']).max()))
        metrics['reference_displacement_m'].append(float(np.linalg.norm(
            r['world'][0, :3, 3]-r['world'][6, :3, 3])))
        if row['prev']:
            last = raw.frame(row['prev'])
            expected = np.linalg.inv(r['world'][6]) @ last['world'][6]
            metrics['prev2cur'].append(float(np.abs(expected-ds._motion[i, 1]).max()))
            gap = (r['time'][6]-last['time'][6])*1.e-6
            metrics['abs_gap_error_s'].append(float(abs(gap-ds._gaps[i, 1])))
    counts = Counter()
    agreement = defaultdict(Counter)
    for i, t in enumerate(ds.indices):
        token = ds.tokens[i]
        r = raw.frame(token)
        points = lidar(r)
        k = intrinsics(r['K'], 'full')
        reference = nearest_depth(points, r['s2e'], k)
        observed = ds.frame(token, r['paths'][6], ds._k[t], ds._s2e[t]).numpy()
        static = nearest_depth(points, r['static'], k)
        common = (reference > 0) & (observed > 0)
        difference = np.abs(reference-observed)
        counts.update(rays=reference.size, lidar_points=len(points), supervised=int((observed > 0).sum()),
                      independently_supervised=int((reference > 0).sum()),
                      mask_changed=int(((reference > 0) != (observed > 0)).sum()),
                      depth_gt_1mm=int((common & (difference > .001)).sum()),
                      bin_changed=int((bins(reference) != bins(observed)).sum()),
                      ignoring_clock_bin_changed=int((bins(reference) != bins(static)).sum()))
        metrics['max_abs_z_error_m'].append(float(difference[common].max()))
        gt, visible = ds.targets(i)
        agreement['lidar_time_ego'].update(support(points, gt, visible))
        agreement['first_camera_time_ego'].update(support(
            transform(np.linalg.inv(r['world'][0]) @ r['world'][6], points), gt, visible))
        agreement['raw_sensor_axes'].update(support(transform(np.linalg.inv(r['lidar_s2e']), points),
                                                     gt, visible))
    return dict(version='v197', train_id=ds.identity, all_training_frames=len(ds.infos),
                train_anchors=len(ds), source=source, image_checks=image,
                camera_minus_lidar_us={k: stats(rows) for k, rows in times.items()},
                measures={k: stats(rows) for k, rows in metrics.items()}, depth=dict(counts),
                point_alignment={k: dict(v) for k, v in agreement.items()},
                sha256=digest(Path(__file__)))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    require(not args.out.exists(), 'Expected fresh report path')
    result = registration(args.root.resolve(), args.checkpoint)
    print(result['depth'], result['point_alignment'])
    with args.out.open('x') as out:
        json.dump(result, out, indent=2, sort_keys=True, allow_nan=False)
        out.write('\n')
