"""Train-only v10.6 hard-label alignment controls, in camera pixels.

One trial is one visible first-hit quadrant. Probe the teacher at (u+dx,v+dy)
in the resized 704x256 image. All shifts share the same interior hits, with
no wrap. Temporal controls require both neighbours in the same scene. View
offsets cycle the six camera slots, never the pixels. Compare unconditioned
matching-class mass separately from moving-group mass conditional on a
non-ignored teacher. Boxes and nearest per-cell LiDAR depth are diagnostics,
not pixel-level truth. No teacher forward, learning or development labels.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import city_supervision as city, eval_real_nuscenes_v7 as b
from tools.eval import eval_real_nuscenes_mini as src
from tools.eval.audit_pair_boundaries import samples
from tools.eval.audit_path_motion import box_index
from tools.eval.bench_local_segformer import LEGACY
from tools.eval.prepare_city_teacher import pixel_map

CAMERAS = src.CAM_ORDER
CLASSES = {7: 'pedestrian', 4: 'car'}


def pose(row):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(row['rotation'], -1)).as_matrix()
    t[:3, 3] = row['translation']
    return t


def camera_matrices(calibration, capture, reference, wh):
    """Rebuild from raw nuScenes metadata in FP64, independent of cache code."""
    relative = np.linalg.solve(pose(reference), pose(capture) @ pose(calibration))
    sx, sy = 704/wh[0], 256/wh[1]
    resize = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    return resize @ calibration['camera_intrinsic'], relative


def geometry(pack, train, records):
    root = src.DATA_ROOT / 'v1.0-mini'
    def table(name):
        return {r['token']: r for r in json.loads((root / (name + '.json')).read_text())}
    sensors, cal = table('sensor'), table('calibrated_sensor')
    poses = table('ego_pose')
    paths = {item['filename']: item for item in table('sample_data').values() if item['is_key_frame']}
    def lookup(path, token, channel):
        r = paths[Path(path).relative_to(src.DATA_ROOT).as_posix()]
        info = cal[r['calibrated_sensor_token']]
        p = poses[r['ego_pose_token']]
        if (r['sample_token'] != token or sensors[info['sensor_token']]['channel'] != channel
                or p['timestamp'] != r['timestamp']):
            raise ValueError('Wrong camera, timestamp or sample')
        return r, info, p
    for i in train:
        rec = records[i]
        if rec['gt_path'] != pack['gt_paths'][i] or rec['scene'] != pack['scenes'][i]:
            raise ValueError('Bad sample order')
        token = rec['token']
        lidar, _, ref = lookup(rec['lidar_path'], token, 'LIDAR_TOP')
        rows = []
        for j, cam in enumerate(rec['cams']):
            row, info, capture = lookup(cam['img_path'], token, CAMERAS[j])
            with Image.open(cam['img_path']) as image:
                if image.size != (row['width'], row['height']) or image.size != (1600, 900):
                    raise ValueError('Unexpected camera resolution')
                k, t = camera_matrices(info, capture, ref, image.size)
            lag = (row['timestamp'] - lidar['timestamp']) / 1e3
            rows.append((k, t, lag))
        k, t, lag = (np.stack(fields) for fields in zip(*rows))
        dk = np.abs(k - pack['K'][i].numpy()).max((1, 2))
        dt = np.abs(t - pack['s2e'][i].numpy()).max((1, 2))
        if dk.max() > 1.e-4 or dt.max() > 1.e-6:
            raise ValueError('Camera geometry differs from independent calibration')
        yield i, k, t, pose(ref), np.stack([lag, dk, dt], 1)


def check_resize(original_wh=(1600, 900), raw_hw=(128, 128)):
    """Check actual coordinate map against two uint8 index images."""
    grid = pixel_map(raw_hw, original_wh).numpy().reshape(256, 704)
    y, x = np.indices(raw_hw, dtype=np.uint8)
    def resize(a):
        up = cv2.resize(a, original_wh, interpolation=cv2.INTER_NEAREST)
        return np.array(Image.fromarray(up).resize((704, 256), Image.NEAREST), dtype=int)
    np.testing.assert_array_equal(grid, resize(y)*raw_hw[1] + resize(x))


def png_distance(path, hard):
    """Raw legacy PNG vs remapped hard counts in each 8x8 subcell, including sky."""
    with Image.open(path) as im:
        if im.mode != 'L' or im.size != (1600, 900):
            raise ValueError('Unexpected legacy PNG')
        lbl = np.asarray(im.resize((704, 256), Image.NEAREST))
    blocks = lbl.reshape(32, 8, 88, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    ids = np.minimum(blocks, 17) + 18*np.arange(len(blocks))[:, None]
    counts = np.bincount(ids.ravel(), minlength=18*len(blocks)).reshape(32, 88, 18)
    teacher = np.zeros_like(counts)
    for raw_id, old in enumerate(LEGACY):
        teacher[..., min(17, int(old))] += hard[raw_id].numpy()
    return abs(teacher-counts).sum() / (2*lbl.size)


def reprojection(xyz, view, k, t, target):
    """Residual for the actual sampled point, not the quantized voxel centre."""
    ray = np.einsum('nji,nj->ni', t[view, :3, :3], xyz-t[view, :3, 3])
    uvw = np.einsum('nij,nj->ni', k[view], ray)
    if (uvw[:, 2] <= 0).any():
        raise ValueError('Behind-camera point')
    return abs(uvw[:, :2]/uvw[:, 2:]-target).max(1)


def associated(points, labels, boxes):
    hit = np.zeros(len(points), dtype=bool)
    for cls in CLASSES:
        use = labels == cls
        subset = points[use]
        found = np.zeros(len(subset), dtype=bool)
        for box in boxes.values():
            if box['class_id'] != cls:
                continue
            rot = Rotation.from_quat(np.roll(box['rotation'], -1)).as_matrix()
            delta = (subset-box['translation']) @ rot
            found |= (abs(delta) <= np.array(box['size'])[[1, 0, 2]]/2).all(1)
        hit[use] = found
    return hit


def box_offsets(points, ego, boxes):
    """Count containment at the nominal centre, small shifts and expanded boxes.

    A centre is counted once even if it belongs to overlapping instances.
    Expanded boxes use a per-axis margin in each box's local coordinates.
    All centres include every camera-visible GT voxel of the given class.
    """
    delta = np.concatenate((np.zeros((1, 3)), np.eye(3)*.4, -np.eye(3)*.4))
    supported = np.zeros((len(points), len(delta)+2), dtype=bool)
    world = points @ ego[:3, :3].T + ego[:3, 3]
    for box in boxes:
        rot = Rotation.from_quat(np.roll(box['rotation'], -1)).as_matrix()
        local = (world - box['translation']) @ rot
        half = np.array(box['size'])[[1, 0, 2]]/2
        near = (abs(local) <= half+.401).all(1)
        if not near.any():
            continue
        residual = abs(local[near, None] + (delta @ ego[:3, :3].T @ rot)[None]) - half
        dist = residual.max(2)
        supported[near, :len(delta)] |= dist <= 0
        supported[near, -2:] |= dist[:, :1] <= [.2, .4]
    return np.r_[len(points), supported.sum(0)]


def endpoint_offsets(xyz, labels, cls):
    """Query Occ3D one voxel either side of an independently measured point.

    Positive z here samples GT above the physical point, the opposite sign
    of shifting the entire labelled cloud upward in box_offsets.
    """
    indices = np.floor((xyz-[-40., -40., -1.])/.4).astype(int)
    interior = ((indices >= 1) & (indices < np.array(labels.shape)-1)).all(1)
    indices = indices[interior]
    offsets = np.concatenate((np.zeros((1, 3), int), np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    coords = indices[:, None, :] + offsets
    assigned = labels[tuple(coords.transpose(2, 0, 1))]
    valid = (assigned < 17) if cls is None else (assigned == cls)
    return np.r_[len(indices), valid.sum(0)]


def check_lidar():
    """Check actual LiDAR endpoints independent of teacher, rays and RGB masks."""
    torch.set_num_threads(1)
    records = src.build_index()
    train, _ = b.scene_split([rec['scene'] for rec in records], 5)
    root = src.DATA_ROOT/'v1.0-mini'
    tokens = {records[i]['token'] for i in train}
    _, boxes = box_index(root, tokens)
    poses = {r['token']: pose(r) for r in json.loads((root/'ego_pose.json').read_text())}
    ego = {r['sample_token']: poses[r['ego_pose_token']] for r in
           json.loads((root/'sample_data.json').read_text()) if r['is_key_frame']
           and 'LIDAR_TOP' in r['filename'] and r['sample_token'] in tokens}
    totals = defaultdict(int)
    for i in train:
        rec = records[i]
        token = rec['token']
        t = rec['lidar_s2e'].astype(float)
        lidar = np.fromfile(rec['lidar_path'], dtype=np.float32).reshape(-1, 5)[:, :3]
        xyz = lidar @ t[:3, :3].T + t[:3, 3]
        with np.load(rec['gt_path'], allow_pickle=False) as data:
            labels = data['semantics']
        totals['occupied'] += endpoint_offsets(xyz, labels, None)
        world = xyz @ ego[token][:3, :3].T + ego[token][:3, 3]
        for cls, category in CLASSES.items():
            keep = np.zeros(len(xyz), bool)
            for box in boxes[token].values():
                if box['class_id'] != cls:
                    continue
                rot = Rotation.from_quat(np.roll(box['rotation'], -1)).as_matrix()
                dist = world - box['translation']
                half = np.array(box['size'])[[1, 0, 2]]/2
                candidate = (abs(dist) <= abs(rot) @ half).all(1)
                keep[candidate] |= (abs(dist[candidate] @ rot) <= half).all(1)
            totals[category] += endpoint_offsets(xyz[keep], labels, cls)
    print('LiDAR endpoints: total, aligned, GT queried at +x,+y,+z,-x,-y,-z by .4m')
    for name, counts in totals.items():
        print(name, counts, np.round(100*counts[1:]/counts[0], 3))


def check_voxels():
    """A separate, optional control without ray, image or teacher weighting."""
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    train, _ = b.scene_split(pack['scenes'], 5)
    files = [Path(pack['gt_paths'][i]) for i in train]
    tokens = {path.parent.name for path in files}
    meta = src.DATA_ROOT/'v1.0-mini'
    _, boxes = box_index(meta, tokens)
    poses = {r['token']: pose(r) for r in json.loads((meta/'ego_pose.json').read_text())}
    ego = {r['sample_token']: poses[r['ego_pose_token']] for r in
           json.loads((meta/'sample_data.json').read_text()) if r['is_key_frame']
           and 'LIDAR_TOP' in r['filename'] and r['sample_token'] in tokens}
    totals = defaultdict(int)
    for path in files:
        token = path.parent.name
        with np.load(path, allow_pickle=False) as data:
            gt, mask = data['semantics'], data['mask_camera'].astype(bool)
        for cls, category in CLASSES.items():
            centres = (np.argwhere(mask & (gt == cls))+.5)*.4 + [-40., -40., -1.]
            items = [v for v in boxes[token].values() if v['class_id']==cls]
            totals[category] += box_offsets(centres, ego[token], items)
    print('Independent visible voxels: total, aligned, +x,+y,+z,-x,-y,-z by .4m, box margins .2 and .4m')
    for name, counts in totals.items():
        print(name, counts, np.round(100*counts[1:]/counts[0], 3))


def hits(pack, i, k, t, ego, boxes):
    with np.load(pack['gt_paths'][i], allow_pickle=False) as data:
        gt = torch.from_numpy(data['semantics'])
        mask = torch.from_numpy(data['mask_camera'].astype(bool))
    points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
    d, c = b.surface.quadrant_hits(points, gt, mask, b.GRID_CFG)
    q, pix = torch.where((c == 7) | (c == 4))
    depth, label = d[q, pix], c[q, pix].numpy()
    xyz, ijk, cls, vis = samples(points, q, pix, depth, gt, mask, b.GRID_CFG)
    if not vis.all() or not np.array_equal(cls.numpy(), label):
        raise ValueError('Hit label mismatch')
    xyz = xyz.numpy()
    view = pix.numpy() // (16*44)
    x = pix.numpy() % 44*2 + q.numpy()//2
    y = pix.numpy() // 44 % 16*2 + q.numpy()%2
    err = reprojection(xyz, view, k, t, np.stack([x, y], 1)*8 + 3.5)
    if err.max(initial=0.) > .005:
        raise ValueError('Ray reprojects to the wrong pixel')
    voxel = (ijk.numpy()+.5)*.4 + [-40., -40., -1.]
    def global_xyz(a):
        return a @ ego[:3, :3].T + ego[:3, 3]
    inside = associated(global_xyz(xyz), label, boxes)
    centre = associated(global_xyz(voxel), label, boxes)
    lidar = pack['lidar_d'][i].flatten()[pix].numpy()
    z = b.D_MIN + (depth.numpy()+.5)*b.D_STEP
    support = np.where(lidar <= 0, 0, np.where(abs(lidar-z) <= 1., 1, 2))
    return dict(view=view, x=x, y=y, label=label, error=err, inside=inside, centre=centre, lidar=support)


def maps(hard):
    """Keep integer counts so a 50/50 tie never depends on rounding."""
    if (hard.sum(1) != 64).any():
        raise ValueError('Unexpected teacher mass')
    fields = [hard[:, ids].int().sum(1) for ids in (city.CITY_MOVABLE, city.CITY_STATIC, (11,12), (13,))]
    fine = torch.stack(fields, -1).short().numpy()
    coarse = fine.reshape(6,16,2,44,2,4).sum((2,4), dtype=np.int16)
    return {8: fine, 16: coarse}


def scores(values, cls, pixels):
    fg, bg, ped, car = values.T
    valid = fg+bg > 0
    matching = ped if cls == 7 else car
    return np.array([len(valid), valid.sum(), (fg < bg).sum(), (fg > bg).sum(),
                     (fg/(fg+bg).clip(min=1)).sum(), matching.sum()/pixels,
                     (matching > pixels/2).sum()])


def controls(z, stride, temporal):
    """All shifts are relative to the same image location. Positive y is down."""
    x, y = z['x']*8//stride, z['y']*8//stride
    interior = (x>=2) & (x<704//stride-2) & (y>=2) & (y<256//stride-2)
    for name, take in [('all', np.ones(len(x), bool)), ('inside_box', z['inside']),
                       ('outside_box', ~z['inside']), ('voxel_centre_inside', z['centre']),
                       ('voxel_centre_outside', ~z['centre']), ('lidar_near', z['lidar']==1),
                       ('lidar_disagree', z['lidar']==2), ('no_lidar', z['lidar']==0)]:
        yield name, take, 0, 0, 0, 0
    for dx in range(-2, 3):
        for dy in range(-2, 3):
            yield 'interior', interior, dx, dy, 0, 0
    for v in range(6):
        yield 'camera', np.ones(len(x), bool), 0, 0, v, 0
    for f in (-1, 0, 1):
        yield 'temporal', temporal, 0, 0, 0, f


def rows(z, fields, stats, png):
    for cls, category in CLASSES.items():
        for j, camera in enumerate(['all', *CAMERAS]):
            take = z['label'] == cls
            if j:
                take &= z['view'] == j-1
            if not take.any():
                continue
            sub = {k: v[take] for k, v in z.items()}
            lag, dk, dt = (stats[:, j-1] if j else stats.reshape(-1, 3)).T
            dist = png[:, j-1] if j else png.ravel()
            metadata = dict(views=len(lag), median_lag_ms=np.median(lag), min_lag_ms=lag.min(),
                            max_lag_ms=lag.max(), k_error_max=dk.max(), pose_error_max=dt.max(),
                            ray_error_px_max=sub['error'].max(), png_views=dist.size,
                            png_8px_histogram_tv_pct=100*dist.mean())
            for stride, tensor in fields.items():
                u, v = sub['x']*8//stride, sub['y']*8//stride
                for key, use, dx, dy, dv, df in controls(sub, stride, sub['temporal']):
                    if not use.any():
                        continue
                    data = tensor[sub['frame'][use]+df, (sub['view'][use]+dv)%6, v[use]+dy, u[use]+dx]
                    n, a, bg, fg, prob, same, majority = scores(data, cls, stride**2)
                    def pct(x, total):
                        return round(100*x/total, 6) if total else None
                    yield dict(category=category, camera=camera, stride=stride, subset=key,
                               dx_px=dx*stride, dy_px=dy*stride, camera_offset=dv, frame_offset=df,
                               hits=int(n), valid=int(a), bg_pct=pct(bg,a), fg_pct=pct(fg,a),
                               movable_pct=pct(prob,a), matched_mass_pct=pct(same,n),
                               matched_majority_pct=pct(majority,n),
                               **{k: val if key == 'all' and stride == 16 else None for k, val in metadata.items()})


@torch.inference_mode()
def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check_resize()
    pack = b.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    train, dev = b.scene_split(pack['scenes'], 5)
    if len(train)!=242 or set(train) & set(dev):
        raise ValueError('Unexpected fold')
    targets, _ = city.load(Path('work_dirs/v106_teacher.pt'), train, pack['gt_paths'])
    records = src.build_index()
    _, boxes = box_index(src.DATA_ROOT/'v1.0-mini', {records[i]['token'] for i in train})
    scenes = [records[i]['scene'] for i in train]
    checks = {scenes.index(s) for s in set(scenes)}
    fields, obs = defaultdict(list), defaultdict(list)
    metadata, distances = [], []
    for j, (i, k, t, ego, meta) in enumerate(geometry(pack, train, records)):
        z = hits(pack, i, k, t, ego, boxes[records[i]['token']])
        temporal = 0 < j < len(train)-1 and scenes[j-1] == scenes[j] == scenes[j+1]
        z.update(frame=np.full(len(z['x']), j), temporal=np.full(len(z['x']), temporal))
        for key, values in z.items():
            obs[key].append(values)
        hard = targets[i][0]
        for stride, data in maps(hard).items():
            fields[stride].append(data)
        if j in checks:
            distances.append([png_distance(cam['seg_path'], hard[a])
                              for a, cam in enumerate(records[i]['cams'])])
        metadata.append(meta)
    data = list(rows({k: np.concatenate(v) for k,v in obs.items()},
                     {k: np.stack(v) for k,v in fields.items()}, np.stack(metadata), np.stack(distances)))
    with out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    for row in data:
        if row['camera']=='all' and row['stride']==16 and row['subset']=='all':
            print(row)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v106_alignment.csv'))
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--check-voxels', action='store_true', help='Only print the independent box-offset control')
    mode.add_argument('--check-lidar', action='store_true', help='Only print the independent LiDAR control')
    args = cli.parse_args()
    if args.check_voxels:
        check_voxels()
    elif args.check_lidar:
        check_lidar()
    else:
        run(args.out)
