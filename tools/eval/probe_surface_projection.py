"""CPU diagnostic for PriorOcc4D-next. No images, weights or training required.

From the repository root, with a trusted local nuScenes validation index:
  python tools/eval/probe_surface_projection.py --limit 200
  python tools/eval/probe_surface_projection.py --limit 0 --output work_dirs/projection.json

Hold measured classes and binned depths fixed. Change only the pixel direction
used to place each return. This isolates aliasing in the LiDAR ego frame, not
network mIoU, motion, calibration errors or the ability to learn these offsets.
Even the two-direction variants keep each return's own class and depth bin.
Compare semantic2 against spatial2 in mixed_3plus. With only two visible
pixels, both splits trivially reproduce the individual directions. Per-view
return rates include failed projections. Voxel recovery counts each source
voxel once per frame/subset if any of its own returns lands on it.
"""
import argparse
import json
from pathlib import Path
import pickle
import sys

import numpy as np


SHAPE = (200, 200, 16)
ORIGIN = np.array([-40., -40., -1.])
HEIGHT, WIDTH, STRIDE = 256, 704, 16
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
MODES = ('center', 'spatial2', 'semantic2', 'pixel', 'center_exact_depth', 'subcell', 'opposite')


def voxel_ids(xyz):
    ijk = np.floor((xyz - ORIGIN) / .4).astype(np.int64)
    inside = ((ijk >= 0) & (ijk < SHAPE)).all(axis=1)
    ids = np.full(len(xyz), -1, dtype=np.int64)
    ids[inside] = np.ravel_multi_index(ijk[inside].T, SHAPE)
    return ids


def rotation(quaternion):
    # nuScenes uses [w, x, y, z]. Apply poses in float64 before voxelization.
    q = np.asarray(quaternion, dtype=float)
    w, x, y, z = q / np.linalg.norm(q)
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + 2 * (w * cross + cross @ cross)


def project_view(xyz, cam, lidar_rotation, lidar_translation):
    # sensor2lidar already accounts for different camera and LiDAR timestamps.
    rot = lidar_rotation @ np.asarray(cam['sensor2lidar_rotation'])
    origin = lidar_rotation @ cam['sensor2lidar_translation'] + lidar_translation
    camera = (xyz - origin) @ rot
    depth = camera[:, 2]
    ids = np.flatnonzero((depth >= 1.) & (depth < 45.))
    scale = WIDTH / 1600.
    crop = int(900 * scale) - HEIGHT
    post = np.array([[scale, 0., 0.], [0., scale, -crop], [0., 0., 1.]])
    intrinsics = post @ cam['cam_intrinsic']
    uv = (camera[ids] @ intrinsics.T)[:, :2] / depth[ids, None]
    u, v = np.rint(uv).astype(int).T
    keep = np.flatnonzero((u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT))
    # Z-buffer before checking labels. An unknown foreground hides the background.
    order = keep[np.argsort(depth[ids[keep]], kind='stable')]
    _, first = np.unique(v[order] * WIDTH + u[order], return_index=True)
    winner = order[first]
    return ids[winner], uv[winner], depth[ids[winner]], rot @ np.linalg.inv(intrinsics), origin


def means(uv, group):
    count = np.bincount(group)
    sums = np.stack([np.bincount(group, weights=a) for a in uv.T], axis=1)
    return sums[group] / count[group, None]


def directions(uv, bins, classes):
    """Two directions per patch, comparing a spatial split to a semantic one."""
    cell = np.rint(uv).astype(int) // STRIDE
    patch = cell[:, 1] * (WIDTH // STRIDE) + cell[:, 0]
    center = cell * STRIDE + (STRIDE - 1) / 2
    # Split along the higher-variance axis at the sample mean, without labels.
    diff = uv - means(uv, patch)
    axis = means(diff ** 2, patch).argmax(axis=1)
    side = diff[np.arange(len(uv)), axis] > 0
    spatial = means(uv, 2 * patch + side)

    # Separate the majority class from the rest. No third direction even for
    # patches with 3+ labels. Use the identical spatial control for pure patches.
    counts = np.bincount(patch * 17 + classes, minlength=(patch.max() + 1) * 17)
    counts = counts.reshape(-1, 17)
    mixed = ((counts > 0).sum(1) > 1)[patch]
    mixed_3plus = mixed & (counts.sum(1)[patch] >= 3)
    majority = classes == counts.argmax(1)[patch]
    semantic = means(uv, 2 * patch + np.where(mixed, majority, side))

    # The existing near/far ordering objective cannot pair these same-bin hits.
    _, group = np.unique(patch * 88 + bins, return_inverse=True)
    group = group.reshape(-1)
    grouped = np.bincount(group * 17 + classes, minlength=(group.max() + 1) * 17)
    same_bin = ((grouped.reshape(-1, 17) > 0).sum(1) > 1)[group]
    return (center, spatial, semantic, uv, center), mixed, mixed_3plus, same_bin


def subcell_offsets(uv, bins):
    """Measured-depth control. Only cell IDs and depth counts enter placement.

    Compute on all z-buffered points before consulting the camera mask or
    class labels. Skip empty neighbours, which have no empirical distribution.
    """
    h, w = HEIGHT // STRIDE, WIDTH // STRIDE
    x, y = (np.rint(uv).astype(int) // STRIDE).T
    index = (w * y + x) * 88 + bins
    p = np.bincount(index, minlength=h*w*88).reshape(h, w, 88)
    total = p.sum(-1, keepdims=True)
    p = p / np.maximum(total, 1)
    rank = 2 * p.cumsum(-1) - p - 1
    slopes = []
    for axis in (1, 0):
        left, right = ((slice(None), slice(None, -1)), (slice(None), slice(1, None)))
        if axis == 0:
            left, right = left[::-1], right[::-1]
        valid = (total[left] > 0) & (total[right] > 0)
        delta = (rank[left] * p[right]).sum(-1) * valid[..., 0]
        slope = np.zeros((h, w))
        slope[left] += delta
        slope[right] += delta
        slopes.append(slope[y, x])
    return (STRIDE / 4) * rank[y, x, bins, None] * np.stack(slopes, axis=1)


def frame(info, root):
    scene, token = Path(info['occ_path']).parts[-2:]
    if token != info['token']:
        raise ValueError(f'Occ3D token mismatch for {info["token"]}')
    with np.load(root / 'gts' / scene / token / 'labels.npz', allow_pickle=False) as gt:
        labels, visible = gt['semantics'], gt['mask_camera']
        if labels.shape != SHAPE or visible.shape != SHAPE:
            raise ValueError(f'Expected Occ3D {SHAPE} at {token}')
        # Last entry is reserved for out-of-grid index -1.
        lookup = np.append(np.where(visible, labels, 255).astype(int).ravel(), 255)
    path = root / 'samples' / 'LIDAR_TOP' / Path(info['lidar_path']).name
    points = np.fromfile(path, dtype='<f4').reshape(-1, 5)[:, :3]
    rot = rotation(info['lidar2ego_rotation'])
    origin = np.asarray(info['lidar2ego_translation'])
    xyz = points @ rot.T + origin
    sources = voxel_ids(xyz)
    views = []
    for name in CAMERAS:
        ids, uv, depth, rays, camera = project_view(xyz, info['cams'][name], rot, origin)
        bins = np.floor((depth - 1.) / .5).astype(int)
        delta = subcell_offsets(uv, bins)
        src = sources[ids]
        valid = (lookup[src] >= 0) & (lookup[src] < 17)
        if not valid.any():
            continue
        src, uv, depth = src[valid], uv[valid], depth[valid]
        bins = bins[valid]
        pixels, mixed, mixed_3plus, same_bin = directions(uv, bins, lookup[src])
        pixels = (*pixels, pixels[0] + delta[valid], pixels[0] - delta[valid])
        quantized = 1.25 + .5 * bins
        destinations = []
        for mode, xy in zip(MODES, pixels):
            z = depth if mode == 'center_exact_depth' else quantized
            placed = np.column_stack((xy * z[:, None], z)) @ rays.T + camera
            destinations.append(voxel_ids(placed))
        views.append((src, mixed, mixed_3plus, same_bin, np.stack(destinations)))
    if not views:
        return {}
    return measure(lookup, *(np.concatenate(x, axis=-1) for x in zip(*views)))


def measure(lookup, src, mixed, mixed_3plus, same_bin, placed):
    """All modes share a denominator. Count unique measured voxels across cameras."""
    y = lookup[src]
    groups = dict(all=np.ones(len(src), bool), mixed=mixed, mixed_3plus=mixed_3plus,
                  same_bin=same_bin, mixed_3_vru=mixed_3plus & np.isin(y, [2, 6, 7]),
                  mixed_3_static=mixed_3plus & (y >= 11),
                  vru=np.isin(y, [2, 6, 7]), static=y >= 11,
                  bicycle=y == 2, motorcycle=y == 6, pedestrian=y == 7)
    result = {}
    for group, mask in groups.items():
        if not mask.any():
            continue
        source = src[mask]
        count = len(np.unique(source))
        for mode, dest in zip(MODES, placed[:, mask]):
            target = lookup[dest]
            exact = dest == source
            result[group, mode] = np.array([
                len(source), exact.sum(), (target == y[mask]).sum(),
                ((target < 17) & (target != y[mask])).sum(),
                (target == 17).sum(), (target == 255).sum(),
                count, len(np.unique(source[exact]))], dtype=np.int64)
    return result


def summarize(totals):
    groups = {}
    for (group, mode), counts in totals.items():
        n, exact, same, wrong, free, unknown, voxels, covered = map(int, counts)
        groups.setdefault(group, {})[mode] = dict(
            returns=n, exact_xyz_pct=100 * exact / n, same_class_pct=100 * same / n,
            wrong_class_pct=100 * wrong / n, free_pct=100 * free / n,
            unknown_or_outside_pct=100 * unknown / n, measured_voxels=voxels,
            recovered_voxels_pct=100 * covered / voxels)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=Path('data/nuscenes'))
    parser.add_argument('--limit', type=int, default=200, help='Evenly spaced frames, 0 for full val')
    parser.add_argument('--output', type=Path, help='Optional JSON report')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    index = args.root / 'bevdetv2-nuscenes_infos_val.pkl'
    if not index.is_file():
        parser.error(f'Missing {index}. Prepare the original validation index first.')
    with index.open('rb') as file:
        infos = sorted(pickle.load(file)['infos'], key=lambda x: x['timestamp'])
    if not infos:
        parser.error('Empty validation index')
    size = min(args.limit or len(infos), len(infos))
    selection = np.linspace(0, len(infos) - 1, size, dtype=int)
    totals = {}
    empty = 0
    for i, idx in enumerate(selection, 1):
        data = frame(infos[idx], args.root)
        empty += int(not data)
        for key, value in data.items():
            totals[key] = totals.get(key, 0) + value
        if i % 100 == 0:
            print(f'{i}/{size} frames', file=sys.stderr, flush=True)
    if not totals:
        parser.error('No valid visible returns. Check poses, masks and paths.')
    groups = summarize(totals)
    print(f'Projection diagnostic only (not mIoU). Frames {size}, empty {empty}.')
    print('Unique measured voxels recovered (%). Deltas in pp: semantic2-spatial2, subcell-center.')
    print(f'{"subset":14} {"voxels":>8} ' + ' '.join(f'{m:>10}' for m in MODES) + '   class  subcell')
    for key, modes in groups.items():
        rates = [modes[m]['recovered_voxels_pct'] for m in MODES]
        print(f'{key:14} {modes["center"]["measured_voxels"]:8} ' +
              ' '.join(f'{x:10.2f}' for x in rates) +
              f' {rates[2] - rates[1]:+7.2f} {rates[5] - rates[0]:+7.2f}')
    if args.output:
        report = dict(index=str(index), frames=size, empty_frames=empty,
                      tokens=[infos[i]['token'] for i in selection], groups=groups)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
