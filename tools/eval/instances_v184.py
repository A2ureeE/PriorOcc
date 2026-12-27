"""Post-score masks for four visible quadrants on one unique vehicle box.

No track identifier, box feature or visibility mask may enter a predictor.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from tools.eval import capture_v184 as capture, support_v163 as boxes


SOURCE = Path('experiment_reports/v163/manifest.json')


def unique_track(coords, pose, candidates):
    """Require a common unique box for all 4 centers and >= 2 distinct voxels."""
    if coords.ndim != 3 or coords.shape[1:] != (4, 3):
        raise ValueError('Expected TL, BL, TR, BR voxel coordinates')
    if not len(coords) or not candidates:
        return np.full(len(coords), -1, np.int64)
    world = boxes.geometry.world_centres(coords.reshape(-1, 3), pose)
    inside = np.stack([boxes.geometry.inside(world, v) for v in candidates.values()], -1)
    assignments = inside.argmax(1).reshape(-1, 4)
    good = (inside.sum(1) == 1).reshape(-1, 4).all(1)
    good &= (assignments == assignments[:, :1]).all(1)
    good &= (coords != coords[:, :1]).any((1, 2))
    return np.where(good, assignments[:, 0], -1)


def project(points, pixels, depths):
    """Reconstruct the exact projected voxel centers used in the original GT."""
    if depths.shape != (len(pixels), 4):
        raise ValueError('Expected four projected depths')
    cam = pixels//704
    y = (pixels % 704)//44
    x = pixels % 44
    center = points[:, :, 0, 0]
    dx = .25*(points[:, :, 0, 1]-center)
    dy = .25*(points[:, :, 1, 0]-center)
    shifted = []
    for j, offset in enumerate((-dx-dy, -dx+dy, dx-dy, dx+dy)):
        d = depths[:, j]
        shifted.append(points[cam, d, y, x]+offset[cam, d])
    actual = torch.stack(shifted, 1)
    values = []
    for i, key in enumerate('xyz'):
        begin, _, step = capture.GRID[key]
        values.append(((actual[..., i]-begin)/step).floor().long())
    return torch.stack(values, -1).numpy()


@torch.inference_mode()
def masks(cache, frames):
    ref = json.loads(SOURCE.read_text())
    for file, expected in ref['sources'].items():
        if boxes.digest(Path(file)) != expected:
            raise ValueError('Changed geometric source '+file)
    p = capture.p
    values = p.bench.input_cache(p.ar.BASE, mmap=True)
    paths, poses, intrin = (values[k] for k in ('gt_paths', 's2e', 'K'))
    del values
    if any(i not in ref['training'] for ids in frames.values() for i in ids):
        raise ValueError('Vehicle diagnostics must be train only')
    tokens = {i: Path(paths[i]).parent.name for ids in frames.values() for i in ids}
    root = Path(paths[next(iter(tokens))]).parents[3]/'v1.0-mini'
    mats, instances, _ = boxes.index(root, set(tokens.values()))
    result, summary = {}, []
    for scene, ids in frames.items():
        with np.load(cache/(scene+'.npz'), allow_pickle=False) as archive:
            if archive['ids'].tolist() != ids:
                raise ValueError('Unexpected scene order')
            classes, depths = archive['hc'], archive['hd']
        tracks = {k: Counter() for k in boxes.CLASSES}
        counts = {k: Counter() for k in boxes.CLASSES}
        for row, i in enumerate(ids):
            token, file = tokens[i], Path(paths[i])
            if file.parent.parent.name != scene or boxes.digest(file) != ref['labels'][token]:
                raise ValueError('Different scene or training label source')
            with np.load(file, allow_pickle=False) as gt:
                label, mask = gt['semantics'], gt['mask_camera'].astype(bool)
            pts = p.ar.adapter.frustum(poses[i:i+1], intrin[i:i+1], 'cpu')
            known = np.zeros(4224, bool)
            for category in boxes.CLASSES:
                ids_c = np.flatnonzero((classes[row] == category).all(1))
                count = counts[category]
                count['all_four'] += len(ids_c)
                if not len(ids_c):
                    continue
                depth = torch.from_numpy(depths[row, ids_c]).long()
                coords = project(pts, torch.from_numpy(ids_c), depth)
                key = tuple(coords.transpose(2, 0, 1))
                if ((coords < 0).any() or (coords >= label.shape).any()
                        or not mask[key].all() or not (label[key] == category).all()):
                    raise ValueError('Different voxel from the captured visible first hit')
                candidates = instances[token, category]
                found = unique_track(coords, mats[token], candidates)
                names = list(candidates)
                tracks[category].update(names[j] for j in found if j >= 0)
                selected = ids_c[found >= 0]
                known[selected] = True
                count['same_vehicle'] += len(selected)
                count['same_vehicle_depth'] += int((np.ptp(depths[row, selected], axis=1) > 0).sum())
            result[i] = known
        for category, label in boxes.CLASSES.items():
            ctr, obs = counts[category], tracks[category]
            if ctr['same_vehicle'] != sum(obs.values()):
                raise ValueError('Track count drift')
            summary.append(dict(scene=scene, category=label, all_four=ctr['all_four'],
                                same_vehicle=ctr['same_vehicle'],
                                same_vehicle_depth=ctr['same_vehicle_depth'],
                                tracks=len(obs), top=max(obs.values(), default=0)))
    return result, summary
