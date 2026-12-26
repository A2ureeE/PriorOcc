"""Audit repeated track support and coverage for the v140 moving subsets.

No predicted labels are inferred from annotation. Raw tracks are used only
to reconstruct the denominators of the already reported motion diagnostics.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v144 as audit
from tools.eval.provenance_v144 import pose, read_json, require, cpu


ORIGIN = np.array([-40., -40., -1.])
SPACING = .4


def track_index(meta, by_token):
    def table(name):
        return read_json(meta/(name+'.json'))
    category = {r['token']: r['name'] for r in table('category')}
    instance = {r['token']: category[r['category_token']] for r in table('instance')}
    moving = {r['token'] for r in table('attribute')
              if r['name'] in ('vehicle.moving', 'pedestrian.moving')}
    poses = {r['token']: pose(r) for r in table('ego_pose')}
    lidar = {by_token[r['sample_token']]: poses[r['ego_pose_token']] for r in table('sample_data')
             if r['sample_token'] in by_token and r['is_key_frame'] and
             Path(r['filename']).parent.name == 'LIDAR_TOP'}
    boxes = defaultdict(dict)
    for r in table('sample_annotation'):
        if r['sample_token'] not in by_token:
            continue
        track = r['instance_token']
        cat = instance[track]
        cls = 4 if cat == 'vehicle.car' else 7 if cat.startswith('human.pedestrian.') else 0
        if cls:
            boxes[by_token[r['sample_token']]][track] = (
                cls, bool(moving.intersection(r['attribute_tokens'])), pose(r),
                np.array(r['size'])[[1, 0, 2]]*.5)
    return lidar, boxes


def box_contains(points, box, double):
    mat, half_size = box[2:]
    rotation = mat[:3, :3] if double else mat[:3, :3].astype(np.float32)
    return (np.abs((points-mat[:3, 3]) @ rotation) <= half_size).all(1)


def sites(y, mask, ego, boxes, double):
    visible = {}
    for cls in (4, 7):
        ijk = np.transpose(np.nonzero(mask & (y == cls)))
        xyz = (ijk+.5)*SPACING+ORIGIN
        world = xyz @ ego[:3, :3].T+ego[:3, 3]
        own = {t: box_contains(world, b, double) for t, b in boxes.items() if b[0] == cls}
        if not own:
            continue
        unique = np.sum(list(own.values()), axis=0) == 1
        for track, matched in own.items():
            if (unique & matched).any():
                visible[track] = world[unique & matched]
    return visible


def empty(points, ego, free):
    xyz = (points-ego[:3, 3]) @ ego[:3, :3]
    ijk = np.floor((xyz-ORIGIN)/SPACING).astype(np.int64)
    valid = ((ijk >= 0) & (ijk < free.shape)).all(1)
    ids = np.unique(np.ravel_multi_index(ijk[valid].T, free.shape))
    return ids[free.ravel()[ids]]


def events(ids, files, ego, boxes, double):
    volumes, seen = {}, {}
    for i in ids:
        with np.load(files[i]) as data:
            y = data['semantics']
            mask = data['mask_camera'].astype(bool)
        volumes[i] = mask & (y == 17)
        seen[i] = sites(y, mask, ego[i], boxes[i], double)
    for j, a in enumerate(ids):
        for k in range(5 if 2 <= j < len(ids)-4 else 1):
            t = ids[j+k]
            vacated = {4: set(), 7: set()}
            for track, future in boxes[t].items():
                cls, moving = future[:2]
                if not moving:
                    continue
                old = seen[a].get(track)
                current = old is not None
                pair = current and j and track in seen[ids[j-1]]
                if track in seen[t]:
                    pts = seen[t][track]
                    yield k, cls, 'target', track, len(pts), current, pair, 0
                    if k and track in boxes[a]:
                        added = int((~box_contains(pts, boxes[a][track], double)).sum())
                        if added:
                            yield k, cls, 'entered', track, added, current, pair, 0
                if k and current:
                    lost = old[~box_contains(old, future, double)]
                    idx = empty(lost, ego[t], volumes[t])
                    if len(idx):
                        repeated = len(vacated[cls].intersection(idx))
                        vacated[cls].update(idx)
                        yield k, cls, 'vacated', track, len(idx), current, pair, repeated


def concentration(tracks):
    sizes = np.array(sorted(tracks.values(), reverse=True), float)
    fraction = sizes/sizes.sum()
    return dict(unique_tracks=len(sizes), largest_track_voxels=int(sizes.max()),
                largest_pct=100*fraction[0], top_three_pct=100*fraction[:3].sum(),
                effective_tracks=1/np.square(fraction).sum())


def compute(files, poses, boxes, double):
    ego = poses if double else {k: value.astype(np.float32).astype(float) for k, value in poses.items()}
    tally = defaultdict(Counter)
    support = defaultdict(Counter)
    for s, start, length in zip(audit.SCENES, audit.STARTS, audit.LENGTHS):
        ids = list(range(start, start+length))
        for k, c, region, track, n, current, pair, duplicates in events(ids, files, ego, boxes, double):
            for name in (s, 'all'):
                key = name, k, c, region
                tally[key].update(boxes=1, voxels=n, current_visible=n*current,
                                  past_pair_visible=n*pair, duplicated_sites=duplicates)
                support[key][track] += n
    return tally, support


def run(out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pack = cpu(Path('work_dirs/v86_rgb.pt'))
    files = {i: Path(file) for i, file in enumerate(pack['gt_paths']) if pack['scenes'][i] in audit.SCENES}
    del pack
    poses, boxes = track_index(next(iter(files.values())).parents[3]/'v1.0-mini',
                               {file.parent.name: i for i, file in files.items()})
    official, tracks = compute(files, poses, boxes, False)
    wide, _ = compute(files, poses, boxes, True)
    for mode in ('open', 'teacher'):
        records = audit.parse_motion([audit.ROOT/f'v140/{mode}/{mode}_refit'])
        reference = audit.check_motion(records, audit.REFIT)
        require(set(reference) == set(official), 'Unexpected motion strata')
        for key, (n_boxes, n_sites) in reference.items():
            require((official[key]['boxes'], official[key]['voxels']) == (n_boxes, n_sites),
                    'Reconstructed motion support disagrees at '+str(key))
    rows = []
    for key, data in sorted(official.items()):
        scene, k, cls, region = key
        total = data['voxels']
        rows.append(dict(scene=scene, step=k, class_id=cls, subset=region,
                         **data, **concentration(tracks[key]),
                         current_visible_pct=100*data['current_visible']/total,
                         past_pair_visible_pct=100*data['past_pair_visible']/total,
                         float64_boxes=wide[key]['boxes'], float64_voxels=wide[key]['voxels']))
    out.mkdir(parents=True, exist_ok=False)
    audit.save(out/'support.csv', rows)
    print('Independent annotation support agrees for all', len(rows), 'groups.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=audit.ROOT/'v144_tracks')
    run(parser.parse_args().out)
