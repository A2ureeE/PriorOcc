"""Visible vehicle support in the six fold-5 training scenes and scene-0553 only."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_path_motion as geometry

b = geometry.tr.bench
CATEGORIES = {'vehicle.bus.rigid': 3, 'vehicle.bus.bendy': 3, 'vehicle.car': 4, 'vehicle.truck': 10}
CLASSES = {3: 'bus', 4: 'car', 10: 'truck'}
DEV = 'scene-0553'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def index(root, tokens):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    pose_ids = {r['sample_token']: r['ego_pose_token'] for r in read('sample_data')
                if r['is_key_frame'] and 'LIDAR_TOP' in r['filename'] and r['sample_token'] in tokens}
    if set(pose_ids) != tokens:
        raise ValueError('Missing LiDAR time reference')
    poses = {p['token']: p for p in read('ego_pose')}
    mats = {}
    for key, pose in pose_ids.items():
        row = poses[pose]
        mats[key] = geometry.source._se3_mat(row['translation'], row['rotation']).astype(float)
    names = {r['token']: r['name'] for r in read('category')}
    kinds = {r['token']: names[r['category_token']] for r in read('instance')}
    if not set(CATEGORIES) <= set(names.values()):
        raise ValueError('Unexpected taxonomy')
    lookup = defaultdict(dict)
    for box in read('sample_annotation'):
        token, track = box['sample_token'], box['instance_token']
        if token not in tokens or kinds[track] not in CATEGORIES:
            continue
        key = token, CATEGORIES[kinds[track]]
        if track in lookup[key]:
            raise ValueError('Duplicated instance')
        lookup[key][track] = box
    return mats, lookup, kinds


def assign(world, boxes):
    """Unpadded, oriented, same-class boxes. Exclude overlaps and uncovered targets."""
    if not boxes:
        return {}, len(world), 0
    masks = np.stack([geometry.inside(world, box) for box in boxes.values()])
    n = masks.sum(0)
    hits = (masks & (n == 1)).sum(1)
    return {key: int(size) for key, size in zip(boxes, hits)}, int((n == 0).sum()), int((n > 1).sum())


def aggregate(frames, tracks):
    visible = sum(r['voxels'] for r in frames)
    matched = sum(r['matched'] for r in frames)
    unmatched = sum(r['unmatched'] for r in frames)
    multiple = sum(r['multiple'] for r in frames)
    active = [r for r in tracks if r['voxels']]
    ordered = sorted(active, key=lambda r: (-r['voxels'], r['track']))
    if visible != matched + unmatched + multiple or matched != sum(r['voxels'] for r in active):
        raise ValueError('Lost or double-counted voxels')
    visits = sum(r['active_frames'] for r in active)
    sizes = [r['voxels'] for r in ordered]
    scenes = Counter()
    for r in frames:
        scenes[r['scene']] += r['voxels']
    return dict(frames=len(frames), visible_frames=sum(r['voxels'] > 0 for r in frames),
                active_scenes=sum(n > 0 for n in scenes.values()), voxels=visible,
                anchor_frames=sum(r['anchor'] for r in frames),
                visible_anchors=sum(r['anchor'] and r['voxels'] > 0 for r in frames),
                anchor_voxels=sum(r['voxels'] for r in frames if r['anchor']),
                matched=matched, unmatched=unmatched, multiple=multiple,
                matched_fraction=matched/visible if visible else None,
                boxed_tracks=len(tracks), active_tracks=len(active), visits=visits,
                visits_per_track=visits/len(active) if active else None,
                top_track=ordered[0]['track'] if active else '',
                top_frames=ordered[0]['active_frames'] if active else 0,
                top_voxels=sum(sizes[:1]), top3_voxels=sum(sizes[:3]),
                top_fraction=sum(sizes[:1])/visible if visible else None,
                top3_fraction=sum(sizes[:3])/visible if visible else None,
                effective_tracks=matched**2/sum(n*n for n in sizes) if matched else None,
                top_scene=scenes.most_common(1)[0][0] if visible else '',
                top_scene_fraction=max(scenes.values())/visible if visible else None)


def run(out):
    torch.set_num_threads(1)
    pack = b.input_cache(Path('work_dirs/v86_rgb.pt'), mmap=True)
    scenes = pack['scenes']
    training, dev = b.scene_split(scenes, 5)
    compare = [i for i in dev if scenes[i] == DEV]
    ids = training + compare
    if len(training) != 242 or len(compare) != 41 or set(training) & set(compare):
        raise ValueError('Mismatched scenes')
    files = {i: Path(pack['gt_paths'][i]) for i in ids}
    tokens = {p.parent.name for p in files.values()}
    if len(tokens) != len(ids) or any(p.parent.parent.name != scenes[i] for i, p in files.items()):
        raise ValueError('Mismatched sample token')
    root = files[ids[0]].parents[3]/'v1.0-mini'
    mats, boxes, names = index(root, tokens)
    frames, tracks, hashes = [], {}, {}
    for i, path in files.items():
        token, scene = path.parent.name, scenes[i]
        anchor = i >= 2 and i+4 < len(scenes) and set(scenes[i-2:i+5]) == {scene}
        hashes[token] = digest(path)
        with np.load(path, allow_pickle=False) as data:
            gt = data['semantics']
            keep = data['mask_camera'].astype(bool)
        if gt.shape != (200, 200, 16) or keep.shape != gt.shape:
            raise ValueError('Unexpected voxel geometry')
        for category, label in CLASSES.items():
            coords = np.argwhere(keep & (gt == category))
            points = geometry.world_centres(coords, mats[token])
            hits, unmatched, multiple = assign(points, boxes[token, category])
            frames.append(dict(scene=scene, index=i, token=token, category=label, anchor=anchor,
                               voxels=len(points), matched=sum(hits.values()), unmatched=unmatched,
                               multiple=multiple, boxes=len(hits), tracks=sum(n > 0 for n in hits.values())))
            for track, n in hits.items():
                item = tracks.setdefault(track, dict(scene=scene, category=label, track=track,
                                          name=names[track], annotated_frames=0, active_frames=0,
                                          voxels=0, anchor_voxels=0, first=None, last=None))
                if item['scene'] != scene or item['category'] != label:
                    raise ValueError('Track crosses scenes')
                item['annotated_frames'] += 1
                if n:
                    item['active_frames'] += 1
                    item['voxels'] += n
                    item['anchor_voxels'] += n*anchor
                    if item['first'] is None:
                        item['first'] = i
                    item['last'] = i
    rows = []
    train_scenes = {scenes[i] for i in training}
    for scope in ['train', *sorted(train_scenes), DEV]:
        subset = train_scenes if scope == 'train' else {scope}
        for name in CLASSES.values():
            def selected(table):
                return [r for r in table if r['category'] == name and r['scene'] in subset]
            totals = aggregate(selected(frames), selected(tracks.values()))
            rows.append(dict(scope=scope, category=name, **totals))
            print(scope, name, totals['voxels'], totals['visible_frames'], totals['active_tracks'],
                  totals['visits'], totals['top_fraction'])
    if any(r['anchor_frames'] != 206 for r in rows if r['scope'] == 'train'):
        raise ValueError('Wrong training anchors')
    out.mkdir(parents=True)
    save(out/'frames.csv', frames)
    save(out/'summary.csv', rows)
    save(out/'tracks.csv', sorted(tracks.values(), key=lambda r: (r['scene'], r['category'], -r['voxels'])))
    sources = [Path(__file__), Path(geometry.__file__), Path(geometry.source.__file__),
               *[root/(name+'.json') for name in ('ego_pose', 'category', 'sample_annotation',
                                                   'instance', 'sample_data')]]
    report = dict(argv=sys.argv, training=training, comparison=compare, categories=CATEGORIES,
                  labels=hashes, sources={str(p):digest(p) for p in sources},
                  outputs={p.name:digest(p) for p in sorted(out.iterdir())})
    (out/'manifest.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v163'))
    run(parser.parse_args().out)
