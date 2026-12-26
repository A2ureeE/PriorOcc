"""Does semantic foreground imply current motion? nuScenes mini, train fold 5 only.

Count a track once per annotated keyframe, never per voxel. all_boxes includes
out-of-grid and occluded annotations. visible_unique requires at least one
mask_camera GT voxel of the same class whose centre lies in only this oriented
box of its class. visible_high additionally requires visibility token 3 or 4
(60-100%). visible_anchors restricts visible_unique to the 206 training windows.

Car is vehicle.car. Pedestrian includes all human.pedestrian.* per audit_path_motion.
Only moving, parked, stopped and standing have a binary motion interpretation here.
Other attributes and missing attributes are reported separately. If every GT
instance-frame predicts motion, false_motion_known_pct is its false discovery
share among binary attributes, not the false-positive rate conditional on
standing still. The two bounds include every annotation in their denominator.
The previous-to-current displacement uses adjacent matched annotation centres
in world XY as a diagnostic. It never labels a missing or uncertain attribute.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_support as support


STATES = ('moving', 'parked', 'stopped', 'standing', 'other', 'unknown')
SCOPES = ('all_boxes', 'visible_unique', 'visible_high', 'visible_anchors')
CLASSES = {4: 'car', 7: 'pedestrian'}


def observations():
    records, ids, anchors, strata = support.train_data()
    if len(ids) != 242 or len(anchors) != 206 or len({records[i]['scene'] for i in ids}) != 6:
        raise ValueError('Expected the complete mini training split')
    meta = support.motion.source.DATA_ROOT / 'v1.0-mini'
    attrs = {r['token']: r['name'] for r in json.loads((meta/'attribute.json').read_text())}
    for j, i in enumerate(ids):
        scene = records[i]['scene']
        previous = strata.box[ids[j-1]] if j and records[ids[j-1]]['scene'] == scene else {}
        visible = strata.tracks(i)
        for track, box in strata.box[i].items():
            names = [attrs[t] for t in box['attribute_tokens']]
            if len(names) > 1:
                raise ValueError('Check multi-attribute annotations explicitly')
            state = box['status'] or ('other' if names else 'unknown')
            old = previous.get(track)
            shift = None
            if old is not None:
                if old['token'] != box['prev']:
                    raise ValueError('Discontinuous trajectory')
                shift = np.linalg.norm(np.subtract(box['translation'], old['translation'])[:2])
            scopes = ['all_boxes']
            if track in visible:
                scopes.append('visible_unique')
                if box['visibility_token'] in ('3', '4'):
                    scopes.append('visible_high')
                if j in anchors:
                    scopes.append('visible_anchors')
            yield dict(scene=scene, track=track, category=CLASSES[box['class_id']],
                       state=state, other=names[0] if state == 'other' else '',
                       shift=shift, scopes=scopes)


def pct(n, total):
    return round(100*n/total, 4) if total else ''


def summarize(items):
    n = len(items)
    counts = Counter(r['state'] for r in items)
    if set(counts) - set(STATES):
        raise ValueError('Unrecognized motion state')
    still = counts['stopped'] + counts['parked'] + counts['standing']
    known = still + counts['moving']
    row = dict(instance_frames=n, distinct_tracks=len({r['track'] for r in items}))
    for state in STATES:
        row[state] = counts[state]
        row[state+'_pct'] = pct(counts[state], n)
    row.update(other_attributes='|'.join(sorted({r['other'] for r in items if r['other']})),
               binary_known=known, false_motion_count=still, false_motion_known_pct=pct(still, known),
               false_motion_lower_pct=pct(still, n), false_motion_upper_pct=pct(n-counts['moving'], n))
    for tag, states in [('moving', ('moving',)), ('static', ('parked', 'stopped', 'standing'))]:
        shifts = [r['shift'] for r in items if r['state'] in states and r['shift'] is not None]
        row[tag+'_adjacent_pairs'] = len(shifts)
        row[tag+'_median_xy_m'] = round(float(np.median(shifts)), 4) if shifts else ''
        row[tag+'_p90_xy_m'] = round(float(np.percentile(shifts, 90)), 4) if shifts else ''
    return row


def report(items):
    scenes = sorted({r['scene'] for r in items})
    for scope in SCOPES:
        for name in (*CLASSES.values(), 'both'):
            group = [r for r in items if scope in r['scopes'] and (name == 'both' or r['category'] == name)]
            rows = {scene: summarize([r for r in group if r['scene'] == scene]) for scene in scenes}
            pooled = summarize(group)
            if sum(r['instance_frames'] for r in rows.values()) != pooled['instance_frames']:
                raise ValueError('Scene denominator mismatch')
            scores = [r['false_motion_known_pct'] for r in rows.values() if r['binary_known']]
            print(scope, name, pooled['instance_frames'], pooled['binary_known'], pooled['false_motion_count'],
                  pooled['false_motion_known_pct'], 'range', min(scores), max(scores), 'scenes', len(scores))
            for scene, row in [('pooled', pooled), *rows.items()]:
                yield dict(scope=scope, category=name, scene=scene, **row,
                           scenes_with_binary=len(scores) if scene == 'pooled' else '',
                           scene_min_false_motion_known_pct=min(scores) if scene == 'pooled' else '',
                           scene_max_false_motion_known_pct=max(scores) if scene == 'pooled' else '')


def run(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(1)
    rows = list(report(list(observations())))
    if torch.cuda.is_initialized():
        raise RuntimeError('Unexpected CUDA initialization')
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
