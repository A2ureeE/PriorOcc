"""Test geometric matching sensitivity and quantify truck/bus co-exposure."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import support_v163 as s


def expanded(boxes, pad=.2):
    """Inflate each oriented face by pad metres without changing the input."""
    return {t: dict(box, size=(np.asarray(box['size'])+2*pad).tolist()) for t, box in boxes.items()}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def coexposure(rows):
    frames = defaultdict(dict)
    for row in rows:
        frames[row['index']][row['category']] = int(row['voxels'])
    if any(set(r) != set(s.CLASSES.values()) for r in frames.values()):
        raise ValueError('Missing category')
    both = [r for r in frames.values() if r['truck'] and r['bus']]
    return dict(frames=len(frames), joint_frames=len(both),
                truck_on_joint_frames=sum(r['truck'] for r in both),
                bus_on_joint_frames=sum(r['bus'] for r in both))


def run(root):
    out = root/'halfcell'
    base = s.assign
    with patch.object(s, 'assign', lambda x, boxes: base(x, expanded(boxes))):
        s.run(out)
    manifest = json.loads((root/'manifest.json').read_text())
    other = json.loads((out/'manifest.json').read_text())
    for k in ('labels', 'categories', 'sources', 'training', 'comparison'):
        if manifest[k] != other[k]:
            raise ValueError('Underlying inputs changed')
    a, b = read(root/'frames.csv'), read(out/'frames.csv')
    if len(a) != len(b) or any(r[k] != t[k] for r, t in zip(a, b)
                               for k in ('scene', 'index', 'category', 'voxels', 'boxes', 'token')):
        raise ValueError('Voxel support changed')
    scenes = sorted({r['scene'] for r in a})
    groups = []
    for scope in ['train', *scenes]:
        picked = [r for r in a if (r['scene'] != s.DEV if scope == 'train' else r['scene'] == scope)]
        groups.append(dict(scope=scope, **coexposure(picked)))
    s.save(out/'coexposure.csv', groups)
    annotations = Path(next(k for k in manifest['sources'] if k.endswith('sample_annotation.json')))
    attr_file = annotations.parent/'attribute.json'
    attrs = {r['token']: r['name'] for r in json.loads(attr_file.read_text())}
    tracks = {r['track']: r for r in read(root/'tracks.csv')}
    stats = defaultdict(list)
    for item in json.loads(annotations.read_text()):
        key = item['instance_token']
        if key in tracks and item['sample_token'] in manifest['labels']:
            stats[key].append(item)
    details = []
    for key, row in tracks.items():
        if len(stats[key]) != int(row['annotated_frames']):
            raise ValueError('Unexpected annotation support')
        status = Counter(attrs[k] for r in stats[key] for k in r['attribute_tokens'])
        w, l, h = np.median([r['size'] for r in stats[key]], axis=0)
        details.append(dict(**row, median_width=w, median_length=l, median_height=h,
                            moving=status['vehicle.moving'], parked=status['vehicle.parked'],
                            stopped=status['vehicle.stopped']))
    s.save(out/'annotation.csv', details)
    check = dict(method='inflate every oriented box face by 0.2 m', script=s.digest(Path(__file__)),
                 attributes=s.digest(attr_file), strict=s.digest(root/'manifest.json'),
                 padded=s.digest(out/'manifest.json'), extras={name:s.digest(out/name) for name
                                                               in ('coexposure.csv', 'annotation.csv')})
    (out/'sensitivity.json').write_text(json.dumps(check, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports/v163'))
    run(parser.parse_args().root)
