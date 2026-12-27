"""Independent v175 confusion-count checks and paired deltas, with no model imports."""
import csv
import gzip
from hashlib import sha256
import json
import math

import numpy as np


LABELS = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
          'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface',
          'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation', 'free')
TRACKED = dict(bicycle=2, car=4, motorcycle=6, ped=7, cone=8, truck=10, road=11, sidewalk=13)
PRIMARY = ('mIoU', 'geo', 'dynamic8', *TRACKED)
VIEWS = ('3d', 'matched_3d', '0.5s', '1.0s', '1.5s', '2.0s')
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
           'CAM_BACK', 'CAM_BACK_RIGHT')


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        record = dict(pairs)
        check(len(record) == len(pairs), 'Duplicate JSON key in '+str(path))
        return record
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def verify_split(index, meta, split):
    """Recover the v173 identity from ordered CSV rows and the raw table hashes."""
    with (index/(split+'.csv')).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    spec = meta[split]
    n = len(rows)
    frames = [r['token'] for r in rows]
    scenes = [r['scene'] for r in rows]
    times = [int(r['sample_us']) for r in rows]
    check(n == len(set(frames)) == spec['frames'] and all(frames) and all(scenes)
          and len(set(scenes)) == spec['scenes'] and all(r['log'] for r in rows),
          f'Incomplete {split} scene inventory')
    active, tokens, ordered = [], [], []
    for i, r in enumerate(rows):
        first = i == 0 or scenes[i-1] != scenes[i]
        last = i+1 == n or scenes[i+1] != scenes[i]
        if first:
            ordered.append(scenes[i])
        check(int(r['frame']) == i and r['prev'] == ('' if first else frames[i-1])
              and r['next'] == ('' if last else frames[i+1])
              and (first or (r['log'] == rows[i-1]['log'] and times[i] > times[i-1])),
              f'Broken scene chain in {split} at {i}')
        ok = 2 <= i < n-4 and all(scenes[i+k] == scenes[i] and
            abs(times[i+k]-times[i]-500000*k) <= 300000 for k in range(-2, 5))
        use = ok or split == 'val'
        check(r['eligible'] == str(int(ok)) and r['sample'] == (str(len(tokens)) if use else '')
              and r['history'] == ('|'.join(frames[i-2:i+1]) if ok else '')
              and r['future'] == ('|'.join(frames[i+1:i+5]) if ok else ''),
              f'Window or target mismatch in {split} at {i}')
        if use:
            tokens.append(frames[i])
        if ok:
            active.append(i)
    payload = dict(schema=1, version=meta['version'], hashes=meta['input_tables'],
                   cams=CAMERAS, split=split, scenes=ordered, frames=frames, active=active)
    ident = sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    check(len(ordered) == len(set(scenes)) and len(active) == spec['windows'] > 0
          and len(tokens) == spec['samples'] and ident == spec['identity'],
          f'Unmatched {split} index identity or coverage')
    return rows, tokens, active


def inventory(index, identity):
    meta = read(index/'manifest.json')
    check(meta['version'] == identity['data'] and meta['externally_supplied_prior'] is False
          and meta['train']['identity'] == identity['train_id']
          and meta['val']['identity'] == identity['val_id'], 'Incompatible v173 index')
    train, train_tokens, _ = verify_split(index, meta, 'train')
    val, tokens, active = verify_split(index, meta, 'val')
    check(len(train_tokens) == identity['train_windows'] and len(tokens) == identity['validation_frames'],
          'Wrong index frame counts')
    for field in ('token', 'scene'):
        check({r[field] for r in train}.isdisjoint(r[field] for r in val), 'Train/val overlap in '+field)
    train_logs = {r['log'] for r in train}
    valid = np.zeros((len(tokens), 5), dtype=bool)
    valid[:, 0] = True
    valid[active] = True
    return dict(train=train_tokens, train_scenes={r['scene'] for r in train},
                tokens=tokens, scenes=[r['scene'] for r in val], valid=valid,
                training_weights=meta.get('training_weights'),
                shared=np.array([r['log'] in train_logs for r in val]))


def mini_support(source, inventory, counts, seed):
    """Cross-check even a common GT-row shift against the archived v150 histograms."""
    with gzip.open(source, 'rt') as f:
        rows = [r for r in csv.reader(f) if r[0] == str(seed)]
    ix = np.argwhere(inventory['valid'])
    check(len(rows) == len(ix), 'Incomplete archived mini support')
    offsets = {}
    for (i, k), row in zip(ix, rows):
        scene = inventory['scenes'][i]
        offset = int(row[2])-i
        check(row[1] == scene and offsets.setdefault(scene, offset) == offset
              and row[4] == 'fixed_flux' and int(row[3])-int(row[2]) == int(row[5]) == k,
              'Misaligned archived mini support')
        matrix = np.asarray(row[6:], dtype=np.int64).reshape(18, 18)
        check(np.array_equal(matrix.sum(1), counts[i, k].sum(1)), 'Changed mini GT support')


def stats(cm):
    a = np.asarray(cm, dtype=np.int64)
    gt, pred, tp = a.sum(1), a.sum(0), a.diagonal()
    iou = 100.*tp/np.maximum(1, gt+pred-tp)
    values = dict(mIoU=iou[:17].mean(), geo=100.*a[:17, :17].sum()/max(1, a.sum()-a[17, 17]),
                  dynamic8=iou[[2, 3, 4, 5, 6, 7, 9, 10]].mean(),
                  **{key: iou[c] for key, c in TRACKED.items()},
                  small4=iou[[2, 6, 7, 8]].mean(), ped_precision=100.*tp[7]/max(1, pred[7]),
                  ped_recall=100.*tp[7]/max(1, gt[7]), bus=iou[3],
                  bus_as_truck_rate=100.*a[3, 10]/max(1, gt[3]),
                  truck_as_bus_rate=100.*a[10, 3]/max(1, gt[10]))
    return values, iou


def aggregate(counts):
    have = counts[:, 1].sum((1, 2)) > 0
    cm = counts.sum(0, dtype=np.int64)
    return np.stack([cm[0], counts[have, 0].sum(0, dtype=np.int64), *cm[1:]])


def views(pool):
    """For the future mean average the four ratios, never pool horizons."""
    result = {}
    for name, cm in zip(VIEWS, pool):
        if cm.sum():
            result[name] = stats(cm)
    if len(result) == len(VIEWS):
        future = [result[k] for k in VIEWS[2:]]
        result['avg'] = ({k: np.mean([r[0][k] for r in future]) for k in future[0][0]},
                         np.mean([r[1] for r in future], axis=0))
    return result


def validate(folder, student, index):
    record = read(folder/'scores.json')
    path = folder/'counts.npz'
    check(record['student'] == student and record['counts'] == digest(path), 'Unbound student or counts')
    with np.load(path, allow_pickle=False) as archive:
        check(sorted(archive.files) == ['counts', 'scenes', 'tokens', 'valid'], 'Wrong archive fields')
        counts, valid = archive['counts'], archive['valid']
        check(valid.dtype == bool and np.array_equal(valid, index['valid'])
              and np.array_equal(archive['scenes'], index['scenes'])
              and np.array_equal(archive['tokens'], index['tokens']), 'Evaluation timeline mismatch')
    n = len(valid)
    check(counts.shape == (n, 5, 18, 18) and counts.dtype == np.int32 and counts.min() >= 0,
          'Invalid count matrices')
    hist = counts.sum(-1, dtype=np.int64)
    totals = hist.sum(-1)
    check(totals.max() <= 640000 and np.array_equal(totals > 0, valid), 'Wrong voxel support or mask')
    active = np.flatnonzero(valid[:, 1])
    for k in range(1, 5):
        check(np.array_equal(hist[active, k], hist[active+k, 0]), f'Wrong future target at step {k}')
    expected = dict(frames_3d=n, anchors_4d=len(active), loaded_targets=n)
    for view, (metrics, _) in views(aggregate(counts)).items():
        expected.update({k+'_'+view: metrics[k] for k in PRIMARY})
    actual = record['scores']
    check(expected.keys() == actual.keys() and all(type(actual[k]) in (int, float)
          and math.isclose(actual[k], v, abs_tol=1.e-9, rel_tol=0) for k, v in expected.items()),
          'Cannot reproduce published scores')
    return counts, record['counts']


def deltas(ref, cand):
    a, b = views(ref), views(cand)
    for view in a:
        before, after = a[view][0], b[view][0]
        for key in before:
            yield dict(view=view, metric=key, reference=before[key], candidate=after[key],
                       delta=after[key]-before[key])


def reports(reference, candidate, index):
    check(np.array_equal(reference.sum(-1), candidate.sum(-1)), 'Different target histograms between arms')
    ref, cand = aggregate(reference), aggregate(candidate)
    a, b = views(ref), views(cand)
    classes, scenes, omitted = [], [], []
    for view in a:
        left, right = a[view][1], b[view][1]
        mass = ref[VIEWS.index(view)] if view != 'avg' else ref[2:].sum(0)
        for i, name in enumerate(LABELS):
            classes.append(dict(view=view, class_id=i, label=name, gt=mass[i].sum(),
                                reference=left[i], candidate=right[i], delta=right[i]-left[i]))
    ids = np.array(index['scenes'])
    for name in dict.fromkeys(ids):
        keep = ids == name
        x, y = aggregate(reference[keep]), aggregate(candidate[keep])
        scenes.extend(dict(scene=name, **row) for row in deltas(x, y))
        omitted.extend(dict(excluded=name, **row) for row in deltas(ref-x, cand-y))
    shared = index['shared']
    if shared.any() and not shared.all():
        omitted.extend(dict(excluded='all_shared_logs', **row) for row in
                       deltas(aggregate(reference[~shared]), aggregate(candidate[~shared])))
    return dict(summary=list(deltas(ref, cand)), classes=classes, scenes=scenes, leave_one_out=omitted)
