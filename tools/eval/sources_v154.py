"""Independent raw index and four-scene training-source audit for v147.

Uses no model inference or training. Assignment is fixed explicitly rather
than obtained from the program being checked. The two source probes exercise
the actual subset and routing guards on CPU without evaluating a network.
"""
from argparse import ArgumentParser
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path('experiment_reports')
BASE = Path('work_dirs')
RAW = Path('/mnt/d/数据/nuscenes_upload/nuscenes')
PAIRS = dict(A=('scene-0061', 'scene-0655'), B=('scene-0757', 'scene-1094'),
             C=('scene-1077', 'scene-1100'))
SIX = tuple(sorted(s for pair in PAIRS.values() for s in pair))
EXCLUDED = ('scene-0103', 'scene-0553', 'scene-0796', 'scene-0916')
LABELS = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
          'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface',
          'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation', 'free')


def check(value, msg):
    if not value:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def read(path):
    return json.loads(Path(path).read_text())


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def chronology(root):
    """Follow official next/prev links without using the experiment cache."""
    meta = root/'v1.0-mini'
    data = {r['token']: r for r in read(meta/'sample.json')}
    rows = sorted(read(meta/'scene.json'), key=lambda r: r['name'])
    names, tokens, anchors, clock = [], [], [], []
    check(tuple(r['name'] for r in rows) == tuple(sorted(SIX+EXCLUDED)), 'Not the ten mini scenes')
    for scene in rows:
        token, previous, start = scene['first_sample_token'], '', len(names)
        while token:
            r = data[token]
            check(r['scene_token'] == scene['token'] and token not in tokens and r['prev'] == previous,
                  'Invalid raw sample chain')
            names.append(scene['name'])
            tokens.append(token)
            clock.append(r['timestamp'])
            previous, token = token, r['next']
        check(previous == scene['last_sample_token'] and len(names)-start == scene['nbr_samples'],
              'Incomplete raw scene')
        for i in range(start+2, len(names)-4):
            series = np.array(clock[i-2:i+5])
            check((np.diff(series) > 0).all() and
                  np.max(np.abs(series-clock[i]-500000*np.arange(-2, 5))) <= 300000,
                  'Invalid 2Hz history/forecast window')
            if names[i] in SIX:
                anchors.append(i)
    check(len(data) == len(names) == 404 and len(anchors) == 206, 'Invalid mini support')
    return names, tokens, anchors


def partition(names, anchors, fold):
    held = [i for i, s in enumerate(names) if s in PAIRS[fold]]
    train = [i for i, s in enumerate(names) if s in SIX and s not in PAIRS[fold]]
    train_windows = [i for i in anchors if i in train]
    held_windows = [i for i in anchors if i in held]
    for frames, windows in ((held, held_windows), (train, train_windows)):
        check(len(windows) == len(frames)-6*len({names[i] for i in frames}), 'Incomplete windows')
        for a in windows:
            check(all(j in frames and names[j] == names[a] for j in range(a-2, a+5)),
                  'Cross-scene pose or target')
    check(not set(train) & set(held) and len(held)+len(train) == 242,
          'Overlapping or incomplete split')
    return train, train_windows, held, held_windows


def expected_index(held, anchors):
    return np.asarray([(a, a+k, k) for a in held for k in range(5 if a in anchors else 1)], np.int64)


def target_bank(root, names, tokens):
    hist = np.zeros((len(names), 18), np.int64)
    checks = {}
    for i, s in enumerate(names):
        if s not in SIX:
            continue
        with np.load(root/'gts'/s/tokens[i]/'labels.npz', allow_pickle=False) as y:
            mask = y['mask_camera'].astype(bool)
            label = y['semantics']
        check(label.shape == mask.shape == (200, 200, 16), 'Invalid target shape')
        val = label[mask & (label < 18)]
        hist[i] = np.bincount(val, minlength=18)
        checks[i] = (digest(label.astype(np.uint8)), digest(mask))
    check(len(checks) == 242, 'Missing GT')
    return hist, checks


def occupied_weights(hist):
    mass = hist.sum(0)[:17].astype(float)
    w = np.clip((mass.mean()/np.maximum(1, mass))**(1./3.), .6, 3.)
    return np.r_[w*(mass.sum()/max(1.e-8, mass@w)), 1.].astype(np.float32)


def replay_order(train, seed):
    """v130 consumed one augmentation draw per item, including unused output."""
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(6):
        for i in rng.permutation(train).tolist():
            result.append(i)
            if .60 <= rng.random() < .74:
                rng.integers(1, 17)
    return result


def verify_order(updates, train, seed):
    check(len(updates) == len(train)*6, 'Outer training count')
    for j in range(6):
        check(sorted(updates[j*len(train):(j+1)*len(train)]) == train, 'Outer training membership')
    check(updates == replay_order(train, seed), 'Outer training order')


def verify_origin(fold, seed, split, names, hist, file_hashes):
    train, windows, held, test = split
    base = ROOT/f'v130_spatial_{fold}_{seed}'
    source = read(base/'student.json')
    protocol = read(base/'protocol.json')
    protocol.pop('argv', None)
    check(source['protocol'] == protocol, 'Mismatched v130 record')
    allowed = sorted({names[i] for i in train})
    target = dict(fold=fold, seed=seed, train=train, train_anchors=windows,
                  train_scenes=allowed, test_scenes=list(PAIRS[fold]), student='Real_v109_both',
                  epochs=6, route_epochs=8, route_samples=2048)
    check(all(protocol[k] == v for k, v in target.items()), 'Outer support or training budget')
    for entry in ('work_dirs/v86_rgb.pt', 'work_dirs/v106_teacher.pt'):
        check(protocol['hashes'][entry] == file_hashes[entry], 'Changed outer source')
    for k, path in (('export', 'work_dirs/student_backbone.npz'),
                    ('sha256', str(RAW.parents[1]/'flashocc-r50-256x704.pth'))):
        check(protocol['pretraining'][k] == file_hashes[path], 'Changed pretraining')
    training = read(base/'training.json')
    verify_order(training['updates'], train, seed)
    weight = occupied_weights(hist[train])
    np.testing.assert_array_equal(weight, np.array(training['weights'], np.float32))
    checkpoint = sha(base/'student.pth')
    check(checkpoint == source['sha256'], 'Invalid outer weights')
    params = read(base/'routes.json')
    check(set(params) == {'semantic', 'occupancy'}, 'Unexpected auxiliary head')
    heads = read(base/'heads.json')
    check(heads[fold]['train'] == allowed and heads[fold]['test'] == list(PAIRS[fold]),
          'Velocity split mismatch')
    with (base/'frames.csv').open() as f:
        old = list(csv.DictReader(f))
    check([(int(r['anchor']), int(r['target'])) for r in old] == [(i, i+1) for i in test],
          'Old held support')
    with np.load(base/'counts.npz', allow_pickle=False) as data:
        np.testing.assert_array_equal(data['hist'][:, 0].sum(-1), hist[np.array(test)+1])
    # Hash drift in an unused helper is recorded separately from data mismatches.
    stale = [Path(k).name for k, h in protocol['hashes'].items()
             if k.endswith('.py') and (not Path(k).is_file() or sha(k) != h)]
    return dict(fold=fold, seed=seed, train_frames=len(train), train_windows=len(windows),
                held_frames=len(held), held_windows=len(test), spatial_updates=len(training['updates']),
                order_sha256=digest(np.asarray(training['updates'], '<i8')), weights_sha256=digest(weight),
                spatial=checkpoint, routes=sha(base/'routes.json'), drift_files='|'.join(sorted(stale)))


def probe_route_guard(split, names):
    """Run v130's sample guard on actual IDs with protected, synthetic target stores."""
    from tools.eval import motion_outer_v130 as source
    train, windows, held, test = split
    ids = sorted(train+held)
    selected = set(windows+test)
    # Held labels and masks cannot even be looked up by these stores.
    class Guard(dict):
        def __init__(self, value):
            super().__init__(dict.fromkeys(train, value))
            self.used = []

        def __getitem__(self, i):
            self.used.append(i)
            return super().__getitem__(i)

    labels = Guard(torch.zeros(2048, dtype=torch.long))
    masks = Guard(torch.ones(2048, dtype=torch.bool))
    d = SimpleNamespace(ids=ids, pack={'scenes': names}, strata=SimpleNamespace(labels=labels, masks=masks))
    ds, rng = [[] for _ in range(5)], np.random.default_rng(0)
    training = set(names[i] for i in train)
    with patch.object(source.fp, 'indices', return_value=None), patch.object(
            source.fp, 'query', return_value=None):
        for j, i in enumerate(ids):
            if i in selected:
                obs = SimpleNamespace(j=j, scene=names[i], old=None, raw=None, odom=None)
                source.sample_paths(d, obs, training, rng, ds)
    check(labels.used == masks.used == [i+k for i in windows for k in range(5)], 'Route target drift')
    check(all(len(part) == len(windows) for part in ds), 'Incomplete route horizons')
    return sum(len(part) for part in ds)


def probe_windows(pack, names, tokens, anchors, checks, hist):
    """Use the live window and subset readers with independent membership."""
    from tools.eval import outer_camera_v147 as source
    previous = {}
    for shard in read(ROOT/'v131_inputs.json')['shards']:
        if shard['phase'] != 'train':
            continue
        block = source.ar.open_shard(source.ar.ROOT, shard)
        for j, token in enumerate(block['token']):
            i = anchors[shard['start']+j]
            check(token == tokens[i], 'Wrong anchor token')
            for k in range(5):
                pair = digest(block['gt'][j, k].byte().numpy()), digest(block['mask'][j, k].bool().numpy())
                check(pair == checks[i+k], 'Window target mismatch')
            if i-1 in previous:
                check(digest(block['rgb'][j, 0].numpy()) == previous[i-1], 'Historical RGB mismatch')
            previous[i] = digest(block['rgb'][j, 1].numpy())
        del block
    bank = source.ar.Windows(pack, 'train', verify=False)
    check(bank.ids == anchors and sorted(previous) == anchors, 'Missing train windows')
    rows = []
    for fold in PAIRS:
        split = partition(names, anchors, fold)
        train, active, held, test = split
        weight = torch.from_numpy(occupied_weights(hist[train]))
        sub = source.Subset(bank, active, train, weight)
        check(sorted(sub.rows) == active and sorted(sub.depth) == sorted(tokens[i] for i in active)
              and sub.foreground is None, 'Unexpected subset keys')
        for i in test:
            try:
                sub.batch([i])
            except KeyError:
                pass
            else:
                raise ValueError('Held RGB window available through subset')
            try:
                sub.frame(tokens[i], None, None, None)
            except ValueError:
                pass
            else:
                raise ValueError('Held depth available through subset')
        n_routes = probe_route_guard(split, names)
        rows.append(dict(fold=fold, train_frames=len(train), training_anchors=len(active),
                         held_frames=len(held), held_anchors=len(test), denied_rgb=len(test),
                         denied_depth=len(test), route_target_groups=n_routes,
                         finetune_target_groups=len(active)*5, batches_per_epoch=(len(active)+3)//4,
                         last_batch=(len(active)-1)%4+1, held_rows=len(held)+4*len(test)))
    return rows


def run(out):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names, tokens, anchors = chronology(RAW)
    hist, checks = target_bank(RAW, names, tokens)
    ids = sorted(checks)
    pack = load(BASE/'v86_rgb.pt')
    check(pack['scenes'] == names and [Path(p).parent.name for p in pack['gt_paths']] == tokens,
          'Cached frame order')
    partial = {k: pack[k] for k in ('scenes', 'gt_paths', 'has_prev')}
    del pack
    cache = load(BASE/'v106_teacher.pt')
    check(cache['train'] == ids and cache['tokens'] == [tokens[i] for i in ids],
          'Teacher order')
    del cache
    files = [BASE/'v86_rgb.pt', BASE/'v106_teacher.pt', BASE/'student_backbone.npz',
             RAW.parents[1]/'flashocc-r50-256x704.pth', ROOT/'v131_inputs.json']
    hashes = {str(p): sha(p) for p in files}
    check(hashes['experiment_reports/v131_inputs.json'] == read(ROOT/'v131_audit.json')['input_manifest'],
          'Unexpected window manifest')
    origins, support, classes = [], [], []
    for fold in PAIRS:
        split = partition(names, anchors, fold)
        train, active, held, test = split
        for seed in (0, 1):
            origins.append(verify_origin(fold, seed, split, names, hist, hashes))
        for c in range(17):
            classes.append(dict(fold=fold, class_id=c, name=LABELS[c], train_gt=hist[train, c].sum(),
                                train_anchors_gt=hist[active, c].sum(),
                                train_windows_with_gt=int((hist[active, c] > 0).sum()),
                                held_gt=hist[held, c].sum(),
                                held_future_gt=sum(hist[np.array(test)+k, c].sum() for k in range(1, 5))))
        for i in ids:
            support.append(dict(fold=fold, frame=i, scene=names[i], token=tokens[i],
                                role='fit' if i in train else 'held', anchor=int(i in anchors),
                                prev=i-1 if i and names[i-1] == names[i] else '',
                                target_end=i+4 if i in anchors else '', visible=hist[i].sum(),
                                label_sha=checks[i][0], mask_sha=checks[i][1]))
    print('Verified all six v130 spatial fits and each ordered training update.', flush=True)
    probes = probe_windows(partial, names, tokens, anchors, checks, hist)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'partitions.csv', probes)
    save(out/'frames.csv', support)
    save(out/'classes.csv', classes)
    save(out/'origins.csv', origins)
    (out/'sources.json').write_text(json.dumps(dict(hashes=hashes, frames=len(ids), anchors=len(anchors),
        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024), indent=2)+'\n')
    print(probes)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'v154_sources')
    run(parser.parse_args().out)
