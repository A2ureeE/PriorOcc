"""Verify FlashOcc provenance or test exact CPU spatial refit across source revisions."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import spatial_outer_v130 as s
from tools.eval import summarize_motion_v130 as summary


def changes(previous, current):
    a, b = dict(previous), dict(current)
    left, right = a.pop('hashes'), b.pop('hashes')
    if a != b or left.keys() != right.keys():
        raise ValueError('Different training recipe or inputs')
    changed = {k:[left[k],right[k]] for k in left if left[k] != right[k]}
    if not all(k.endswith('.py') for k in changed):
        raise ValueError('Different data or teacher')
    return changed


def state_differences(previous, current):
    if previous.keys() != current.keys():
        raise ValueError('Unexpected state keys')
    differences = {}
    for key, value in previous.items():
        new = current[key]
        if value.shape != new.shape or value.dtype != new.dtype:
            raise ValueError('Tensor shape or type mismatch')
        if not torch.equal(value, new):
            differences[key] = (value.double()-new.double()).abs().max().item()
    return differences


def same_arrays(left, right):
    with np.load(left, allow_pickle=False) as a, np.load(right, allow_pickle=False) as b:
        return set(a.files) == set(b.files) and all(
            a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a.files)


def replay_temporal(root, out, skip_occupancy=False):
    """Recompute seed 0 fits with the newer path module, keeping each student fixed."""
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    d = s.m.load_data()
    reports = []
    for fold in s.m.FOLDS:
        reference = root/f'v130_spatial_{fold}_0'
        folder = out/fold
        folder.mkdir(exist_ok=False)
        old = json.loads((reference/'student.json').read_text())['protocol']
        current = s.protocol_for(d, fold, 0)
        diff = changes(old, current)
        s.probe.write_json(folder/'protocol.json', dict(current, argv=sys.argv))
        model = s.bench.RealV7BenchModel(s.probe.MODEL, d.pack['depth_w'], d.pack['depth_b'])
        model = s.restore_student(model, old, reference)
        heads, samples, v = s.m.motion_fit(d, model, [fold], 0, folder, set(current['train_scenes']))
        fixed, params = s.fit_paths(samples, 0)
        del samples
        s.probe.write_json(folder/'routes.json', params)
        tests = {file:s.probe.digest(folder/file) == s.probe.digest(reference/file)
                 for file in ('heads.json', 'routes.json', 'velocity.csv')}
        tests['velocity.npz'] = same_arrays(folder/'velocity.npz', reference/'velocity.npz')
        if not skip_occupancy:
            verification = s.m.evaluate(d, model, fixed, heads, v, folder)
            s.probe.write_json(folder/'checks.json', verification)
            tests['counts.npz'] = same_arrays(folder/'counts.npz', reference/'counts.npz')
            for name in ('frames.csv','regions.csv','metrics.csv'):
                tests[name] = s.probe.digest(folder/name) == s.probe.digest(reference/name)
            with gzip.open(reference/'tracks.csv.gz') as a, gzip.open(folder/'tracks.csv.gz') as b:
                tests['tracks.csv.gz'] = a.read() == b.read()
        record = dict(reference=str(reference), fold=fold, changed_sources=diff, identical=tests)
        s.probe.write_json(folder/'comparison.json', record)
        reports.append(record)
        print(fold, tests, round(time.monotonic()-start, 1), flush=True)
    same = all(all(record['identical'].values()) for record in reports)
    s.probe.write_json(out/'comparison.json', dict(results=reports, seed=0, identical=same,
                       occupancy=not skip_occupancy, seconds=time.monotonic()-start))
    if not same:
        raise ValueError('Temporal refit differs across source versions')


def encoder(out):
    pack = s.bench.input_cache(s.probe.CACHE, mmap=True)
    record = json.loads(Path('experiment_reports/v86_rgb_cache.json').read_text())
    report = s.verify_pretraining(pack)
    feature_hash = hashlib.sha256(memoryview(pack['feats'].numpy())).hexdigest()
    if (report['sha256'] != record['backbone_sha256'] or feature_hash != record['features_sha256']
            or sorted(pack) != record['keys'] or len(pack['feats']) != record['frames']):
        raise ValueError('Unexpected RGB data or backbone')
    source = s.probe.old.motion.source
    original = source.FrozenFlashOccBackbone(source.CKPT_PATH).state_dict()
    exported = source.FrozenFlashOccBackbone(s.BACKBONE).state_dict()
    if state_differences(original, exported):
        raise ValueError('Backbone tensor mismatch')
    report.update(encoder_state_keys_equal=len(original), cache_keys=sorted(pack), frames=len(pack['feats']),
                  features_sha256=feature_hash, feature_hash_matches_v86=True)
    s.probe.write_json(out, report)
    print(report, flush=True)


def replay(folder, out):
    """Replay a full six-epoch fit with the same training examples and compare tensors."""
    reference = json.loads((folder/'student.json').read_text())
    old = reference['protocol']
    if s.probe.digest(folder/'student.pth') != reference['sha256']:
        raise ValueError('Changed reference state')
    d = s.m.load_data()
    protocol = s.protocol_for(d, old['fold'], old['seed'])
    diff = changes(old, protocol)
    out.mkdir(parents=True, exist_ok=False)
    s.probe.write_json(out/'protocol.json', dict(protocol, argv=sys.argv))
    student = s.fit_student(d, protocol, out)
    original = torch.load(folder/'student.pth', weights_only=True, map_location='cpu')
    delta = state_differences(original, student.state_dict())
    a, b = [json.loads((root/'training.json').read_text()) for root in (folder,out)]
    fields = ('epoch', 'updates', 'loss', 'lr')
    schedules = [[[r[key] for key in fields] for r in summary.read_csv(root/'training.csv')]
                 for root in (folder,out)]
    same = (schedules[0] == schedules[1] and len(schedules[0]) == 6
            and all(a[key] == b[key] for key in ('weights', 'updates', 'parameters')))
    report = dict(reference=str(folder), changed_sources=diff, same_training=same, tensors=len(original),
                  differences=delta, identical=not delta and same, reference_sha256=reference['sha256'])
    s.probe.write_json(out/'comparison.json', report)
    print(report, flush=True)
    if not report['identical']:
        raise ValueError('Different fit across source versions')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--encoder', action='store_true')
    mode.add_argument('--replay', type=Path, help='Folder with completed student.pth and student.json')
    mode.add_argument('--temporal', type=Path, help='Root of the three original seed 0 spatial fits')
    parser.add_argument('--skip-occupancy', action='store_true', help='Only repeat velocity and route fits')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    s.m.initialize(0)
    if args.encoder:
        encoder(args.out)
    elif args.temporal:
        replay_temporal(args.temporal, args.out, args.skip_occupancy)
    else:
        replay(args.replay, args.out)
