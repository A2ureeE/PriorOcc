"""Recompute same-seed open/winner path exchanges from raw v155 counts."""
from argparse import ArgumentParser
import csv
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v144 as reference


MODES = ('open', 'winner')
CELLS = ('oo', 'ow', 'wo', 'ww')
SEEDS = (0, 1)


def scopes():
    all_ids = tuple(range(4))
    return [('all', all_ids)]+[(scene, (i,)) for i, scene in enumerate(reference.SCENES)]+[
        ('without_'+scene, tuple(j for j in all_ids if i != j))
        for i, scene in enumerate(reference.SCENES)]


def contrasts(x):
    """Two same-context changes, their mean, and a difference of differences."""
    oo, ow, wo, ww = x
    out = dict(zip(CELLS, x))
    out.update(delta=ww-oo, host_at_open=wo-oo, host_at_winner=ww-ow,
               head_at_open=ow-oo, head_at_winner=ww-wo,
               host=((wo-oo)+(ww-ow))/2, head=((ow-oo)+(ww-wo))/2,
               interaction=(ww-wo)-(ow-oo))
    if abs(out['delta']-out['host']-out['head']) > 1e-10:
        raise ValueError('Non-conserving decomposition')
    return {k: reference.rounded(v) for k, v in out.items()}


def metrics(cm):
    """Return percentages. Empty class unions contribute zero to the 17-way mean."""
    x = reference.metric(cm)
    correct = cm[..., :17, :17].sum((-1, -2))
    occupied = cm[..., :17, :].sum((-1, -2))
    predicted = cm[..., :, :17].sum((-1, -2))
    free = cm[..., 17, :].sum(-1)
    false_positive = cm[..., 17, :17].sum(-1)
    return dict(miou17=x[..., :17].mean(-1), dynamic8=x[..., reference.GROUPS['dynamic8']].mean(-1),
                no_truck=np.delete(x[..., :17], 10, axis=-1).mean(-1),
                geometry=x[..., 17], nonfree_recall=100*correct/occupied.clip(min=1),
                nonfree_precision=100*correct/predicted.clip(min=1),
                free_false_positive=100*false_positive/free.clip(min=1),
                predicted_nonfree=100*predicted/(free+occupied).clip(min=1),
                **{name: x[..., i] for i, name in enumerate(reference.CLASSES[:17])})


def endpoints(x):
    """The current measurement includes all frames. Only steps 1 through 4 enter future."""
    yield 'current', x[..., 0]
    yield 'future', x[..., 1:].mean(-1)
    for k in range(1, 5):
        yield str(.5*k), x[..., k]


def read_confusions(path, mode, seed, cells):
    received = set()
    with gzip.open(path/'counts.csv.gz', 'rt', newline='') as f:
        reader = csv.reader(f)
        if next(reader) != ['scene', 'anchor', 'target', 'readout', 'step']+reference.LABELS:
            raise ValueError('Wrong confusion schema')
        for scene, a, t, head, k, *values in reader:
            j = reference.INDEX[scene, int(a), int(t), int(k)]
            if head not in MODES or (head, j) in received:
                raise ValueError('Unexpected or duplicated head/frame')
            cells[mode[0]+head[0]][seed, j] = np.asarray(values, np.int64).reshape(18, 18)
            received.add((head, j))
    if len(received) != len(reference.KEYS)*2:
        raise ValueError('Incomplete development replay')


def add_motion(records, key, row):
    boxes, voxels, hits, occ, rate = row
    if (key in records or not 0 < boxes <= voxels or not 0 <= hits <= occ <= voxels
            or not 0 <= rate <= 100*boxes+1e-8):
        raise ValueError('Invalid motion denominator, totals or duplicated group')
    records[key] = row


def read_motion(path, mode, seed, records):
    with (path/'motion.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['readout'] not in MODES:
                raise ValueError('Unknown readout')
            key = (seed, mode[0]+r['readout'][0], r['scene'], int(r['step']),
                   int(r['class']), r['subset'])
            values = [int(r[k]) for k in ('boxes', 'voxels', 'same_class', 'nonfree')]
            values.append(float(r['box_avg_same_class_pct'])*values[0])
            add_motion(records, key, np.array(values))


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            value.update(block)
    return value.hexdigest()


def verify_inputs(controls, data_root, expected):
    manifest = controls/'v131_inputs.json'
    if expected != digest(manifest):
        raise ValueError('Unexpected manifest')
    records = [r for r in json.loads(manifest.read_text())['shards'] if r['phase'] == 'test']
    count, size = 0, 0
    for r in records:
        path = data_root/r['name']
        if (r['start'] != count or path.stat().st_size != r['bytes']
                or digest(path) != r['sha256']):
            raise ValueError('Inconsistent or out-of-order test shard')
        count += r['n']
        size += r['bytes']
    if count != 162:
        raise ValueError('Incomplete test shards')
    return dict(windows=count, shards=len(records), bytes=size, manifest=expected)


def load(root, controls):
    records, runs = {}, []
    data = {name: np.zeros((2, len(reference.KEYS), 18, 18), np.int64) for name in CELLS}
    for mode, seed in product(MODES, SEEDS):
        path = root/f'v155_{mode}_{seed}'
        meta = json.loads((path/'run.json').read_text())
        if ((meta['host'], meta['seed']) != (mode, seed) or meta['counts'] != [162]+[138]*4
                or meta['readout_checks'] <= 0):
            raise ValueError('Wrong replay identity')
        for trial in MODES:
            ref = controls/'v146/reference'/trial/f'Real_v96_both_{seed}.json'
            other = json.loads(ref.read_text())
            if (other['sha256'], other['windows']) != (meta['sha256'][trial], meta['windows']):
                raise ValueError('Replay differs from original matched checkpoint')
        runs.append(meta)
        read_confusions(path, mode, seed, data)
        read_motion(path, mode, seed, records)
    truth = None
    for x in data.values():
        truth = reference.validate_truth(x, truth)
    support = reference.check_motion(records, CELLS, cpu=True)
    return data, records, runs, support


def occupancy_rows(cells):
    # seed, cell, scene, step, ground truth, prediction
    cm = np.stack([reference.to_scene(cells[name]) for name in CELLS], axis=1)
    for scope, keep in scopes():
        pooled = cm[:, :, keep].sum(2)
        for metric, x in metrics(pooled).items():
            for endpoint, values in endpoints(x):
                for seed, rates in reference.seed_rows(values):
                    yield dict(scope=scope, seed=seed, endpoint=endpoint, metric=metric,
                               **contrasts(rates))


def pool(records, seed, cell, keep, k, c, part):
    return sum((records.get((seed, cell, reference.SCENES[i], k, c, part), np.zeros(5))
                for i in keep), np.zeros(5))


def motion_rows(records):
    for (scope, keep), k, c in product(scopes(), range(5), (4, 7)):
        for part in (('target', 'entered', 'vacated') if k else ('target',)):
            values = np.array([[pool(records, z, cell, keep, k, c, part) for cell in CELLS]
                               for z in SEEDS])
            boxes, n = values[0, 0, :2]
            if not n:
                continue
            if not np.all(values[..., :2] == values[0, 0, :2]):
                raise ValueError('Unequal motion support')
            for name, rate in [('same_class', 100*values[..., 2]/n),
                               ('nonfree', 100*values[..., 3]/n),
                               ('other_class', 100*(values[..., 3]-values[..., 2])/n),
                               ('box_avg_same', values[..., 4]/boxes)]:
                for seed, x in reference.seed_rows(rate):
                    yield dict(scope=scope, seed=seed, seconds=.5*k, class_id=c, subset=part,
                               metric=name, boxes=int(boxes), voxels=int(n), **contrasts(x))


def check_controls(root, cells, records, support):
    """Use the original common CPU prefix and the full GPU reference trajectories."""
    cpu = reference.load_counts([root/f'v144_exchange/open_{z}' for z in SEEDS],
                                ('real', 'swap'), cpu=True)['real']
    truth = cells['oo'][0].sum(-1)
    reference.validate_truth(cpu, truth, subset=True)
    comparisons = list(reference.fidelity('oo_minus_v144_cpu', cells['oo'], cpu, True))
    refs = reference.parse_motion([root/'v146'])
    expected = reference.check_motion(refs, MODES)
    if {key: value for key, value in expected.items() if key[0] != 'all'} != support:
        raise ValueError('Different tracked regions from v146')
    motion = []
    for name in MODES:
        cell = name[0]*2
        gpu = reference.load_counts([root/'v146/reference'/name], ('fixed_flux',))['fixed_flux']
        reference.validate_truth(gpu, truth)
        comparisons.extend(reference.fidelity(cell+'_minus_v146_gpu', cells[cell], gpu, False))
        for k, c, part in product(range(5), (4, 7), ('target', 'entered', 'vacated')):
            if k == 0 and part != 'target':
                continue
            cpu_counts = np.array([pool(records, z, cell, range(4), k, c, part) for z in SEEDS])
            gpu_counts = np.array([refs[z, name, 'all', k, c, part] for z in SEEDS])
            if not np.array_equal(cpu_counts[:, :2], gpu_counts[:, :2]):
                raise ValueError('Unexpected target region')
            for seed, diffs in reference.seed_rows(cpu_counts-gpu_counts):
                n = int(cpu_counts[0, 1])
                motion.append(dict(cell=cell, seed=seed, seconds=.5*k, class_id=c, subset=part,
                                   voxels=n, same_class=reference.rounded(100*diffs[2]/n),
                                   nonfree=reference.rounded(100*diffs[3]/n)))
    return comparisons, motion


def summarize(root, out, controls):
    data, records, runs, support = load(root, controls)
    if len({r['windows'] for r in runs}) != 1:
        raise ValueError('Inconsistent RGB manifest across hosts or seeds')
    verified = verify_inputs(controls, Path('work_dirs/v131_stable'), runs[0]['windows'])
    comparisons, motion_drift = check_controls(controls, data, records, support)
    scores = list(occupancy_rows(data))
    moved = list(motion_rows(records))
    out.mkdir(parents=True, exist_ok=False)
    reference.save(out/'scores.csv', scores)
    reference.save(out/'motion.csv', moved)
    reference.save(out/'controls.csv', comparisons)
    reference.save(out/'motion_drift.csv', motion_drift)
    sources = [Path('tools/eval')/(name+'.py') for name in (
        'paths_v155', 'summarize_paths_v155', 'camera_swap_v144', 'audit_v144',
        'forecast_paths', 'audit_path_motion', 'rgb_archive')]
    sources += [Path('projects/mmdet3d_plugin/models/model_utils')/(name+'.py') for name in (
        'priorocc_camera_core', 'priorocc_student_inputs')]
    info = dict(keys=len(reference.KEYS), motion_groups=len(support), inputs=verified,
                sources_at_summary={str(path): digest(path) for path in sources},
                peak_mib=max(r['peak_mib'] for r in runs), seconds=sum(r['seconds'] for r in runs),
                readout_checks=sum(r['readout_checks'] for r in runs), runs=runs)
    (out/'checks.json').write_text(json.dumps(info, indent=2)+'\n')
    for row in scores:
        if row['scope'] == 'all' and row['seed'] == 'mean' and row['metric'] == 'miou17':
            print(row)
    for row in moved:
        if (row['scope'] == 'all' and row['seed'] == 'mean' and row['seconds'] == 2
                and row['subset'] != 'target' and row['metric'] in ('same_class', 'nonfree')):
            print(row)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--controls', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v155_summary'))
    args = parser.parse_args()
    summarize(args.root, args.out, args.controls)
