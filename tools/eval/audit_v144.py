"""Independent, paired count checks for RGB fine tuning and the streaming controls.

Read only frame-level confusion matrices, per-scene motion counts, metadata and
frame timings. Numeric outputs are percentages or percentage points. There is
no estimation from already averaged headline metrics and no fitted parameter.
"""
from argparse import ArgumentParser
import csv
import gzip
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

ROOT = Path('experiment_reports')
SCENES = ('scene-0103', 'scene-0553', 'scene-0796', 'scene-0916')
STARTS = (39, 79, 202, 242)
LENGTHS = (40, 41, 40, 41)
MODES = ('before', 'locked', 'open', 'teacher')
REFIT = ('original', 'current', 'ii', 'cc', 'ci', 'frozen', 'winner', 'upper')
CLASSES = ('others', 'barrier', 'bicycle', 'bus', 'car', 'construction_vehicle',
           'motorcycle', 'pedestrian', 'traffic_cone', 'trailer', 'truck',
           'driveable_surface', 'other_flat', 'sidewalk', 'terrain', 'manmade',
           'vegetation', 'free')
GROUPS = dict(all17=tuple(range(17)), no_ground=(*range(11), 15, 16),
              objects=tuple(range(11)), dynamic8=(2, 3, 4, 5, 6, 7, 9, 10),
              large_vehicles=(3, 4, 10), small4=(2, 6, 7, 8), small6=(0, 1, 2, 6, 7, 8),
              no_ground_or_large=(0, 1, 2, 5, 6, 7, 8, 9, 15, 16),
              ground=(11, 12, 13, 14), geometry=(17,))
KEYS = tuple((s, first+j, first+j+k, k)
             for s, first, n in zip(SCENES, STARTS, LENGTHS) for j in range(n)
             for k in range(5 if 2 <= j < n-4 else 1))
INDEX = {key: i for i, key in enumerate(KEYS)}
SCENE = np.array([SCENES.index(s) for s, *_ in KEYS])
STEP = np.array([key[-1] for key in KEYS])
COMMON = np.array([a-STARTS[SCENES.index(s)] < 40 for s, a, _, _ in KEYS])
LABELS = [f'gt{i}_pred{j}' for i in range(18) for j in range(18)]


def save(path, rows):
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def rounded(x):
    return round(float(x), 8)


def source_paths():
    for mode in MODES:
        yield f'v131_{mode}', ROOT/'v131'/mode, ('fixed_flux',)
        yield f'v137_{mode}', ROOT/'v137'/mode/(mode+'_jpeg'), ('fixed_flux',)
        if mode in ('open', 'teacher'):
            yield f'v140_{mode}', ROOT/'v140'/mode/(mode+'_refit'), REFIT
    yield 'v142_open', ROOT/'v142/open/open_reuse', ('fixed_flux',)


def validate_truth(cm, expected=None, *, subset=False):
    """Validate GT marginals against every same-target occurrence and seed."""
    truth = cm.sum(-1)
    mask = COMMON if subset else np.ones(len(KEYS), bool)
    if np.any(cm < 0) or np.any(truth[:, mask].sum(-1) <= 0):
        raise ValueError('Negative counts or blank target')
    if not np.array_equal(truth[0], truth[1]):
        raise ValueError('Seed target disagreement')
    if expected is not None and not np.array_equal(truth[0, mask], expected[mask]):
        raise ValueError('Inconsistent camera-visible targets')
    if not subset:
        for j, (s, _, t, _) in enumerate(KEYS):
            if not np.array_equal(truth[0, j], truth[0, INDEX[s, t, t, 0]]):
                raise ValueError('Target histogram does not match current frame')
    return truth[0]


def load_counts(paths, methods, *, cpu=False):
    bank = {method: np.zeros((2, len(KEYS), 18, 18), np.int32) for method in methods}
    seen = set()
    for seed, path in enumerate(paths):
        with gzip.open(path/'counts.csv.gz', 'rt', newline='') as f:
            reader = csv.reader(f)
            prefix = (['scene', 'anchor', 'target', 'method', 'step', 'rgb_anchor'] if cpu else
                      ['seed', 'scene', 'anchor', 'target', 'method', 'step'])
            if next(reader) != prefix+LABELS:
                raise ValueError('Unexpected count schema')
            for row in reader:
                if cpu:
                    scene, a, t, method, k, rgb = row[:6]
                    s = SCENES.index(scene)
                    donor = int(a)-STARTS[s]+STARTS[s ^ 1]
                    if int(rgb) != (int(a) if method == 'real' else donor):
                        raise ValueError('Wrong intervention')
                    z = seed
                else:
                    z, scene, a, t, method, k = row[:6]
                    z = int(z)
                j = INDEX[scene, int(a), int(t), int(k)]
                key = method, z, j
                if key in seen or z not in (0, 1) or (cpu and not COMMON[j]):
                    raise ValueError('Duplicated or unexpected prediction')
                seen.add(key)
                bank[method][z, j] = np.asarray(row[6:], np.int32).reshape(18, 18)
    if len(seen) != len(methods)*2*(int(COMMON.sum()) if cpu else len(KEYS)):
        raise ValueError('Missing predictions')
    return bank


def to_scene(cm):
    out = np.zeros((2, 4, 5, 18, 18), np.int64)
    for z in range(2):
        np.add.at(out[z], (SCENE, STEP), cm[z])
    return out


def metric(cm):
    """Classes 0..16, then nonfree binary IoU. Empty unions count as zero."""
    tp = cm.diagonal(axis1=-2, axis2=-1)[..., :17]
    union = cm[..., :17, :].sum(-1)+cm[..., :, :17].sum(-2)-tp
    binary = cm[..., :17, :17].sum((-1, -2))
    support = cm.sum((-1, -2))-cm[..., 17, 17]
    return 100*np.concatenate((tp/union.clip(min=1), (binary/support.clip(min=1))[..., None]), -1)


def endpoints(values):
    """Input dimensions seed, step, class. Never pool horizons as voxels here."""
    return np.stack((values[:, 0], values[:, 1:].mean(1), values[:, 4]), 1)


def seed_rows(values):
    return (('mean', values.mean(0)), ('0', values[0]), ('1', values[1]))


def endpoint_row(x):
    return {k: rounded(v) for k, v in zip(('current', 'future', 'two_seconds'), x)}


def scores(name, cm):
    data = metric(cm.sum(1))
    for seed, array in seed_rows(data):
        for group, classes in GROUPS.items():
            step = array[:, classes].mean(-1)
            yield dict(run=name, seed=seed, group=group, current=rounded(step[0]),
                       future=rounded(step[1:].mean()), **{f't{i}': rounded(step[i]) for i in range(1, 5)})


def changes(x, y, mask):
    x, y = x[:, mask].astype(np.int64), y[:, mask].astype(np.int64)
    if not np.array_equal(x.sum(-1), y.sum(-1)):
        raise ValueError('GT disagreement')
    diff = np.abs(x-y).sum((-1, -2))
    if np.any(diff % 2):
        raise ValueError('Each changed count must be balanced')
    return dict(rows=diff.size, changed_rows=int((diff > 0).sum()),
                min_disagreements=int(diff.sum()//2), visible=int(x.sum()))


def fidelity(label, x, y, subset):
    mask = COMMON if subset else np.ones(len(KEYS), bool)
    a, b = x.copy(), y.copy()
    a[:, ~mask], b[:, ~mask] = 0, 0
    delta = (metric(to_scene(a).sum(1))-metric(to_scene(b).sum(1)))[..., :17].mean(-1)
    for seed, d in seed_rows(delta):
        ix = slice(None) if seed == 'mean' else [int(seed)]
        yield dict(comparison=label, seed=seed, **changes(a[ix], b[ix], mask),
                   **endpoint_row((d[0], d[1:].mean(), d[4])), max_step=rounded(np.abs(d).max()))


def retained_scenes():
    for n in (4, 3, 2, 1):
        for subset in combinations(range(4), n):
            yield subset, '+'.join(SCENES[i][-4:] for i in subset)


def sensitivity(name, a, b):
    """Delete scenes before recomputing all classes and their unions."""
    for keep, scope in retained_scenes():
        ac, bc = a[:, keep].sum(1), b[:, keep].sum(1)
        d = endpoints(metric(ac)-metric(bc))
        macro = d.mean(0)[:, :17]
        gt = ac[0, 0, :17].sum(-1)
        support_rank = np.argsort(-gt, kind='stable')
        groups = dict(GROUPS, no_top3_gt=tuple(support_rank[3:]),
                      no_top6_gt=tuple(support_rank[6:]))
        for group, classes in groups.items():
            for seed, v in seed_rows(d[..., classes].mean(-1)):
                yield dict(comparison=name, scenes=scope, n=len(keep), seed=seed, group=group,
                           **endpoint_row(v), excluded=','.join(str(c) for c in range(17)
                           if c not in classes))
        # Deliberately adversarial. Rank labels separately by paired delta at
        # each endpoint after deletion, using the mean across the two seeds.
        rank = np.argsort(-macro, axis=1, kind='stable')
        sorted_delta = np.take_along_axis(d[:, :, :17], rank[None], axis=-1)
        for k in (1, 3, 5, 8):
            for seed, v in seed_rows(sorted_delta[:, :, k:].mean(-1)):
                omitted = '|'.join(','.join(map(str, ix[:k])) for ix in rank)
                yield dict(comparison=name, scenes=scope, n=len(keep), seed=seed,
                           group=f'no_top{k}_gain', **endpoint_row(v), excluded=omitted)


def paired_swaps(name, a, b):
    """Swap entire scenes, including all horizons and seeds as a single block."""
    rows = []
    for flip in product((False, True), repeat=4):
        s = np.array(flip)[None, :, None, None, None]
        ac = np.where(s, b, a).sum(1)
        bc = np.where(s, a, b).sum(1)
        rows.append(endpoints(metric(ac)-metric(bc)).mean(0))
    for group, classes in GROUPS.items():
        diffs = np.array(rows)[..., classes].mean(-1)
        count = (diffs >= diffs[0]-1.e-12).sum(0)
        yield dict(comparison=name, group=group, **endpoint_row(diffs[0]),
                   current_ge=int(count[0]), future_ge=int(count[1]), two_seconds_ge=int(count[2]),
                   permutations=len(rows))


def exchange_effects(scene):
    """Evaluate both arms on identical rows before taking interaction contrasts."""
    sources = ('gpu_locked', 'gpu_open', 'cpu_locked_real', 'cpu_open_real',
               'cpu_locked_swap', 'cpu_open_swap')
    groups = {**GROUPS, **{CLASSES[c]: (c,) for c in range(17)}}
    for keep, scope in retained_scenes():
        if len(keep) == 2 and keep not in ((0, 1), (2, 3)):
            continue
        cells = {name: endpoints(metric(scene[name][:, keep].sum(1))) for name in sources}
        for group, classes in groups.items():
            by_seed = np.stack([cells[name][..., classes].mean(-1) for name in sources], -1)
            for seed, values in seed_rows(by_seed):
                for t, label in enumerate(('current', 'future', 'two_seconds')):
                    gpu, real, swap = values[t, 1::2]-values[t, ::2]
                    yield dict(scenes=scope, n=len(keep), group=group, seed=seed, endpoint=label,
                               **dict(zip(sources, map(rounded, values[t]))),
                               gain_gpu=rounded(gpu), gain_real=rounded(real), gain_swap=rounded(swap),
                               interaction=rounded(real-swap), replay_drift=rounded(real-gpu))


def errors(c, cm):
    hit = cm[c, c]
    missed = cm[c].copy()
    stray = cm[:, c].copy()
    missed[c] = stray[c] = 0
    def top(v):
        order = np.argsort(-v[:17], kind='stable')[:3]
        return '|'.join(f'{i}={v[i]}' for i in order if v[i])
    return dict(gt=int(cm[c].sum()), tp=int(hit), to_free=int(missed[17]),
                to_other=int(missed[:17].sum()), from_free=int(stray[17]),
                from_other=int(stray[:17].sum()), top_missed=top(missed), top_stray=top(stray))


def error_terms(a, b):
    """Exact symmetric attribution to the four signed error-count differences.

    IoU = TP/U, TP = GT - FN, U = GT + FP. Average the two orders of
    replacing TP and U. All contributions are on the scale of IoU points.
    """
    if not np.array_equal(a.sum(-1), b.sum(-1)):
        raise ValueError('Different support')
    def parts(cm):
        tp = cm.diagonal(axis1=-2, axis2=-1)[..., :17].astype(float)
        gt, pred = cm[..., :17, :].sum(-1), cm[..., :, :17].sum(-2)
        missed, stray = cm[..., :17, 17], cm[..., 17, :17]
        union = (gt+pred-tp).clip(min=1.)
        return tp, union, np.stack([missed, gt-tp-missed, stray, pred-tp-stray], -1)
    ta, ua, ea = parts(a)
    tb, ub, eb = parts(b)
    delta = eb-ea
    delta[..., :2] *= (50*(1/ua+1/ub))[..., None]
    delta[..., 2:] *= (50*(ta+tb)/(ua*ub))[..., None]
    np.testing.assert_allclose(delta.sum(-1), 100*(ta/ua-tb/ub), atol=1.e-12)
    return delta


def error_contributions(label, a, b):
    terms = endpoints(error_terms(a.sum(1), b.sum(1)))
    groups = {k: v for k, v in GROUPS.items() if k != 'geometry'}
    groups.update({CLASSES[c]: (c,) for c in range(17)})
    for group, classes in groups.items():
        for seed, values in seed_rows(terms[:, :, classes, :].mean(2)):
            for t, endpoint in enumerate(('current', 'future', 'two_seconds')):
                row = values[t]
                yield dict(comparison=label, group=group, seed=seed, endpoint=endpoint,
                           total=rounded(row.sum()), tp_change=rounded(row[:2].sum()),
                           fp_reduction=rounded(row[2:].sum()),
                           **dict(zip(('to_free', 'to_other', 'from_free', 'from_other'), map(rounded, row))))


def class_errors(name, cm):
    for group in (range(4), [0], [1], [2], [3]):
        by_step = cm[:, tuple(group)].sum(1)
        iou = endpoints(metric(by_step))
        scene = 'all' if len(group) == 4 else SCENES[group[0]]
        for t, label in enumerate(('current', 'future', 'two_seconds')):
            counts = (by_step[:, 0] if t == 0 else by_step[:, 1:].sum(1) if t == 1 else by_step[:, 4])
            for z in (0, 1):
                for c in range(17):
                    yield dict(run=name, scene=scene, seed=z, endpoint=label, class_id=c,
                               name=CLASSES[c], iou=rounded(iou[z, t, c]), **errors(c, counts[z]))


def timing(root):
    for z in (0, 1):
        rec = json.loads((root/f'times_{z}.json').read_text())
        rows = rec['rows']
        expected = [(a, bool(a-STARTS[SCENES.index(s)] >= 2)) for s, a, _, k in KEYS if k == 0]
        if [(r['id'], r['hot']) for r in rows] != expected or rec['seed'] != z:
            raise ValueError('Invalid warmup or input order')
        hot = np.array([r['elapsed_ms'] for r in rows if r['hot']])
        if not (len(hot) == 154 and np.isfinite(hot).all() and hot.min() > 0):
            raise ValueError('Invalid hot timing')
        rss = [rows[j-1]['host_mib']['RssAnon'] for j in (20, 162)]
        yield dict(run=root.name, seed=z, n=len(hot), median_ms=rounded(np.median(hot)),
                   p90_ms=rounded(np.percentile(hot, 90)), mean_ms=rounded(hot.mean()),
                   fps=rounded(1000/hot.mean()), anon20=rss[0], anon162=rss[1],
                   growth_mib=rss[1]-rss[0], peak_gpu_mib=rec['peak_mib'])


def parse_motion(roots, *, cpu=False):
    records = {}
    for z, path in enumerate(roots):
        with (path/'motion.csv').open() as f:
            for r in csv.DictReader(f):
                if not cpu and r['attribute'] != 'moving':
                    continue
                k = int(r['step']) if cpu else int(2*float(r['seconds']))
                key = (z if cpu else int(r['seed']), r['method'], r['scene'], k,
                       int(r['class']), r['subset'])
                if key in records or not 0 <= k <= 4:
                    raise ValueError('Invalid motion group')
                value = [int(r[item]) for item in ('boxes', 'voxels', 'same_class', 'nonfree')]
                if not (0 <= value[2] <= value[3] <= value[1] and 0 < value[0] <= value[1]):
                    raise ValueError('Invalid motion counts')
                records[key] = np.array([*value, float(r['box_avg_same_class_pct'])*value[0]])
    return records


def check_motion(records, methods, *, cpu=False):
    """Every method must have exactly the same visible boxes and sites."""
    baseline = methods[0]
    base = {k[2:]: tuple(v[:2]) for k, v in records.items() if k[:2] == (0, baseline)}
    for seed, name in product((0, 1), methods):
        if {k[2:]: tuple(v[:2]) for k, v in records.items() if k[:2] == (seed, name)} != base:
            raise ValueError('Motion support changes between methods')
        if not cpu:
            for s, k, c, sub in base:
                if s == 'all':
                    overall = records[seed, name, s, k, c, sub]
                    per_scene = [records.get((seed, name, scene, k, c, sub), np.zeros(5))
                                 for scene in SCENES]
                    np.testing.assert_allclose(overall, np.sum(per_scene, axis=0), rtol=1.e-11)
    return base


def motion_summary(run, records, methods):
    for c, k, m in product((4, 7), range(5), methods):
        for sub in (('target', 'entered', 'vacated') if k else ('target',)):
            for keep, scope in retained_scenes():
                if len(keep) == 2:
                    continue
                pooled = np.array([sum((records.get((z, m, SCENES[i], k, c, sub), np.zeros(5))
                                        for i in keep), np.zeros(5)) for z in range(2)])
                for seed, values in seed_rows(pooled):
                    boxes, n, hit, occ, rate = values
                    if not n:
                        continue
                    yield dict(run=run, method=m, scenes=scope, n_scenes=len(keep), seed=seed,
                               step=k, class_id=c, subset=sub, boxes=int(boxes), voxels=int(n),
                               same=hit, nonfree=occ, same_pct=rounded(100*hit/n),
                               nonfree_pct=rounded(100*occ/n), wrong_pct=rounded(100*(occ-hit)/n),
                               box_avg_pct=rounded(rate/boxes))


def run(out, camera=None):
    data, motion, times, support = {}, [], [], None
    truth = None
    for name, path, methods in source_paths():
        bank = load_counts([path], methods)
        for method, cm in bank.items():
            truth = validate_truth(cm, truth)
            data[name if len(bank) == 1 else name+'_'+method] = cm
        if 'v137' in name or 'v142' in name:
            times.extend(timing(path))
        if 'v140' in name:
            records = parse_motion([path])
            checked = check_motion(records, methods)
            if support is not None and support != checked:
                raise ValueError('Cross-student motion support differs')
            support = checked
            motion.extend(motion_summary(name, records, methods))
    checks = [(f'v137_{m}', f'v131_{m}') for m in MODES]
    checks += [('v142_open', 'v137_open'), ('v140_open_original', 'v137_open'),
               ('v140_teacher_original', 'v137_teacher')]
    contrasts = [(f'v131_{a}', f'v131_{b}') for a, b in
                 (('open', 'locked'), ('open', 'before'), ('locked', 'before'), ('teacher', 'open'))]
    for mode in ('open', 'teacher'):
        contrasts += [(f'v140_{mode}_{a}', f'v140_{mode}_{b}') for a, b in
                      (('ii', 'current'), ('original', 'ii'), ('original', 'upper'))]
    if camera:
        for mode in ('locked', 'open'):
            paths = [camera/f'{mode}_{z}' for z in (0, 1)]
            for z, path in enumerate(paths):
                rec = json.loads((path/'run.json').read_text())
                meta = json.loads((ROOT/f'v131/{mode}/Real_v96_both_{z}.json').read_text())
                if (rec['seed'], rec['mode'], rec['sha256']) != (z, mode, meta['sha256']):
                    raise ValueError('CPU replay identity')
            bank = load_counts(paths, ('real', 'swap'), cpu=True)
            for method, cm in bank.items():
                validate_truth(cm, truth, subset=True)
                data[f'cpu_{mode}_{method}'] = cm
            records = parse_motion(paths, cpu=True)
            checked = check_motion(records, ('real', 'swap'), cpu=True)
            expected = {key: value for key, value in support.items() if key[0] != 'all' and key[1]}
            if {k: v for k, v in checked.items() if k[1]} != expected:
                raise ValueError('Different CPU motion strata')
            motion.extend(motion_summary('cpu_'+mode, records, ('real', 'swap')))
            checks.append((f'cpu_{mode}_real', f'v137_{mode}'))
        contrasts += [('cpu_open_real', 'cpu_locked_real'), ('cpu_open_swap', 'cpu_locked_swap')]
    scene = {name: to_scene(cm) for name, cm in data.items()}
    out.mkdir(exist_ok=False, parents=True)
    save(out/'fidelity.csv', [r for a, b in checks for r in fidelity(
        a+'-'+b, data[a], data[b], a.startswith('cpu'))])
    save(out/'scores.csv', [r for name, cm in scene.items() for r in scores(name, cm)])
    save(out/'class_errors.csv', [r for name, cm in scene.items() if not name.startswith('v140')
         for r in class_errors(name, cm)])
    save(out/'error_contributions.csv', [r for a, b in contrasts
         for r in error_contributions(a+'-'+b, scene[a], scene[b])])
    save(out/'sensitivity.csv', [r for a, b in contrasts for r in sensitivity(a+'-'+b, scene[a], scene[b])])
    save(out/'swaps.csv', [r for a, b in contrasts for r in paired_swaps(a+'-'+b, scene[a], scene[b])])
    save(out/'motion.csv', motion)
    save(out/'timings.csv', times)
    if camera:
        for mode in ('locked', 'open'):
            common = data[f'v137_{mode}'].copy()
            common[:, ~COMMON] = 0
            scene['gpu_'+mode] = to_scene(common)
        save(out/'exchange.csv', list(exchange_effects(scene)))
    print('Validated', len(data), 'variants against the same current/future GT marginals.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'v144_audit')
    parser.add_argument('--camera', type=Path)
    args = parser.parse_args()
    run(args.out, args.camera)
