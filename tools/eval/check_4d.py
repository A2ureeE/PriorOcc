"""Compare raw scores on the same forecast anchors. No rounded-score ties."""
import json
import sys
from pathlib import Path

import numpy as np


P0 = [0.5, 1., 1.5, 2.]
LEGACY = [1., 2., 3.]
SHARED = [1., 2.]


VRU = (2, 6, 7)


def pedestrian_ranges(target, visible, prediction, resolution=.4):
    """Occ3D ego-centred horizontal distance. Only count pedestrian pairs."""
    valid = visible.astype(bool) & (target >= 0) & (target < 18)
    x, y, z = np.where(valid & ((target == 7) | (prediction == 7)))
    radius = resolution * np.hypot(x + .5 - target.shape[0]/2, y + .5 - target.shape[1]/2)
    group = np.searchsorted([20., 30.], radius, side='right')
    codes = group*324 + 18*target[x, y, z].astype(np.int64) + prediction[x, y, z]
    return np.bincount(codes, minlength=3*324).reshape(3, 18, 18)


def interface_histograms(target, visible, prediction):
    """Both sides of 6-connected true boundaries, never across unknown space."""
    seen = visible.astype(bool) & (target >= 0) & (target < 18)
    result = np.zeros((2, *target.shape), dtype=bool)
    for axis in range(target.ndim):
        left, right = [slice(None)] * target.ndim, [slice(None)] * target.ndim
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        l, r = tuple(left), tuple(right)
        diff = seen[l] & seen[r] & (target[l] != target[r])
        empty = (target[l] == 17) | (target[r] == 17)
        for region, boundary in zip(result, (diff & ~empty, diff & empty)):
            region[l] |= boundary
            region[r] |= boundary
    return np.stack([np.bincount(18 * target[m].astype(np.int64) + prediction[m],
                                 minlength=324).reshape(18, 18) for m in result])


def current_report(hist):
    """Disjoint 3D error counts on the camera mask. Rows are GT."""
    hist = np.asarray(hist, dtype=np.int64)
    if hist.shape != (18, 18):
        raise ValueError('Expected 17 occupied classes followed by free')
    tp = np.diag(hist)
    union = hist.sum(0) + hist.sum(1) - tp
    iou = np.divide(100. * tp, union, where=union > 0, out=np.full(18, np.nan))
    def group(selected):
        scores = iou[list(selected)]
        return float(np.nanmean(scores)) if np.isfinite(scores).any() else None
    hit = int(hist[:17, :17].sum())
    correct = int(tp[:17].sum())
    miss = int(hist[:17, 17].sum())
    false = int(hist[17, :17].sum())
    denom = hit + miss + false
    ped_tp = int(tp[7])
    support, predicted = int(hist[7].sum()), int(hist[:, 7].sum())
    ped = dict(iou=group([7]), precision=100.*ped_tp/predicted if predicted else None,
               recall=100.*ped_tp/support if support else None, tp=ped_tp,
               fp=predicted-ped_tp, fn=support-ped_tp,
               from_free=int(hist[17, 7]), to_free=int(hist[7, 17]))
    return dict(miou=group(range(17)), vru=group(VRU), static6=group(range(11, 17)),
                pedestrian=ped,
                binary_iou=100.*hit/denom if denom else None,
                occupied_recall=100.*hit/(hit + miss) if hit + miss else None,
                class_accuracy_at_hits=100.*correct/hit if hit else None,
                missed_occupied=miss, false_occupied=false, wrong_class=hit-correct,
                histogram=hist.tolist())


class VoxelAudit:
    """Same input, same current head. Include visible free space in both masks."""

    def __init__(self):
        self.hist = np.zeros((2, 3, 18, 18), dtype=np.int64)
        self.fixed = self.hurt = self.changed = 0

    def update(self, target, mask, off, full, swap):
        if np.any((full == 17) != (off == 17)) or np.any((swap == 17) != (off == 17)):
            raise ValueError('Height contrast changed binary occupancy')
        seen = mask.astype(bool) & (target >= 0) & (target < 18)
        occupied = seen & (target != 17)
        lo = np.where(occupied, target, 18).min(-1)
        hi = np.where(occupied, target, 0).max(-1)
        mixed = seen & (lo < hi)[..., None]
        delta = seen & (off != full)
        self.fixed += int((delta & (full == target)).sum())
        self.hurt += int((delta & (off == target)).sum())
        self.changed += int(delta.sum())
        for i, region in enumerate((seen, mixed)):
            base = target[region].astype(np.int64) * 18
            for j, prediction in enumerate((off, full, swap)):
                self.hist[i, j] += np.bincount(base + prediction[region], minlength=324).reshape(18, 18)

    def report(self):
        output = dict(changed=self.changed, fixed=self.fixed, hurt=self.hurt)
        for label, subset in zip(('all', 'mixed_columns'), self.hist):
            output[label] = {}
            for mode, hist in zip(('off', 'full', 'swap'), subset):
                tp = hist.diagonal()
                union = hist.sum(0) + hist.sum(1) - tp
                scores = np.divide(100. * tp, union, where=union > 0,
                                   out=np.full(18, np.nan))
                def mean(group):
                    values = scores[list(group)]
                    return float(np.nanmean(values)) if np.isfinite(values).any() else None
                output[label][mode] = dict(miou=mean(range(17)), vru=mean(VRU),
                                           scores=[float(s) if np.isfinite(s) else None
                                                   for s in scores[:17]])
        return output


def forecast_slots(predicted, labels, legacy_on_2s=False):
    """Select by seconds, never by slot number across different protocols."""
    predicted, labels = list(predicted), list(labels)
    if legacy_on_2s and predicted == LEGACY and labels == P0:
        times = SHARED
    elif not legacy_on_2s and predicted == labels and predicted in (P0, LEGACY):
        times = predicted
    else:
        raise ValueError(f'Incompatible prediction/label times: {predicted}, {labels}')
    return times, [(predicted.index(t), labels.index(t)) for t in times]


def full_run(row):
    # Archived reports predate metadata counts and used exactly 4,818 anchors.
    total = row.get('dataset_size', 4818 if 'horizons_sec' not in row else None)
    return row['samples'] > 0 and row['samples'] == total


def time_label(scores):
    return {3: 't/1/2s', 4: 't/1/2/3s', 5: 't/0.5/1/1.5/2s'}[len(scores)]


def paired(base, candidate):
    for key in ('samples', 'anchors', 'forecast_history'):
        if base[key] != candidate[key]:
            raise ValueError(f'Different evaluation protocol: {key}')
    old, new = (np.array(row['scores']) for row in (base, candidate))
    a, b = (list(r.get('horizons_sec', LEGACY)) for r in (base, candidate))
    if (a not in (P0, LEGACY, SHARED) or b not in (P0, LEGACY, SHARED)
            or old.shape != (len(a) + 1, 17) or new.shape != (len(b) + 1, 17)):
        raise ValueError('Invalid score shape or forecast times')
    if a != b:
        if a != SHARED or b != P0:
            raise ValueError('Incompatible forecast horizons')
        print('Legacy comparison restricted to current, +1 s and +2 s.')
        new = new[[0] + [1 + b.index(t) for t in a]]
    return old, new


def paired_pool(base, candidate):
    if base.get('pool_policy') != 'dense' or candidate.get('pool_policy') not in (
            'compact', 'joint', 'bounded'):
        raise ValueError('Use dense reference and one profiled candidate')
    return paired_profile(base, candidate, 'pool_policy')


def paired_ground(base, candidate):
    if (base.get('ground_policy') != 'base' or candidate.get('ground_policy') not in (
            'along', 'across', 'context', 'local', 'reverse')
            or base.get('pool_policy') or candidate.get('pool_policy')):
        raise ValueError('Use a plain base and one ground policy')
    if not base.get('protected_digest') or base['protected_digest'] != candidate.get('protected_digest'):
        raise ValueError('Missing digest or changed prediction outside road/sidewalk')
    report = paired_profile(base, candidate, 'ground_policy')
    for row in report['horizons']:
        delta = row['class_delta']
        if any(d not in (0, None) for i, d in enumerate(delta) if i not in (11, 13)):
            raise ValueError('A protected class score changed')
        row.update(road_delta=delta[11], sidewalk_delta=delta[13])
    return dict(report, identical_outside_ground=True)


def paired_profile(base, candidate, policy):
    """Check what changed in accuracy, output labels, latency and peak allocation."""
    for key in ('config', 'checkpoint', 'params', 'samples', 'anchors', 'current_only',
                'dataset_size', 'forecast_history', 'horizons_sec', 'timed_samples', 'warmup',
                'gpu', 'torch_version'):
        if key not in base or key not in candidate or base[key] != candidate[key]:
            raise ValueError('Different profiling protocol: ' + key)
    if base['timed_samples'] <= 0 or base['warmup'] + base['timed_samples'] != base['samples']:
        raise ValueError('Incomplete timed sample set')
    if not all(row.get('prediction_digest') for row in (base, candidate)):
        raise ValueError('Missing prediction digest')
    horizons = [0., *base['horizons_sec']]
    old, new = (np.asarray(row['scores'], dtype=float) for row in (base, candidate))
    if old.shape != (len(horizons), 17) or old.shape != new.shape:
        raise ValueError('Need 17-class IoUs at each matching horizon')
    identical = base['prediction_digest'] == candidate['prediction_digest']
    if identical and not np.array_equal(old, new, equal_nan=True):
        raise ValueError('Identical predictions scored differently')
    result = dict(candidate=candidate[policy], full=full_run(base),
                  identical_labels=identical, samples=base['samples'], horizons=[])
    for t, a, b in zip(horizons, old, new):
        delta = b - a
        missing = np.flatnonzero(~np.isfinite(delta)).tolist()
        result['horizons'].append(dict(
            seconds=t, before=float(a.mean()) if not missing else None,
            after=float(b.mean()) if not missing else None,
            miou_delta=float(delta.mean()) if not missing else None,
            missing=missing, dropped=np.flatnonzero(delta < 0).tolist(),
            class_delta=[float(x) if np.isfinite(x) else None for x in delta]))
    for key in ('p50_ms', 'p95_ms', 'peak_mib'):
        a, b = base[key], candidate[key]
        if not all(x is not None and np.isfinite(x) and x > 0 for x in (a, b)):
            raise ValueError('Missing profile: ' + key)
        result[key] = dict(before=a, after=b, change_pct=100*(b/a - 1))
    if base['current_only'] and base.get('scene_histograms') and candidate.get('scene_histograms'):
        if len(base['scene_histograms']) > 1:
            paired_stats = paired_current(base, candidate)
            result['miou_ci95'] = paired_stats['metrics']['miou']['scene_ci95']
            result['non_regression'] = paired_stats['non_regression']
    return result


def paired_current(base, candidate, draws=4096):
    """Pair current-only reports by anchor and bootstrap entire driving scenes."""
    for field in ('samples', 'anchors', 'forecast_history', 'dataset_size'):
        if field not in base or field not in candidate or base[field] != candidate[field]:
            raise ValueError('Unmatched 3D evaluation field ' + field)
    if not all(row.get('current_only') and row.get('scene_histograms') for row in (base, candidate)):
        raise ValueError('Need two 3D reports with scene IDs')
    scenes = sorted(base['scene_histograms'])
    n = len(scenes)
    if n < 2 or scenes != sorted(candidate['scene_histograms']):
        raise ValueError('Need at least two identical scene sets to resample')
    weights = np.random.default_rng(2026).multinomial(n, np.full(n, 1./n), size=draws)
    weights = np.vstack((np.ones(n), weights))
    def score(row):
        h = np.array([row['scene_histograms'][key] for key in scenes], dtype=np.int64)
        if h.shape != (n, 18, 18) or np.any(h < 0) or not np.array_equal(
                h.sum(0), row['current_3d']['histogram']):
            raise ValueError('Invalid scene totals')
        tp = h.diagonal(axis1=1, axis2=2)[:, :17]
        union = (h.sum(1) + h.sum(2))[:, :17] - tp
        occupied = h[:, :17, :17].sum((1, 2))
        seen = h.sum((1, 2)) - h[:, 17, 17]
        numerator = weights @ np.column_stack((tp, occupied, tp[:, 7], tp[:, 7]))
        denom = weights @ np.column_stack((union, seen, h[:, :, 7].sum(1), h[:, 7, :].sum(1)))
        iou = np.divide(100.*numerator, denom, out=np.full_like(denom, np.nan), where=denom > 0)
        def average(cols):
            values = iou[:, cols]
            support = np.isfinite(values).sum(1)
            return np.nansum(values, 1) / np.where(support, support, np.nan)
        return h.sum(-1), dict(miou=average(slice(17)), binary_iou=iou[:, 17],
                               static6=average(slice(11, 17)), vru=average(list(VRU)),
                               mobile=average([2, 3, 4, 5, 6, 7, 9, 10]),
                               pedestrian=iou[:, 7], car=iou[:, 4], truck=iou[:, 10],
                               pedestrian_precision=iou[:, 18], pedestrian_recall=iou[:, 19],
                               **{f'class_{i}': iou[:, i] for i in range(17)})
    labels, old = score(base)
    other_labels, new = score(candidate)
    if not np.array_equal(labels, other_labels):
        raise ValueError('Mismatched ground truth by scene')
    result = dict(scenes=n, samples=base['samples'], full=full_run(base) and full_run(candidate),
                  draws=draws, metrics={})
    for name in old:
        delta = new[name] - old[name]
        valid = delta[1:][np.isfinite(delta[1:])]
        if np.isfinite(delta[0]):
            result['metrics'][name] = dict(
                before=float(old[name][0]), after=float(new[name][0]), delta=float(delta[0]),
                valid_draws=len(valid),
                scene_ci95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None)
    # A better average cannot authorize a regression in one class. Keep a
    # separate conservative screen for paired scene-to-scene variability.
    keys = [f'class_{i}' for i in range(17)] + [
        'binary_iou', 'pedestrian_precision', 'pedestrian_recall']
    delta = np.column_stack([new[k] - old[k] for k in keys])
    dropped = [k for k, d in zip(keys, delta[0]) if d < 0]
    missing = [k for k, d in zip(keys, delta[0]) if not np.isfinite(d)]
    unsupported = np.flatnonzero(labels[:, :17].sum(0) == 0).tolist()
    gains = all(new[k][0] > old[k][0] for k in ('pedestrian', 'vru', 'mobile', 'miou'))
    passed = bool(result['full'] and gains and not (dropped or missing or unsupported))
    worst = delta[1:].min(1)
    tail = float(np.quantile(worst, .05)) if draws and np.isfinite(worst).all() else None
    result['non_regression'] = dict(dropped=dropped, missing=missing, unsupported=unsupported,
                                    point_pass=passed, worst_delta_p05=tail,
                                    robust_pass=passed and tail is not None and tail >= 0.)
    return result


def compare_vru(base, candidate):
    """Unrounded class changes at the exact same times and anchors."""
    old, new = paired(base, candidate)
    rows = []
    for t, a, b in zip([0.] + list(base['horizons_sec']), old, new):
        delta = b[list(VRU)] - a[list(VRU)]
        rows.append(dict(time=t, ep10=a[list(VRU)].tolist(), next=b[list(VRU)].tolist(),
                         delta=delta.tolist(), vru_delta=float(delta.mean()),
                         miou_delta=float((b-a).mean())))
    return rows


def surface_counts(pred, gt, visible):
    """Count missed static interiors and false fills on fixed GT denominators.

    An interior has visible same-class neighbors on opposite sides of at
    least one axis. Count each voxel once, independently of the predictions.
    """
    visible = visible.astype(bool)
    static = visible & (gt >= 11) & (gt <= 16)
    interior = np.zeros_like(static)
    for axis in range(3):
        a, known, acc = (np.moveaxis(v, axis, 0) for v in (gt, static, interior))
        acc[1:-1] |= (known[:-2] & known[1:-1] & known[2:] &
                      (a[:-2] == a[1:-1]) & (a[1:-1] == a[2:]))
    boundary = static & ~interior
    empty = visible & (gt == 17)
    return np.array([np.count_nonzero(v) for v in (
        interior & (pred == 17), interior, empty & (pred != 17), empty,
        boundary & (pred != gt), boundary)], dtype=np.int64)


def guard_study(base, candidate):
    old, new = paired(base, candidate)
    print_deltas('guard minus height', old, new)
    counts = np.array([r['surface_counts'] for r in (base, candidate)]).reshape(2, 3, 2)
    if not np.array_equal(counts[0,:,1], counts[1,:,1]) or (counts[:,:,1] <= 0).any():
        raise ValueError('Missing or unmatched GT counts')
    errors = 100 * counts[:,:,0] / counts[:,:,1]
    print('current interior-to-free / free-to-occupied / remaining static errors (%)')
    print('height', errors[0], 'guard', errors[1])
    if not (full_run(base) and full_run(candidate)):
        print('Screening subset only. Evaluate the entire matched split.')
        return None
    delta = new - old
    passed = bool(np.isfinite(delta).all() and delta[0].mean() > 0
                  and delta[0,11:].mean() > 0 and (delta[1:].mean(1) >= 0).all()
                  and (delta[:,[2,3,4,5,6,7,9,10]].mean(1) >= 0).all()
                  and candidate['params'] <= base['params']
                  and (errors[1] <= errors[0]).all() and errors[1,0] < errors[0,0])
    print('V5 vs V4 full comparison:', 'PASS' if passed else 'FAIL')
    return passed


def diagnose(full, baseline, shifted, no_direct, ego_only):
    for name, other in [('ep10', baseline), ('shifted', shifted),
                        ('no_direct', no_direct), ('ego_only', ego_only)]:
        if name != 'ep10' and (full['checkpoint'] != other['checkpoint'] or not other[name]):
            raise ValueError(f'Wrong control or checkpoint for {name}')
        old, new = paired(other, full)
        if name in ('no_direct', 'ego_only') and not np.allclose(old[0], new[0], equal_nan=True):
            print('WARNING: current IoUs changed in a forecast-only control', name)
        print_deltas('full minus ' + name, old, new)


def print_deltas(name, old, new):
    for group, cols in [('all', list(range(17))), ('mobile', [2,3,4,5,6,7,9,10]),
                        ('static6', list(range(11, 17))),
                        ('bike/moto/ped', [2,6,7])]:
        delta = new[:, cols] - old[:, cols]
        count = np.isfinite(delta).sum(1)
        mean = np.nansum(delta, axis=1) / np.where(count, count, np.nan)
        print(name, group, time_label(old), mean.round(4), 'classes', count)


def study(lite, surface, current, prior, global_view):
    for name, old, new in [('surface - lite', lite, surface),
                           ('current - surface', surface, current),
                           ('prior - current', current, prior),
                           ('prior - global', global_view, prior),
                           ('prior - lite', lite, prior)]:
        print_deltas(name, *paired(old, new))


def static_study(reports):
    full = reports['height']
    passed = True
    for name, other in reports.items():
        if name == 'height':
            continue
        if name in ('pooled', 'off') and (other['checkpoint'] != full['checkpoint']
                                         or other['height_control'] != name):
            raise ValueError('Height controls must use the same checkpoint')
        old, new = paired(other, full)
        print_deltas('height minus ' + name, old, new)
        delta = new[0] - old[0]
        print('current road/flat/sidewalk/terrain/manmade/vegetation', delta[11:].round(4))
        if name in ('ep10', 'v2', 'center'):
            passed &= bool(np.isfinite(delta).all() and delta.mean() > 0.
                           and delta[11:].mean() > 0. and full['params'] <= other['params'])
        if name in ('pooled', 'off') and not delta[11:].mean() > 0:
            print('No positive current static6 evidence against', name)
    if not full_run(full) or 'ep10' not in reports or 'v2' not in reports:
        print('Static screening only. No full current-frame conclusion.')
        return None
    if 'anchor' in reports and 'center' in reports:
        print_deltas('anchor minus center', *paired(reports['center'], reports['anchor']))
    print('Current overall + static6 accuracy and parameter gate:', passed)
    return passed


def tracks(reports):
    v2, full, off = [reports[k] for k in ('v2', 'track', 'off')]
    if off['checkpoint'] != full['checkpoint'] or not off['no_tracks']:
        raise ValueError('Motion control must disable tracks on the same checkpoint')
    if not np.allclose(off['scores'][0], full['scores'][0], atol=1.e-6, equal_nan=True):
        raise ValueError('Current scores changed in a future-only control')
    for name, other in reports.items():
        if other is full:
            continue
        if name == 'anonymous':
            if other['checkpoint'] != full['checkpoint'] or not other['anonymous_history']:
                raise ValueError('History label control must use the track checkpoint')
            if not np.allclose(other['scores'][0], full['scores'][0], atol=1.e-6, equal_nan=True):
                raise ValueError('History label control changed current occupancy')
        if name == 'shift' and (other['checkpoint'] != full['checkpoint'] or not other['shifted']):
            raise ValueError('Shifted control must use the track checkpoint')
        print_deltas('track minus ' + name, *paired(other, full))
    for name in ('ep10', 'v2', 'track'):
        if name in reports:
            row = reports[name]
            print(name, 'params,p50_ms,p95_ms,peak_mib', row['params'], row['p50_ms'],
                  row['p95_ms'], row['peak_mib'])
    if not full_run(full) or 'ep10' not in reports:
        print('Diagnostic only. Use compare 0 for the complete gate.')
        return None
    print('Precision and size vs V2')
    vs_v2 = compare(v2, full, require_speed=False)
    print('Precision, size and latency vs ep10')
    vs_ep10 = compare(reports['ep10'], full)
    return vs_ep10 and vs_v2


def compare(base, candidate, require_speed=True):
    old, new = paired(base, candidate)
    failed = []
    for group, cols in [('mIoU', list(range(17))),
                        ('mobile8', [2, 3, 4, 5, 6, 7, 9, 10]),
                        ('bike/moto/ped', [2, 6, 7])]:
        delta = new[:, cols].mean(1) - old[:, cols].mean(1)
        print(group, 'delta', time_label(old), delta.round(4), 'future mean', delta[1:].mean())
        if not np.isfinite(delta).all() or (delta < 0).any() or delta[1:].mean() <= 0:
            failed.append(group)
    if candidate['params'] > base['params']:
        failed.append('parameters')
    if require_speed and not (0 < candidate['p50_ms'] < base['p50_ms']):
        failed.append('median latency')
    if not (full_run(base) and full_run(candidate)):
        print('Screening subset only. Evaluate the entire matched split.')
        return False
    if failed:
        print('Failed:', ', '.join(failed))
    return not failed


if __name__ == '__main__':
    if sys.argv[1:2] in (['--paired-pool'], ['--paired-ground']):
        if len(sys.argv) != 4:
            sys.exit('Use ' + sys.argv[1] + ' BASE.json CANDIDATE.json')
        rows = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
        compare = paired_ground if sys.argv[1] == '--paired-ground' else paired_pool
        print(json.dumps(compare(*rows), indent=2))
        sys.exit(0)
    if sys.argv[1:2] == ['--paired-3d']:
        if len(sys.argv) != 4:
            sys.exit('Use --paired-3d BASE.json CANDIDATE.json')
        rows = [json.loads(Path(p).read_text()) for p in sys.argv[2:]]
        print(json.dumps(paired_current(*rows), indent=2))
        sys.exit(0)
    if sys.argv[1:2] == ['--vru']:
        base, candidate = (json.loads(Path(f).read_text()) for f in sys.argv[2:])
        print('Frames', base['samples'], 'full validation', full_run(base) and full_run(candidate))
        print('Next minus ep10, IoU points. t / bicycle / motorcycle / pedestrian / VRU / mIoU')
        for row in compare_vru(base, candidate):
            print(row['time'], np.round([*row['delta'], row['vru_delta'], row['miou_delta']], 4))
        sys.exit(0)
    if sys.argv[1:2] == ['--guards']:
        result = guard_study(*(json.loads(Path(p).read_text()) for p in sys.argv[2:]))
        sys.exit(1 if result is False else 0)
    if sys.argv[1:2] == ['--height']:
        rows = {Path(p).stem: json.loads(Path(p).read_text()) for p in sys.argv[2:]}
        sys.exit(1 if static_study(rows) is False else 0)
    if sys.argv[1:2] == ['--tracks']:
        reports = {Path(p).stem: json.loads(Path(p).read_text()) for p in sys.argv[2:]}
        result = tracks(reports)
        if result:
            print('Passed the internal full comparison for this run.')
        sys.exit(1 if result is False else 0)
    if sys.argv[1:2] in (['--diagnose'], ['--study']):
        run = study if sys.argv[1] == '--study' else diagnose
        run(*(json.loads(Path(p).read_text()) for p in sys.argv[2:]))
        sys.exit(0)
    base, candidate = (json.loads(Path(path).read_text()) for path in sys.argv[1:])
    if not compare(base, candidate):
        sys.exit(1)
    print('Passed the internal ep10 comparison for this run.')
