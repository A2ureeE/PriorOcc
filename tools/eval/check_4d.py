"""Compare raw scores on the same forecast anchors. No rounded-score ties."""
import json
import sys
from pathlib import Path

import numpy as np


def paired(base, candidate):
    for key in ('samples', 'anchors', 'forecast_history'):
        if base[key] != candidate[key]:
            raise ValueError(f'Different evaluation protocol: {key}')
    old, new = (np.array(row['scores']) for row in (base, candidate))
    if old.shape != (4, 17) or new.shape != old.shape:
        raise ValueError('Expected current and three future scores for 17 classes')
    return old, new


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
    if base['samples'] != 4818:
        print('Screening subset only. Full 4818 evaluation required.')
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
        print(name, group, 't/1/2/3s', mean.round(4), 'classes', count)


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
    if full['samples'] != 4818 or 'ep10' not in reports or 'v2' not in reports:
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
    if full['samples'] != 4818 or 'ep10' not in reports:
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
        print(group, 'delta t/1/2/3s', delta.round(4), 'future mean', delta[1:].mean())
        if not np.isfinite(delta).all() or (delta < 0).any() or delta[1:].mean() <= 0:
            failed.append(group)
    if candidate['params'] > base['params']:
        failed.append('parameters')
    if require_speed and not (0 < candidate['p50_ms'] < base['p50_ms']):
        failed.append('median latency')
    if base['samples'] != 4818:
        print('Screening subset only. Full 4818 evaluation required.')
        return False
    if failed:
        print('Failed:', ', '.join(failed))
    return not failed


if __name__ == '__main__':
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
