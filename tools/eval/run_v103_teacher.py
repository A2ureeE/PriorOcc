"""Queue the paired v9.0 teacher experiment. Preview with --list before running."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import run_v95


CASES = {'v103_early': 'Real_v90_early', 'v103_add': 'Real_v103_add',
         'v103_fill': 'Real_v103_fill', 'v103_correct': 'Real_v103_correct'}
ROOT = Path('experiment_reports')
WEIGHTS = Path('work_dirs/v103_geometry')
TRAIN = Path('work_dirs/mini_aligned.pt')
RGB = Path('work_dirs/v86_rgb.pt')
CURVE = ROOT / 'v103_curve.csv'
SEEDS = (0, 1)


def csv_rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def references(root):
    refs = ['v90_early', 'v96_both', 'v98_layout']
    paired = root / 'v101_joint/paired.csv'
    required = ['v101_assign/metrics.csv', 'v101_assign/counts.csv.gz',
                'v101_assign_motion/motion.csv', 'v101_assign_rgb/fixed_flux/timings.csv',
                *(f'v101_assign/Real_v101_assign_{s}.json' for s in SEEDS)]
    if (paired.is_file() and all((root / name).is_file() for name in required)
            and any(r.get('run') == 'v101_assign' and r.get('method') == 'fixed_flux'
                    for r in csv_rows(paired))):
        refs.append('v101_assign')
    return refs


def checkpoints(model):
    return [WEIGHTS / f'{model}_{seed}.pth' for seed in SEEDS]


def stages(experiment='v103'):
    if experiment != 'v103':
        raise ValueError('Only the v103 schedule is supported')
    yield 'train', ['eval_real_nuscenes_v7.py', '--fold', 5, '--first-seed', 0, '--n-seeds', 2,
                    '--epochs', 6, '--lr', .001, '--variants', *CASES.values(),
                    '--cache', TRAIN, '--save-dir', WEIGHTS, '--csv', ROOT / 'v103_geometry_train.csv',
                    '--curve', CURVE]
    yield 'curve', ['report_teacher_curve.py', CURVE, '--out', ROOT / 'v103_curve_report']
    for key, model in CASES.items():
        folder = ROOT / key
        weights = checkpoints(model)
        route = folder / f'{model}_0.json'
        yield key + '_fit', ['forecast_paths.py', *weights, '--cache', TRAIN, '--out', folder,
                             '--methods', 'current', 'dual', 'flux', '--with-fixed', '--ego', 'acceleration']
        yield key + '_rgb', ['stream_priorocc.py', '--checkpoint', weights[0], '--routes', route,
                             '--cache', RGB, '--method', 'all_paths', '--out', ROOT / (key+'_rgb')]
        yield key + '_motion', ['audit_path_motion.py', *weights, '--cache', RGB, '--paths', folder,
                                '--out', ROOT / (key+'_motion')]
    yield 'manifest', ['check_student_manifest.py', *(p for m in CASES.values() for p in checkpoints(m)),
                       '--cache', RGB, '--out', ROOT / 'v103_manifest.json']
    for key, model in CASES.items():
        yield key + '_end', ['bench_live_prior.py', '--mode', 'rgb', '--cache', RGB,
                             '--checkpoint', checkpoints(model)[0], '--routes', ROOT / key / f'{model}_0.json',
                             '--out', ROOT / (key+'_end_rgb.json')]
    # Use the fresh no-teacher rerun as the denominator for every comparison.
    paths = [ROOT / run for run in (*CASES, *references(ROOT))]
    fixed = [p / 'fixed_flux' for p in paths]
    yield 'report', ['report_priorocc_joint.py', *paths, '--out', ROOT / 'v103_joint', '--leave-one-out']
    yield 'classes', ['decompose_priorocc_iou.py', *fixed, '--out', ROOT / 'v103_iou.csv']
    yield 'geometry', ['audit_geometry_change.py', *fixed, '--out', ROOT / 'v103_geometry_change']
    yield 'compare', ['run_v103_teacher.py', '--compare', ROOT / 'v103_joint/paired.csv']


def motion(root, run, support):
    groups = {}
    for row in csv_rows(root / f'{run}_motion/motion.csv'):
        if row['method'] != 'fixed_flux' or float(row['seconds']) != 2.:
            continue
        name = {4: 'car', 7: 'ped'}[int(row['class'])]
        key = '_'.join([name, row['attribute'], row['subset']])
        counts = int(row['boxes']), int(row['voxels'])
        seed = int(row['seed'])
        by_seed = groups.setdefault(key, {})
        if counts != support.setdefault(key, counts) or seed in by_seed:
            raise ValueError(f'Unpaired motion counts in {run}: {key}')
        by_seed[seed] = float(row['same_class_pct'])
    if (len(groups) != 9 or set(groups) != set(support)
            or any(set(values) != set(SEEDS) for values in groups.values())):
        raise ValueError(f'Incomplete moving and stationary regions in {run}')
    return {'sec2_'+k: mean(values.values()) for k, values in sorted(groups.items())}


def timing(root, run, model, required=CASES, live_aliases=None):
    rows = csv_rows(root / f'{run}_rgb/fixed_flux/timings.csv')
    warm = [float(r['ms']) for r in rows[5:] if int(r['length']) == 3]
    if len(rows) != 162 or not warm:
        raise ValueError(f'Incomplete replay in {run}')
    result = dict(input='RGB+cached_prior' if run == 'v98_layout' else 'RGB',
                  stream_ms=median(warm), stream_p90_ms=quantiles(warm, n=10, method='inclusive')[8],
                  stream_peak_mib=max(float(r['peak_mib']) for r in rows),
                  jpeg_ms=None, jpeg_p90_ms=None, jpeg_peak_mib=None)
    live = root / ('v97_end_rgb.json' if run == 'v90_early' else run+'_end_rgb.json')
    if live_aliases and run in live_aliases:
        live = root / live_aliases[run]
    if run in required or live.is_file():
        record = json.loads(live.read_text())
        route = json.loads((root / run / f'{model}_0.json').read_text())
        if (record['model'] != model or record['mode'] != 'rgb' or record['seed'] != 0
                or record['checkpoint_sha256'] != route['sha256']):
            raise ValueError(f'Unmatched JPEG replay for {run}')
        result.update(jpeg_ms=record['latency']['median_ms'], jpeg_p90_ms=record['latency']['p90_ms'],
                      jpeg_peak_mib=record['peak_allocated_mib'])
    return result


def compare(paired, cases=CASES, control='v103_early', experiment='v103', live_aliases=None):
    """Join already verified fixed_flux rows with matched motion and cost reports."""
    root = paired.parent.parent
    fixed = [row for row in csv_rows(paired) if row['method'] == 'fixed_flux']
    models = {r['run']: r['model'] for r in fixed}
    if len(models) != len(fixed) or control not in cases or any(models.get(k) != m for k, m in cases.items()):
        raise ValueError('Expected each variant and its matched baseline exactly once')
    baseline = next(r for r in fixed if r['run'] == control)
    rows, support = [], {}
    for r in fixed:
        run = r['run']
        changes = {'delta_'+k: float(r[k])-float(baseline[k]) for k in
                   ('miou3d', 'miou4d', 'geo_3d', 'geo_4d', 'dynamic8_3d', 'dynamic8_4d')}
        rows.append({**r, **changes, **motion(root, run, support),
                     **timing(root, run, r['model'], cases, live_aliases)})
    with (root / (experiment+'_compare.csv')).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--experiment', choices=('v103',), default='v103')
    cli.add_argument('--start', default='train')
    cli.add_argument('--log', type=Path)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--list', action='store_true')
    mode.add_argument('--compare', type=Path, help='Aggregate existing fixed_flux outputs only')
    args = cli.parse_args(argv)
    if args.compare is not None:
        compare(args.compare)
    else:
        run_v95.run(args, stages)


if __name__ == '__main__':
    main()
