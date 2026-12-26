"""Paired single-frame spatial curves across multiple teacher policies.

All IoUs are percentages. Delta columns are model minus the matched control
run. First passage is at a measured epoch, without interpolation. The
optional teacher cost is charged once per standalone run, never per epoch.
Validation time is reported separately and never added to training time.
"""
import argparse
import csv
from decimal import Decimal
import math
from pathlib import Path
from statistics import mean


BASE = 'Real_v90_early'
MODELS = (BASE, 'Real_v103_add', 'Real_v103_fill', 'Real_v103_correct')
SEEDS = (0, 1)
EPOCHS = range(1, 7)
PER_EPOCH = 242
METRICS = ('miou17', 'geo', 'ped')
FIELDS = ('model', 'seed', 'epoch', 'updates', 'train_s', 'eval_s', *METRICS)


def read(path, models=MODELS):
    """Permit interleaved runs. Each (model, seed) must be ordered and complete."""
    data = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = csv.DictReader(f, strict=True)
        header = rows.fieldnames or []
        if len(header) != len(FIELDS) or set(header) != set(FIELDS):
            raise ValueError(f'Expected unique columns {FIELDS}')
        for row in rows:
            if None in row or None in row.values():
                raise ValueError(f'Bad column count on line {rows.line_num}')
            model = row['model']
            seed, epoch, updates = (int(row[k]) for k in ('seed', 'epoch', 'updates'))
            key = model, seed, epoch
            if model not in models or seed not in SEEDS or epoch not in EPOCHS:
                raise ValueError(f'Unexpected model, seed or epoch {key}')
            if key in data:
                raise ValueError(f'Duplicate row {key}')
            if updates != PER_EPOCH * epoch:
                raise ValueError(f'Wrong update count {key}')
            previous = data.get((model, seed, epoch - 1))
            if epoch > 1 and previous is None:
                raise ValueError(f'Missing or out-of-order epoch before {key}')
            values = {k: float(row[k]) for k in ('train_s', 'eval_s', *METRICS)}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError(f'Nonfinite value {key}')
            if any(not 0 <= values[k] <= 100 for k in METRICS):
                raise ValueError(f'Expected IoU in percent {key}')
            elapsed = values['train_s'] - (previous['train_s'] if previous else 0.)
            if elapsed <= 0 or values['eval_s'] < 0:
                raise ValueError(f'Training time must increase and validation time be nonnegative {key}')
            data[key] = dict(**values, epoch_train_s=elapsed)
    missing = {(m, s, e) for m in models for s in SEEDS for e in EPOCHS} - data.keys()
    if missing:
        raise ValueError(f'Incomplete paired learning curves, missing {sorted(missing)}')
    return data


def budget(model, seconds, precompute, base_model=BASE):
    cost = 0. if model == base_model else precompute
    total = seconds + cost if cost is not None and seconds is not None else None
    return dict(precompute_s=cost, train_plus_precompute_s=total)


def averages(rows):
    return {k: mean(r[k] for r in rows) if all(r[k] is not None for r in rows) else None
            for k in rows[0]}


def first_passage(data, seed, precompute, models=MODELS):
    final = data[models[0], seed, EPOCHS[-1]]['miou17']
    threshold = float(Decimal(str(final)) * Decimal('.95'))
    for model in models:
        epoch = next((e for e in EPOCHS if data[model, seed, e]['miou17'] >= threshold), None)
        entry = data.get((model, seed, epoch), {})
        t = entry.get('train_s')
        if model == models[0]:
            base_epoch, base_time = epoch, t
        costs = budget(model, t, precompute, models[0])
        total = costs['train_plus_precompute_s']
        yield dict(model=model, seed=seed, baseline_final_miou17=final, threshold_miou17=threshold,
                   epoch=epoch, updates=PER_EPOCH * epoch if epoch else None, train_s=t,
                   miou17=entry.get('miou17'), **costs,
                   saved_updates=PER_EPOCH * (base_epoch - epoch) if epoch else None,
                   saved_train_s=base_time - t if epoch else None,
                   saved_including_precompute_s=base_time - total if total is not None else None,
                   stayed_above_or_equal=(all(data[model, seed, e]['miou17'] >= threshold
                                              for e in range(epoch, EPOCHS[-1] + 1)) if epoch else None))


def summarize(data, precompute=None, models=MODELS):
    if precompute is not None and (not math.isfinite(precompute) or precompute < 0):
        raise ValueError('Expected a finite nonnegative teacher preparation time')
    paired, curves, periods = [], [], []
    for model in models:
        for epoch in EPOCHS:
            values = []
            for seed in SEEDS:
                row = data[model, seed, epoch]
                base = data[models[0], seed, epoch]
                delta = {'delta_' + k: value - base[k] for k, value in row.items()}
                values.append(dict(**row, **delta, **budget(model, row['train_s'], precompute, models[0])))
                paired.append(dict(model=model, seed=seed, epoch=epoch, updates=epoch * PER_EPOCH,
                                   **values[-1]))
            curves.append(dict(model=model, epoch=epoch, updates=epoch * PER_EPOCH, **averages(values)))
        for end in (3, 6):
            values = []
            for seed in SEEDS:
                rows = [r for r in paired if r['model'] == model and r['seed'] == seed and r['epoch'] <= end]
                cols = (*METRICS, 'epoch_train_s', 'eval_s')
                # Average per-epoch quantities equally. Report cumulative costs at period end.
                means = {prefix + k: mean(r[prefix + k] for r in rows)
                         for k in cols for prefix in ('', 'delta_')}
                costs = {k: rows[-1][k] for k in ('train_s', 'delta_train_s', 'precompute_s',
                                                   'train_plus_precompute_s')}
                values.append(dict(**means, **costs))
                periods.append(dict(model=model, seed=seed, epochs=end, updates=end * PER_EPOCH,
                                    **values[-1]))
            periods.append(dict(model=model, seed='mean', epochs=end, updates=end * PER_EPOCH,
                                **averages(values)))
    thresholds = [r for seed in SEEDS for r in first_passage(data, seed, precompute, models)]
    return dict(epoch_means=curves, paired=paired, period_means=periods, thresholds=thresholds)


def run(path, out, precompute=None, models=MODELS):
    write_tables(summarize(read(path, models), precompute, models),out)


def write_tables(tables,out):
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (out / (name + '.csv')).open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    for r in tables['period_means']:
        if r['seed'] == 'mean':
            print(r['model'], 'epochs 1-' + str(r['epochs']), 'mean mIoU17', round(r['miou17'], 4),
                  'delta pp', round(r['delta_miou17'], 4), 'training s', round(r['train_s'], 3))
    for r in tables['thresholds']:
        print(r['model'], 'seed', r['seed'], '95% of same-seed final baseline', r['threshold_miou17'],
              'first epoch', r['epoch'], 'training s', r['train_s'],
              'including precompute s', r['train_plus_precompute_s'])


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('csv', type=Path)
    cli.add_argument('--out', type=Path, required=True, help='A new directory for four CSV tables')
    cli.add_argument('--precompute-seconds', type=float,
                     help='One-time offline cost per standalone teacher run. Blank when unknown.')
    args = cli.parse_args()
    run(args.csv, args.out, args.precompute_seconds)
