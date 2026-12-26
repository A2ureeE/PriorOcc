import csv
from statistics import mean

import pytest

from tools.eval import report_teacher_curve as curve


def records():
    # Different seed baselines. Seed 0 has 9.5 threshold, seed 1 has 19.
    scores = {
        curve.BASE: ([2., 6., 8., 9., 9.5, 10.], [10., 14., 19., 20., 21., 20.]),
        'Real_v103_add': ([1., 9.5, 8., 10., 12., 12.], [9., 11., 16., 17., 17., 18.]),
        'Real_v103_fill': ([1., 2., 3., 4., 5., 6.], [19., 19., 19., 19., 19., 19.]),
        'Real_v103_correct': ([9.5, 9.6, 9.7, 9.8, 9.9, 10.], [2., 4., 6., 8., 10., 20.]),
    }
    return [dict(model=model, seed=seed, epoch=e, updates=e * 242,
                 train_s=e * (10 + seed + (model != curve.BASE)), eval_s=e * .125,
                 miou17=values[seed][e - 1], geo=40. + seed, ped=e + seed)
            for e in range(1, 7) for model, values in scores.items() for seed in (0, 1)]


def write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=curve.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def find(rows, **conditions):
    row, = [r for r in rows if all(r[k] == v for k, v in conditions.items())]
    return row


def test_v106_curves_count_precompute_once_and_use_fresh_control(tmp_path):
    from tools.eval.run_v95 import GROUPS
    models = tuple(GROUPS['v106'])
    rows = [dict(row,model=m,miou17=row['miou17']+i)
            for row in records() if row['model']==curve.BASE for i,m in enumerate(models)]
    path = write(tmp_path/'city.csv',rows)
    with pytest.raises(ValueError):
        curve.read(path)
    result = curve.summarize(curve.read(path,models),69.,models)
    assert len(result['thresholds']) == 14 and len(result['paired']) == 84
    for i,model in enumerate(models):
        record = find(result['paired'],model=model,seed=1,epoch=6)
        assert record['delta_miou17']==i
        assert record['train_plus_precompute_s']==66.+(69. if i else 0.)


def test_paired_curve_uses_same_seed_and_equal_epoch_weights(tmp_path):
    data = curve.read(write(tmp_path / 'input.csv', records()))
    tables = curve.summarize(data)
    assert {k: len(v) for k, v in tables.items()} == {
        'paired': 48, 'epoch_means': 24, 'thresholds': 8, 'period_means': 24}
    assert find(tables['paired'], model='Real_v103_add', epoch=2, seed=0)['delta_miou17'] == 3.5
    assert find(tables['paired'], model='Real_v103_add', epoch=2, seed=1)['delta_miou17'] == -3.
    avg = find(tables['epoch_means'], model='Real_v103_add', epoch=2)
    assert (avg['miou17'], avg['delta_miou17']) == (10.25, .25)
    assert avg['train_s'] == 23. and avg['epoch_train_s'] == 11.5
    assert avg['train_plus_precompute_s'] is None
    early = find(tables['period_means'], model='Real_v103_add', seed='mean', epochs=3)
    assert early['miou17'] == mean((1., 9.5, 8., 9., 11., 16.))
    assert early['delta_miou17'] == pytest.approx(mean((-1., 3.5, 0., -1., -3., -3.)))
    assert early['train_s'] == 34.5 and early['eval_s'] == .25
    full = find(tables['period_means'], model='Real_v103_correct', seed=1, epochs=6)
    assert full['miou17'] == mean((2., 4., 6., 8., 10., 20.))
    assert full['updates'] == 1452 and full['train_s'] == 72.


def test_first_crossing_dip_missing_threshold_and_one_time_cost(tmp_path):
    data = curve.read(write(tmp_path / 'input.csv', records()))
    tables = curve.summarize(data, precompute=30.)
    rows = tables['thresholds']
    first = find(rows, model='Real_v103_add', seed=0)
    assert first['threshold_miou17'] == 9.5 and first['epoch'] == 2
    assert first['updates'] == 484 and first['train_s'] == 22.
    assert first['stayed_above_or_equal'] is False
    assert first['saved_updates'] == 3 * 242 and first['saved_train_s'] == 28.
    assert first['train_plus_precompute_s'] == 52. and first['saved_including_precompute_s'] == -2.
    miss = find(rows, model='Real_v103_add', seed=1)
    assert miss['threshold_miou17'] == 19.
    assert all(miss[k] is None for k in ('epoch', 'updates', 'train_s', 'miou17',
                                         'saved_train_s', 'train_plus_precompute_s'))
    base = find(rows, model=curve.BASE, seed=1)
    assert base['epoch'] == 3 and base['train_plus_precompute_s'] == base['train_s'] == 33.
    assert find(tables['period_means'], model='Real_v103_fill', seed='mean', epochs=6)[
        'train_plus_precompute_s'] == 99.


def test_csv_outputs_do_not_reuse_existing_directories(tmp_path):
    path = write(tmp_path / 'input.csv', records())
    out = tmp_path / 'results'
    curve.run(path, out)
    assert sorted(p.stem for p in out.iterdir()) == ['epoch_means', 'paired', 'period_means', 'thresholds']
    with (out / 'thresholds.csv').open() as f:
        rows = list(csv.DictReader(f))
    missed = find(rows, model='Real_v103_fill', seed='0')
    assert missed['epoch'] == missed['updates'] == missed['train_s'] == ''
    assert find(rows, model='Real_v103_correct', seed='0')['precompute_s'] == ''
    with pytest.raises(FileExistsError):
        curve.run(path, out)


@pytest.mark.parametrize('case', ['duplicate', 'missing', 'unsorted', 'wrong_seed', 'wrong_model',
                                  'negative_time', 'flat_time', 'updates', 'nan', 'infinite',
                                  'out_of_range', 'missing_correct'])
def test_unmatched_or_invalid_inputs_fail_before_writing(tmp_path, case):
    rows = records()
    if case == 'duplicate':
        rows.append(rows[0])
    elif case == 'missing':
        rows.pop()
    elif case == 'unsorted':
        rows[0], rows[8] = rows[8], rows[0]
    elif case == 'missing_correct':
        rows = [r for r in rows if r['model'] != 'Real_v103_correct']
    else:
        key, value = dict(wrong_seed=('seed', 2), wrong_model=('model', 'v103'),
                          negative_time=('eval_s', -.1), flat_time=('train_s', 10.),
                          updates=('updates', 242), nan=('miou17', 'nan'),
                          infinite=('train_s', 'inf'), out_of_range=('geo', 100.1))[case]
        rows[8][key] = value
    out = tmp_path / 'results'
    with pytest.raises(ValueError):
        curve.run(write(tmp_path / 'input.csv', rows), out)
    assert not out.exists()


@pytest.mark.parametrize('value', [-1., float('nan'), float('inf')])
def test_invalid_precompute_rejected(tmp_path, value):
    with pytest.raises(ValueError, match='preparation'):
        curve.run(write(tmp_path / 'input.csv', records()), tmp_path / 'output', value)
