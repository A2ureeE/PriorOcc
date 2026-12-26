"""Regression checks for the read-only v152 audit. CPU NumPy only."""
from collections import Counter
from itertools import product

import numpy as np
import pytest

from tools.eval import resolution_v157 as resolution, speed_v157 as audit, timing_v157 as timing


def synthetic_frames():
    rows = []
    for seed in (0, 1):
        for j, (i, (_, back, _)) in enumerate(timing.FRAMES.items()):
            first = (j+seed) % 2
            for mode, place in zip(timing.NAMES, (first, 2, 1-first)):
                rows.append(dict(id=i, seed=seed, mode=mode, place=place, hot=str(back >= 2),
                                 elapsed_ms=11 if mode == 'fused' else 14, extra_mib=10))
    return rows


def test_four_scenes_and_full_current_mask():
    assert len(timing.FRAMES) == 162
    assert len(set(audit.ORDER)) == len(audit.ORDER) == 714
    assert Counter(k for _, _, _, k in audit.ORDER) == {0: 162, 1: 138, 2: 138, 3: 138, 4: 138}
    for s, a, t, k in audit.ORDER:
        ids = timing.SCENES[s]
        assert a in ids and t in ids and a+k == t
        assert k == 0 or a-2 in ids and a+4 in ids


def test_hot_counts_include_last_four_but_forecast_support_does_not():
    pairs = timing.pair_records(synthetic_frames())
    sets = dict(timing.slices(pairs))
    assert len(sets['all']) == 324 and len(sets['warmup']) == 16
    assert len(sets['hot']) == 308 and len(sets['forecast_eligible']) == 276
    assert len(sets['all_both_original_first']) == len(sets['all_both_original_second']) == 154
    assert pairs[0, 78]['hot'] and not pairs[0, 78]['eligible']
    assert not pairs[1, 79]['hot']


@pytest.mark.parametrize('key,value', [('place', 1), ('hot', 'True'), ('elapsed_ms', 'nan')])
def test_anomalous_timing_rejected_even_outside_hot_subset(key, value):
    rows = synthetic_frames()
    rows[0][key] = value
    with pytest.raises(ValueError):
        timing.pair_records(rows)


def test_duplicate_or_incomplete_record_rejected():
    rows = synthetic_frames()
    with pytest.raises(ValueError, match='Missing'):
        timing.pair_records(rows[1:])
    with pytest.raises(ValueError, match='Duplicate'):
        timing.pair_records(rows+[rows[0]])


def test_throughput_uses_total_time_latency_drop_has_other_denominator():
    r = timing.paired([10, 90], [20, 30])
    assert r['speed_pct'] == 100 and r['latency_drop_pct'] == 50
    assert r['original_fps'] == 20 and r['candidate_fps'] == 40
    assert r['wins'] == 1
    with pytest.raises(ValueError):
        timing.paired([10], [0])


def test_swaps_remain_grouped_by_scene_under_both_orders():
    rows = list(timing.swaps(timing.pair_records(synthetic_frames())))
    assert len(rows) == 48
    assert rows[0]['swapped'] == '0000' and rows[0]['mean_saved_ms'] == 3
    assert rows[15]['swapped'] == '1111' and rows[15]['mean_saved_ms'] == -3
    assert rows[0]['ge'] == 1 and rows[-1]['ge'] == 16


def test_confusion_identifies_single_change_but_rejects_multiple_changes():
    cm = np.zeros((18, 18), dtype=int)
    cm[7, 17] = 2
    improved = cm.copy()
    improved[7, 17] -= 1
    improved[7, 7] += 1
    number, delta = audit.observed_delta(cm, improved)
    assert number == 1
    assert audit.transition(delta) == dict(gt=7, original=17, fused=7, effect='corrected')
    assert audit.transition(-delta)['effect'] == 'lost'
    with pytest.raises(ValueError, match='Ambiguous'):
        audit.transition(2*delta)
    with pytest.raises(ValueError, match='Different'):
        audit.observed_delta(cm, 2*improved)


def test_triangle_bounds_tight_for_ternary_labels_in_two_visible_one_hidden():
    """Exhaust possible outputs relative to the all-zero reference."""
    observed = {}
    vectors = list(product((0, 1, 2), repeat=3))
    def stats(x):
        return sum(k != 0 for k in x), sum(k != 0 for k in x[:2])
    for x, y in product(vectors, repeat=2):
        a, b = stats(x), stats(y)
        row = observed.setdefault((a, b), [])
        d = [u != v for u, v in zip(x, y)]
        row.append((sum(d), sum(d[:2])))
    for (a, b), distances in observed.items():
        r = audit.bounds(3, 2, a, b)
        assert (r['min_diff'], r['min_visible_diff']) == tuple(np.min(distances, axis=0))
        assert (r['max_diff'], r['max_visible_diff']) == tuple(np.max(distances, axis=0))
    with pytest.raises(ValueError, match='Impossible'):
        audit.bounds(3, 2, (3, 0), (1, 1))


def test_current_full_and_anchor_only_iou_are_distinct():
    bank = np.zeros((len(audit.ORDER), 18, 18), dtype=int)
    for j, (_, _, _, k) in enumerate(audit.ORDER):
        bank[j, 4, 4 if k in (0, 1) else 17] = 1
    bank[0, 4, 4], bank[0, 4, 17] = 0, 1
    r = audit.aggregate(bank, tuple(timing.SCENES))
    assert r['miou3d'] == pytest.approx(100*161/162/17)
    assert r['anchors3d'] == pytest.approx(100/17)
    assert r['miou4d'] == pytest.approx(100/4/17)


def test_visible_denominator_checked_for_each_seed_and_anchor():
    pairs = timing.pair_records(synthetic_frames())
    bank = {m: np.zeros((2, len(audit.ORDER), 18, 18), dtype=int) for m in audit.MODELS}
    for value in bank.values():
        value[:, :, 4, 4] = 5
    bank['fused'][0, 0, 4, 4] -= 1
    bank['fused'][0, 0, 4, 17] += 1
    labels = [dict(seed=z, index=i, mode=m, n=5*audit.SITES, visible=25 if r['eligible'] else 5,
                   changed=0, changed_visible=0) for (z, i), r in pairs.items() for m in ('fused', 'repeat')]
    labels[0].update(changed=1, changed_visible=1)
    rows, info = audit.errors(bank, labels, pairs)
    assert info['visible'] == 1428*5 and len(rows['transitions']) == 1
    labels[0]['visible'] = 25
    with pytest.raises(ValueError, match='denominator'):
        audit.errors(bank, labels, pairs)


def test_mirror_uses_opposite_seeds_and_both_positions():
    pairs = timing.pair_records(synthetic_frames())
    pairs[0, 41]['original'] = 20
    pairs[1, 41]['fused'] = 13
    row, = resolution.crossover(pairs, [41])
    assert (row['original_1'], row['fused_1']) == (20, 13)
    assert row['mean_saved_ms'] == 5
    pairs[1, 41]['original_place'] = 0
    with pytest.raises(ValueError, match='mirrored'):
        resolution.crossover(pairs, [41])


def test_repeat_witness_requires_both_correct_and_incorrect_car_predictions():
    cm = np.zeros((18, 18), int)
    cm[4, 4], cm[4, 17], cm[7, 4] = 4, 2, 1
    assert resolution.car_witness(cm, [cm]) == pytest.approx(100/7/17)
    cm[4, 17] = 0
    with pytest.raises(ValueError, match='Unsupported'):
        resolution.car_witness(cm, [cm])


def test_present_union_and_fixed_17_do_not_share_denominators():
    cm = np.zeros((18, 18), int)
    cm[7, 7], cm[7, 17], cm[17, 4] = 2, 1, 4
    stats = audit.raw_fields(cm)
    assert stats['classes'] == 2
    assert stats['miou_present'] == pytest.approx(200/3)
    assert stats['miou'] == pytest.approx(100/3)
    assert stats['miou17'] == pytest.approx(200/3/17)
    assert stats['ped_to_free'] == pytest.approx(100/3)


@pytest.mark.skipif(not (timing.ROOT/'frames.csv').is_file(), reason='Needs saved v152 reports')
def test_actual_archive_matches_all_speed_fields_and_count_summaries_without_inference():
    root = timing.ROOT
    pairs, tables, elapsed = timing.run(root)
    assert elapsed['hot'] == 308 and elapsed['timing_fields'] == 44
    assert len(tables['isolated']) == 6
    bank, meta = audit.sources(root)
    record = audit.metric_tables(root, bank, meta)
    assert sum(r['fields'] for r in record['metric_checks']) == 3240
    rows, effects, verified = audit.recalc(bank, root/'summary')
    assert verified['score_fields'] == 1539 and rows and effects
    observed, totals = audit.errors(bank, timing.read(root/'labels.csv'), pairs)
    assert totals['visible'] == 95_234_842
    assert len(observed['transitions']) == 8
    assert observed['error_rates'][0]['min_visible_diff'] == 4
