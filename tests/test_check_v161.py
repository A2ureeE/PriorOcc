"""Regression checks for pooling and two-dimensional deletions in v161."""
from pathlib import Path

import numpy as np
import pytest

from tools.eval import check_v161 as audit


def panel():
    """Each frame has a distinct visible denominator."""
    cm = np.zeros((2, len(audit.IDS), 18, 18), np.int64)
    for j, (s, a, t, k) in enumerate(audit.IDS):
        cm[:, j, 4, 17] = t+1
        cm[:, j, 17, 17] = 1
    return cm


def test_real_panel_size_and_valid_targets():
    assert len(set(audit.IDS)) == len(audit.IDS) == 162+4*138
    for s, a, t, k in audit.IDS:
        scene = audit.CASES[s]
        assert a in scene and t in scene and t == a+k
        assert not k or a-2 in scene and a+4 in scene


def test_incorrect_future_support_caught_even_when_equal_across_seeds():
    cm = panel()
    j = next(j for j, (_, _, _, k) in enumerate(audit.IDS) if k == 2)
    cm[:, j, 4, 17] -= 1
    cm[:, j, 17, 17] += 1
    with pytest.raises(ValueError, match='wrong supervision'):
        audit.pool(cm)


def test_between_seed_and_arm_disagreements_rejected():
    cm = panel()
    _, hist = audit.pool(cm)
    cm[0, 0, 17, 17] = 0
    with pytest.raises(ValueError, match='Seed'):
        audit.pool(cm)
    cm[1, 0, 17, 17] = 0
    with pytest.raises(ValueError, match='across arms'):
        audit.pool(cm, hist)
    with pytest.raises(ValueError, match='integer'):
        audit.pool(cm.astype(float))


def test_excluding_truck_keeps_its_contribution_to_other_unions():
    cm = np.zeros((18, 18), int)
    cm[4, 4], cm[4, 10], cm[10, 4], cm[10, 10] = 7, 2, 1, 5
    metrics, iou = audit.fields(cm)
    assert iou[4] == 70 and iou[10] == 62.5
    assert metrics['no_truck'] == pytest.approx(70/16)
    assert metrics['dynamic7'] == pytest.approx(70/7)
    assert metrics['dynamic8'] == pytest.approx(132.5/8)
    assert metrics['geo'] == 100 and metrics['matched'] == 80
    assert audit.drop_each(iou)[10] == pytest.approx(70/16)


def test_occupancy_ignores_wrong_occupied_label_but_not_free():
    cm = np.zeros((18, 18), int)
    cm[7, 7], cm[7, 4], cm[17, 7], cm[7, 17], cm[17, 17] = 2, 3, 7, 1, 500
    m, _ = audit.fields(cm)
    assert m['geo'] == pytest.approx(500/13)
    assert m['precision'] == pytest.approx(500/12)
    assert m['recall'] == pytest.approx(500/6)
    assert m['miou17'] == pytest.approx(200/13/17)


def test_full_current_and_endpoint_averaging():
    cm = panel()
    cm[0, 0, 4, 4], cm[0, 0, 4, 17] = 40, 0
    for j, (s, a, t, k) in enumerate(audit.IDS):
        if k == 1:
            cm[0, j, 4, 4], cm[0, j, 4, 17] = t+1, 0
    grouped, _ = audit.pool(cm)
    m, _ = audit.stats(grouped.sum(1))
    assert m['miou17_current'][0] > 0 and m['anchors3d'][0] == 0
    assert m['miou17_future'][0] == pytest.approx(100/4/17)
    assert m['miou17_future'][1] == m['miou17_two_s'][0] == 0


def toy_bank():
    raw = np.zeros((2, 4, 6, 18, 18), dtype=int)
    for c in (4, 10):
        raw[..., c, 17] = 1
    trained = raw.copy()
    trained[:, 0, :, 10, 10], trained[:, 0, :, 10, 17] = 1, 0
    trained[0, 1, :, 4, 4], trained[0, 1, :, 4, 17] = 1, 0
    return dict(open=raw, longer=trained)


def test_joint_omission_recomputes_before_testing_for_concentration():
    tables = audit.effects(toy_bank())
    cases = audit.stress(tables)
    records = {r['removed']: r for r in cases if r['seed'] == 'mean' and r['endpoint'] == 'future'}
    assert records['one_class']['positive'] == 17 and records['one_class']['worst_class'] == 'truck'
    assert records['one_scene']['positive'] == 4
    assert records['truck_and_scene']['positive'] == 3
    assert records['truck_and_scene']['worst_scene'] == 'scene-0553'
    assert records['any_class_and_scene']['n'] == 68
    assert records['any_class_and_scene']['positive'] == 66
    assert records['one_class']['minimum'] == pytest.approx(12.5/16)
    r = next(r for r in tables['contrasts'] if r['subset'] == 'without_scene-0103' and r['seed'] == 'mean')
    assert r['miou17_current'] == pytest.approx(100/3/2/17)


def test_swaps_do_not_independently_shuffle_same_scene_replicates():
    rows = list(audit.swaps(toy_bank()))
    assert len(rows) == 16
    assert rows[0]['swapped'] == '0000' and rows[-1]['swapped'] == '1111'
    assert rows[0]['miou17_future'] == pytest.approx(-rows[-1]['miou17_future'])
    assert rows[0]['ge_miou17_future'] == 4 and rows[0]['ge_no_truck_future'] == 8


def test_class_miss_and_occupancy_miss_are_separate():
    data = toy_bank()
    data['open'][0, 0, 0, 4, 17] = 0
    data['open'][0, 0, 0, 4, 10] = 1
    rows = {r['class_id']: r for r in audit.errors_for_bank(data)
            if r['seed'] == 0 and r['step'] == 0 and r['subset'] == 'all' and r['mode'] == 'open'}
    assert rows[-1]['tp'] == 1 and rows[-1]['fn'] == 7
    assert rows[10]['fp'] == 1 and rows[10]['from_free'] == 0
    assert rows[4]['fn'] == 4 and rows[4]['to_free'] == 3
    directions = {r['fixed']: r for r in audit.confusion_details(data) if r['seed'] == 0
                  and r['step'] == 0 and r['subset'] == 'all' and r['mode'] == 'open' and r['class_id'] == 10}
    assert directions['prediction']['car'] == 1 and directions['gt']['car'] == 0
    assert directions['gt']['free'] == 4 and directions['prediction']['free'] == 0


@pytest.mark.skipif(not Path('experiment_reports/v143/winner/counts.csv.gz').exists(),
                    reason='Requires two local mini archives')
def test_saved_reference_scores_and_counts():
    bank, sources, errors = audit.load(controls=True)
    assert len(sources) == 4 and len(errors) == 1200 and max(errors) < 1.e-9
    value = next(r for r in audit.effects(bank)['contrasts'] if r['seed'] == 'mean' and r['subset'] == 'all')
    assert value['miou17_current'] == pytest.approx(.09743, abs=1.e-5)
    assert value['miou17_future'] == pytest.approx(.04370, abs=1.e-5)


@pytest.mark.skipif(not Path('experiment_reports/v150/reflect/Real_v96_both_1.json').exists(),
                    reason='Needs all four saved arms')
def test_saved_complete_panel_and_three_stress_axes():
    bank, sources, errors = audit.load()
    assert len(sources) == 8 and len(errors) == 2400
    tables = audit.effects(bank)
    rows = audit.stress(tables)
    assert len(rows) == 6*3*3*4
    for r in tables['contrasts']:
        if not r['subset'].startswith('without_'):
            continue
        for tag in audit.TAGS:
            w = next(q for q in rows if q['comparison'] == r['comparison'] and q['seed'] == r['seed']
                     and q['endpoint'] == tag and q['removed'] == 'truck_and_scene')
            assert w['minimum']-1.e-12 <= r['no_truck_'+tag] <= w['maximum']+1.e-12
