"""No model inference is needed to check the v147 recomputation."""
from pathlib import Path

import numpy as np
import pytest

from tools.eval import outer_v154 as verify
from tools.eval import sources_v154 as src
from tools.eval import versions_v154 as versions
from tools.eval import capture_v154 as capture, sites_v154 as sites


SIZES = (39, 40, 41, 41, 41, 40, 41, 41, 40, 40)


def panel():
    names, anchors = [], []
    for scene, length in zip(sorted(src.SIX+src.EXCLUDED), SIZES):
        if scene in src.SIX:
            anchors.extend(range(len(names)+2, len(names)+length-4))
        names.extend([scene]*length)
    return names, anchors


def test_raw_split_disjoint_held_coverage_and_unpadded_tails():
    names, windows = panel()
    held_rows, seen_train = [], []
    for fold, sizes in zip(src.PAIRS, ((162, 138, 80, 68), (161, 137, 81, 69), (161, 137, 81, 69))):
        tr, fit, test, future = src.partition(names, windows, fold)
        assert tuple(map(len, (tr, fit, test, future))) == sizes
        assert not set(tr) & set(test)
        rows = src.expected_index(test, future)
        assert len(rows) == len(test)+4*len(future)
        assert all(names[a] == names[t] and t-a == k for a, t, k in rows)
        held_rows.extend(map(tuple, rows))
        seen_train.extend(tr)
    assert len(set(held_rows)) == len(held_rows) == 1066
    assert set(seen_train) == {i for i, name in enumerate(names) if name in src.SIX}
    assert len(seen_train) == 2*242


def test_reject_forecast_window_pointing_into_held_or_excluded_frames():
    names, windows = panel()
    windows[0] = 38  # Last 0061 frame precedes a fully excluded scene.
    with pytest.raises(ValueError, match='Cross-scene'):
        src.partition(names, windows, 'B')


def test_joint_identity_rejects_train_test_overlap_even_if_identity_claimed():
    item = dict(train_frames=list(range(7)), anchors=[2], held=[7, 8])
    verify.verify_identity(item, item)
    for wrong in (dict(item, held=[5, 7]), dict(item, anchors=[3])):
        with pytest.raises(ValueError, match='Held-out'):
            verify.verify_identity(wrong, wrong)


def test_check_every_warm_start_update_and_order():
    indices = list(range(20))
    ordered = src.replay_order(indices, 0)
    src.verify_order(ordered, indices, 0)
    changed = ordered.copy()
    changed[38] = 900
    with pytest.raises(ValueError, match='membership'):
        src.verify_order(changed, indices, 0)
    with pytest.raises(ValueError, match='order'):
        src.verify_order(ordered, indices, 1)
    with pytest.raises(ValueError, match='count'):
        src.verify_order(ordered[:-1], indices, 0)


def test_check_raw_support_detects_histogram_edit_at_equal_frame_mass():
    idx = src.expected_index(list(range(7)), [2])
    cm = np.zeros((len(idx), 18, 18), np.int64)
    hist = np.zeros((7, 18), np.int64)
    hist[:, 7] = 1
    cm[:, 7, 17] = 1
    verify.verify_index(idx, cm, idx, hist)
    with pytest.raises(ValueError, match='Wrong frame'):
        verify.verify_index(idx[::-1], cm, idx, hist)
    with pytest.raises(ValueError, match='tensor'):
        verify.verify_index(idx, cm.astype(float), idx, hist)
    cm[-1, 7, 17], cm[-1, 4, 17] = 0, 1
    with pytest.raises(ValueError, match='histogram'):
        verify.verify_index(idx, cm, idx, hist)


def test_fixed_denominator_zero_classes_and_binary_scores():
    cm = np.zeros((18, 18), np.int64)
    cm[7, [7, 4, 17]] = [3, 1, 2]
    cm[17, 7] = 6
    scores, iou = verify.scores(cm)
    assert iou.shape == (17,)
    assert iou[7] == 25 and iou[10] == 0
    assert scores['miou'] == pytest.approx(25/17)
    assert scores['no_truck'] == pytest.approx(25/16)
    assert scores['dynamic'] == pytest.approx(25/8)
    assert scores['geo'] == pytest.approx(100*4/12)
    assert scores['ped_precision'] == pytest.approx(100*3/9)
    assert scores['ped_recall'] == 50


def test_score_pools_sites_before_iou_then_means_steps_and_seeds():
    bank = {k: np.zeros((2, 6, 5, 18, 18), np.int64) for k in verify.ARMS}
    open_cm = bank['open']
    open_cm[0, 0, 0, 4, 4] = 100
    open_cm[0, 1, 0, 4, 17] = 1
    open_cm[0, 0, 1, 4, 4] = 1
    open_cm[0, 0, 2:, 4, 17] = 100
    open_cm[1, 0, :, 4, 17] = 500
    scores, contrasts, _ = verify.report_rows(bank)
    row = next(r for r in scores if (r['seed'], r['mode'], r['subset']) == ('mean', 'open', 'all'))
    assert row['miou_3d'] == pytest.approx(100*100/101/17/2)
    assert row['miou_4d'] == pytest.approx(100/17/4/2)
    assert row['miou_2s'] == 0
    dropped = next(r for r in contrasts if (r['seed'], r['comparison'], r['subset']) ==
                   ('mean', 'open-locked', 'without_scene-0061'))
    assert dropped['miou_3d'] == 0 and dropped['miou_4d'] == 0
    assert len(scores) == 19*3*3


def test_swaps_cluster_all_timesteps_and_seeds_by_held_pair():
    bank = {k: np.zeros((2, 6, 5, 18, 18), np.int64) for k in verify.ARMS}
    bank['open'][..., 7, 7] = 1
    bank['locked'][..., 7, 17] = 1
    outcome = verify.swaps(bank)
    assert len(outcome) == 24
    first = outcome[0]
    assert first['swapped'] == '000'
    assert first['ge_3d'] == first['ge_4d'] == 1
    assert outcome[7]['swapped'] == '111'
    assert outcome[7]['3d'] == pytest.approx(-first['3d'])


def test_check_all_official_rows_and_duplicate_guard(tmp_path: Path):
    bank = {k: np.zeros((2, 6, 5, 18, 18), np.int64) for k in verify.ARMS}
    rows = verify.report_rows(bank)[0]
    mean, single = [], []
    for row in rows:
        if row['subset'].startswith('without_'):
            continue
        if row['seed'] == 'mean':
            mean.append({k: v for k, v in row.items() if k != 'seed'})
        else:
            single.append(row)
    src.save(tmp_path/'summary.csv', mean)
    src.save(tmp_path/'by_seed.csv', single)
    result = verify.validate_official(tmp_path, rows)
    assert result['fields'] == 2430 and result['mismatches'] == 0
    with (tmp_path/'summary.csv').open('a') as f:
        f.write(','.join(str(v) for v in mean[0].values())+'\n')
    with pytest.raises(ValueError, match='Repeated'):
        verify.validate_official(tmp_path, rows)


def test_conditional_beam_must_be_guarded():
    def fn(args):
        return versions.functions('def f(self): return lift(x'+args+')')['f']
    old = fn('')
    assert versions.beam_call_only(old, fn(', beam=split if self.variant in BEAM_STUDENTS else None'))
    assert not versions.beam_call_only(old, fn(', beam=split'))
    assert not versions.beam_call_only(old, fn(', beam=split if self.variant in ALL else None'))


def test_detect_nonbeam_statement_changes():
    old = versions.functions('def f(x):\n a = x\n b = x+2\n return a+b')['f']
    def fn(delta):
        text = ('def f(x, beam=None):\n b = x+'+str(delta)+'\n if beam is not None: b = beam(x)'
                '\n a = x\n return a+b')
        return versions.functions(text)['f']
    assert versions.moved_only(old, fn(2))
    assert not versions.moved_only(old, fn(3))


def test_absolute_pose_relative_transform_and_invalid_norm():
    q = np.sqrt(.5)
    ref = capture.matrix(dict(rotation=[q, 0, 0, q], translation=[1000, 1000, 0]))
    old = ref.copy()
    old[:2, 3] += [0, 3]
    delta = capture.relative(ref, old)
    np.testing.assert_allclose(delta[:3, 3], [3, 0, 0], atol=1.e-12)
    with pytest.raises(ValueError, match='Quaternion norm'):
        capture.matrix(dict(rotation=[2, 0, 0, 0]))


def test_driving_log_is_shared_only_when_present_in_the_training_partition():
    log = dict(zip(src.SIX, 'aabcdd'))
    # The first two scenes share a log but are held out together. The last
    # two share a log and belong to different held pairs.
    masks = dict(sites.groups(log, log))
    assert masks['log_shared'] == src.SIX[-2:]
    assert masks['log_unshared'] == src.SIX[:-2]
    assert sum(k.startswith('without_') for k in masks) == 15


def test_avoid_comparing_coordinates_of_different_maps():
    logs = {s: dict(token=s, location=i) for i, s in enumerate(src.SIX)}
    a, b = src.SIX[:2]
    logs[b]['location'] = logs[a]['location']
    rows = capture.distances(logs, {a: [0], b: [2_000_000]}, {a: [[0, 0]], b: [[150, 0]]})
    assert len(rows) == 1 and rows[0]['gap_s'] == 2
    assert rows[0]['nearest_m'] == 150 and rows[0]['grid_clearance_bound_m'] > 0
