"""Small synthetic audit fixtures, independent of the dataset and GPU."""
import copy
import io
import json
import tarfile

import numpy as np
import pytest

from tools.eval import inventory_v167 as stock, access_v167 as observe, outer_v167 as audit
from tools.eval import provenance_v167 as sources, phase_v167 as phase
from tools.eval import clock_v167 as clock
from tools.eval import duration_v167 as duration


def test_count_fit_is_an_interval_and_depends_on_rounding():
    trial = sources.scenario(52776, 10560, 24, 16, 28130)
    assert trial['steps_per_epoch'] == 1759 and trial['leftover_steps'] == 0
    assert (trial['ceil_low'], trial['ceil_high']) == (28129, 28144)
    assert trial['ceil_prediction'] == 52776 and trial['floor_prediction'] == 52752
    assert sources.scenario(52775, 10560, 24, 16, 28130)['ceil_low'] is None
    assert sources.scenario(52776, 0, 24, 16, 28130)['ceil_prediction'] != 52776


def test_export_rejects_dtype_or_tensor_mismatch(tmp_path):
    import torch
    state = {'img_backbone.conv1.weight': torch.tensor([1.])}
    path = tmp_path/'archive.npz'
    for dtype in (np.float32, np.float64):
        np.savez(path, **{'stem.0.weight': np.array([1.], dtype)})
        if dtype == np.float32:
            assert sources.compare_export(state, path) == {'img_backbone': 1}
        else:
            with pytest.raises(ValueError, match='tensor'):
                sources.compare_export(state, path)
    np.savez(path, **{'stem.0.weight': np.array([2.], np.float32)})
    with pytest.raises(ValueError, match='tensor'):
        sources.compare_export(state, path)


def test_masks_are_not_extra_cameras(tmp_path):
    file = tmp_path/'views.tgz'
    with tarfile.open(file, 'w:gz') as t:
        for name in ('nuscenes/samples/CAM_FRONT/test.jpg',
                     'nuscenes/seg_2d_labels/samples/CAM_FRONT/test.png',
                     'nuscenes/seg_2d_labels/samples/CAM_BACK/unknown.png',
                     'nuscenes/sweeps/CAM_FRONT/test.jpg', 'gts/old/t/labels.npz',
                     'gts/new/u/labels.npz'):
            t.addfile(tarfile.TarInfo(name), io.BytesIO())
    got = stock.scan_archive(file, {'samples/CAM_FRONT/test.jpg'}, {('old', 't')})
    assert got['camera_files'] == 1 and got['mask_files'] == 2 and not got['extra_camera_files']
    assert got['unpaired_masks'] == 1
    assert got['extra_gt_samples'] == 1 and got['extra_gt_scenes'] == ['new']
    assert [p.name for p in tmp_path.iterdir()] == ['views.tgz']


def test_sdk_overlap_guard_never_executes_source(tmp_path):
    src = tmp_path/'splits.py'
    src.write_text("raise RuntimeError\ntrain_detect=['x']\ntrain_track=[]\n"
                   "val=['y']\ntest=[]\nmini_train=['y']\nmini_val=['x']\n")
    assert stock.sdk_splits(src, ['x', 'y'])['train'] == ['x']
    src.write_text(src.read_text().replace("test=[]", "test=['x']"))
    with pytest.raises(ValueError, match='overlapping'):
        stock.sdk_splits(src, ['x', 'y'])


def test_gate_blocks_unrequested_frames_and_mixed_slices():
    a = observe.Gate(np.arange(10))
    with pytest.raises(ValueError):
        _ = a[0]
    a.allow([1, 2])
    assert a[1] == 1 and a[[1, 2]].tolist() == [1, 2]
    with pytest.raises(ValueError):
        _ = a[[1, 3]]
    with pytest.raises(ValueError):
        _ = a[:3]
    assert a.reads == [1, 1, 2]
    a.allow([3])
    with pytest.raises(ValueError):
        _ = a[2]
    assert not a.reads


def test_schedule_and_view_exposure_conserve_budget():
    ids = [0, 4, 5, 7, 11]
    tokens = [str(k) for k in range(12)]
    digest = audit.independent_schedule(ids, 0)
    assert digest != audit.independent_schedule(ids, 1)
    assert digest != audit.independent_schedule(ids[:-1], 0)
    assert audit.exposure(ids, tokens, 0, 'reflect') == dict(views=180, flipped=90, visits=30)
    assert audit.exposure(ids, tokens, 0, 'longer') == dict(views=180, flipped=0, visits=30)
    with pytest.raises(ValueError):
        audit.exposure(ids, ['reused']*12, 0, 'reflect')


def curve():
    one = dict(first_norms=[1.]*6, actual_samples=137, batches=35,
               seconds=1., peak_mib=4., reserved_mib=4., loss=7., loss_occ=1.,
               loss_depth=1., loss_pair=1., loss_pvg=1., loss_visible=1.,
               loss_ray=1., loss_temporal=1.)
    return [dict(copy.deepcopy(one), epoch=j+1) for j in range(6)]


@pytest.mark.parametrize('field,bad', [('epoch', 2), ('actual_samples', 136), ('batches', 34),
                 ('loss_occ', 0.), ('loss', float('nan')), ('loss_foreground', 0.),
                 ('first_norms', [0.]*6)])
def test_incomplete_or_mismatched_fit_is_rejected(field, bad):
    steps = curve()
    assert audit.check_training(steps, 137) == 210
    steps[5][field] = bad
    with pytest.raises(ValueError):
        audit.check_training(steps, 137)


def test_raw_target_and_archive_guard(tmp_path):
    cm = np.zeros((2, 18, 18), np.int64)
    cm[:, 4, 4] = [3, 4]
    cm[:, 17, 3] = 2
    hist = cm.sum(-1)
    grid = np.array([[0, 0, 0], [0, 1, 1]], np.int64)
    np.savez(tmp_path/'a.npz', index=grid, counts=cm)
    ref = dict(memo='source')
    (tmp_path/'a.json').write_text(json.dumps(dict(ref, counts=audit.src.sha(tmp_path/'a.npz'))))
    np.testing.assert_array_equal(audit.read_counts(tmp_path, 'a', ref, grid, hist), cm)
    with pytest.raises(ValueError, match='Unmatched'):
        audit.read_counts(tmp_path, 'a', {}, grid, hist)
    with pytest.raises(ValueError, match='Wrong frame'):
        audit.read_counts(tmp_path, 'a', ref, grid[::-1], hist)
    with pytest.raises(ValueError, match='Raw target'):
        audit.read_counts(tmp_path, 'a', ref, grid, hist[::-1])


def test_free_contributes_to_precision_recall_and_miou():
    cm = np.zeros((18, 18), np.int64)
    cm[7, 7] = 7
    cm[17, 7] = 3
    cm[7, 17] = 2
    cm[17, 17] = 10000
    m, iou = audit.metrics(cm)
    assert m['ped_precision'] == 70
    assert m['ped_recall'] == pytest.approx(700/9)
    assert m['miou'] == pytest.approx((700/12)/17)
    assert m['small4'] == pytest.approx((700/12)/4)
    assert m['dynamic'] == pytest.approx((700/12)/8)
    assert iou[7] == pytest.approx(m['geo'])
    assert not iou[:7].any()


def test_truck_bus_are_directional_even_if_geometry_is_correct():
    cm = np.zeros((18, 18), np.int64)
    cm[10, 3], cm[3, 10], cm[10, 10] = 3, 9, 2
    m, _ = audit.metrics(cm)
    assert m['truck_as_bus'] == 3 and m['bus_as_truck'] == 9
    assert m['truck_as_bus_rate'] == 60 and m['bus_as_truck_rate'] == 100
    assert m['geo'] == 100 and m['truck'] == pytest.approx(200/14)
    assert m['no_big_pair'] == 0


def test_horizons_use_separate_ious():
    panel = np.zeros((5, 18, 18), np.int64)
    panel[1, 7, 7] = 1
    panel[2:, 7, 17] = 1000
    metrics, _ = audit.aggregate(panel)
    assert metrics['ped_4d'] == 25 and metrics['ped_2s'] == 0 and metrics['ped_3d'] == 0
    assert metrics['miou_4d'] == pytest.approx(25/17)
    with pytest.raises(ValueError, match='Missing horizon'):
        audit.aggregate(panel[1:])


def test_table_matching_and_scene_pooling(monkeypatch, tmp_path):
    monkeypatch.setattr(audit, 'geography', lambda: (audit.src.SIX[-3:], audit.src.SIX[:1]))
    bank = {k: np.zeros((2, 6, 5, 18, 18), np.int64) for k in audit.ARMS}
    for x in bank.values():
        x[:, 0, :, 7, 7] = 1
        x[:, 1, :, 7, 17] = 9
    bank['reflect'][0, 1, :, 7, 7] = 9
    bank['reflect'][0, 1, :, 7, 17] = 0
    scores, diffs, classes = audit.make_tables(bank)
    total, = [r for r in diffs if r['subset'] == 'all' and r['seed'] == 'mean']
    assert total['ped_4d'] == pytest.approx(45.)
    assert total['drop_top3_4d'] == 0
    car, = [r for r in classes if r['subset'] == 'all'
            and r['seed'] == 'mean' and r['class_id'] == 7]
    assert car['omit_4d'] == 0
    swap = audit.fold_swaps(bank)
    assert len(swap) == 8 and swap[0]['3d'] == -swap[-1]['3d']
    ref = [r for r in scores if r['subset'] in {'all', *audit.src.PAIRS, *audit.src.SIX}]
    summary = [{k: v for k, v in r.items() if k != 'seed'} for r in ref if r['seed'] == 'mean']
    audit.src.save(tmp_path/'summary.csv', summary)
    audit.src.save(tmp_path/'by_seed.csv', [r for r in ref if r['seed'] != 'mean'])
    assert audit.check_official(tmp_path, scores) == dict(
        summary_rows=60, summary_fields=1620, maximum_error=0.)
    with (tmp_path/'summary.csv').open('a') as f:
        f.write((tmp_path/'summary.csv').read_text().splitlines()[1]+'\n')
    with pytest.raises(ValueError, match='duplicate'):
        audit.check_official(tmp_path, scores)


def test_noninteger_or_negative_counts_refused():
    with pytest.raises(ValueError):
        audit.metrics(np.zeros((18, 18)))
    with pytest.raises(ValueError):
        audit.metrics(np.full((18, 18), -1))


def test_log_with_zero_trucks_still_affects_pooled_score(monkeypatch):
    monkeypatch.setattr(audit, 'geography', lambda: (audit.src.SIX[-3:], audit.src.SIX[:1]))
    panel = {k: np.zeros((2, 6, 5, 18, 18), np.uint32) for k in audit.ARMS}
    for x in panel.values():
        x[:, 0, :, 10, 10] = 1
    panel['longer'][:, 5, :, 3, 10] = 1
    panel['reflect'][:, 5, :, 3, 3] = 1
    contributions, flows = audit.contribution_tables(panel)
    same, = [r for r in contributions if r['subset'] == 'same_logs' and r['seed'] == 'mean']
    assert same['truck_fn_3d'] == 0
    assert same['truck_fp_3d'] == pytest.approx(50/17)
    assert same['bus_fn_4d'] == pytest.approx(100/17)
    assert same['miou_2s'] == pytest.approx(150/17)
    assert same['occupied_confusion_4d'] == pytest.approx(150/17)
    assert same['occupied_as_free_4d'] == same['free_as_occupied_4d'] == 0
    assert len(flows) == 2
    assert all(row['gt'] == 'bus' and row['pred'] == 'truck' for row in flows)


def test_signed_allocation_matches_nonlinear_scores_for_random_support(monkeypatch):
    monkeypatch.setattr(audit, 'geography', lambda: (audit.src.SIX[-3:], audit.src.SIX[:1]))
    gen = np.random.default_rng(159)
    base = gen.integers(0, 8, size=(2, 6, 5, 18, 18), dtype=np.uint32)
    base[:, :, 1, 7] = 0
    changed = np.roll(base, 3, axis=-1)
    panel = dict(longer=base, reflect=changed)
    detail, rows = audit.contribution_tables(panel)
    scores = audit.make_tables(panel)[1]
    for end in audit.ENDS:
        for seed in (0, 1, 'mean'):
            ref, = [r for r in scores if r['subset'] == 'all' and r['seed'] == seed]
            for metric in audit.GROUPS:
                key = metric+'_'+end
                for subset in (['all'], ['same_logs', 'separate_logs'], audit.src.SIX, audit.src.PAIRS):
                    value = sum(r[key] for r in detail if r['subset'] in subset and r['seed'] == seed)
                    assert value == pytest.approx(ref[key], abs=1.e-11)
        total = sum(r['miou_pp_'+end] for r in rows if r['subset'] == 'all')
        assert total == pytest.approx(ref['miou_'+end], abs=1.e-11)
    for a, b in zip(audit.allocate_errors(base, changed), audit.allocate_errors(changed, base)):
        np.testing.assert_array_equal(a, -b)
    changed[0, 0, 0, 0, 0] += 1
    with pytest.raises(ValueError, match='support'):
        audit.allocate_errors(base, changed)


def test_product_rule_separates_tp_and_fp_like_v150():
    # One class increases from 2/4 to 3/6. Mean IoU is unchanged. Its
    # recovered true positives exactly cancel the two additional false ones.
    panel = np.zeros((1, 1, 1, 18, 18), np.int64)
    a = panel.copy()
    b = panel.copy()
    a[0, 0, 0, 7, 7], a[0, 0, 0, 7, 17], a[0, 0, 0, 17, 17] = 2, 2, 2
    b[0, 0, 0, 7, 7], b[0, 0, 0, 7, 17], b[0, 0, 0, 17, 7] = 3, 1, 2
    fn, fp = audit.allocate_errors(a, b)
    assert fn.sum() == pytest.approx((1/4+1/6)*50/17)
    assert fp.sum() == pytest.approx(-fn.sum())


def test_reflection_phase_sign_and_mean_pool_control():
    import torch
    x = torch.randn(4, 8, 96, generator=torch.Generator().manual_seed(167))
    direct = torch.stack([x, x.flip(-1)])
    pooled = phase.profile(torch.nn.functional.avg_pool2d(direct, 2, 2))
    assert phase.STEPS[np.argmax(pooled)] == 0 and pooled[2] == pytest.approx(1.)
    slipped = torch.stack([x, x.roll(-1, -1).flip(-1)])
    for score in (phase.profile(slipped), phase.profile(slipped.softmax(1), depth=True)):
        assert phase.STEPS[np.argmax(score)] == -1
        assert score[1] == pytest.approx(1.)
    with pytest.raises(ValueError, match='Invalid'):
        phase.profile(torch.zeros(3, 1, 1, 1))


def test_sweep_tolerance_and_ring_rms():
    stamps = np.array([25000, 75000])
    assert clock.closest(stamps, 0) == 0
    assert clock.closest(stamps, 50000) == 0
    assert clock.closest(stamps, 100001) is None
    a, b = np.eye(3), np.array([[0., -1., 3.], [1., 0., 4.], [0., 0., 1.]])
    assert clock.ring(a, b) == pytest.approx(np.sqrt(800.+25.))
    assert clock.ring(b, a, radius=0.) == pytest.approx(5.)


def test_sweep_comparison_uses_only_observed_targets():
    def planar(x):
        return x[np.ix_([0, 1, 3], [0, 1, 3])]
    key, later = np.eye(4), np.eye(4)
    later[0, 3] = 1.
    x = clock.score_clock(np.eye(3), (0, key), (550000, later),
                          (np.array([500000]), np.stack([key])), 1, planar)
    assert x['residual_us'] == 50000 and x['near_residual_us'] == 0
    assert x['keyframe_error_m'] == x['target_shift_m'] == 1.
    assert x['near_error_m'] == 0.
    x = clock.score_clock(np.eye(3), (0, key), (550000, later),
                          (np.array([550000]), np.stack([later])), 1, planar)
    assert x['supported'] == 0 and x['keyframe_error_m'] == 1. and x['near_error_m'] is None


def test_supports_reject_missing_horizon(monkeypatch):
    monkeypatch.setattr(audit, 'geography', lambda: (audit.src.SIX[-3:], audit.src.SIX[:1]))
    label = {k: int(k == 'truck') for k in audit.src.LABELS}
    rows = [dict(scene=name, visible=1, step=j, **label) for name in audit.src.SIX for j in range(5)]
    totals = audit.supports(rows)
    assert totals[0]['truck'] == 6 and 'truck' not in totals[0]['absent']
    with pytest.raises(ValueError, match='support'):
        audit.supports(rows[:-1])


def test_anchor_groups_and_matched_horizons():
    z = np.eye(4)
    assert audit.ego_status(z) == 'slow'
    z[0, 3] = .4
    assert audit.ego_status(z) == 'straight'
    z[1, 0] = -np.tan(np.deg2rad(1.1))
    assert audit.ego_status(z) == 'turn'
    ledger = []
    panel = {a: np.zeros((2, 3, 5, 18, 18), np.int64) for a in audit.ARMS}
    labels = {k: int(k == 'car') for k in audit.src.LABELS}
    for i, n in enumerate([100, 80, 26]):
        ledger.extend(dict(step=0, ego=audit.EGO[i], scene=audit.src.SIX[i],
                           **labels) for _ in range(n))
        panel['longer'][:, i, :, 4, 4] = n
        panel['reflect'][:, i, 0, 4, 4] = n
        panel['reflect'][:, i, 1:, 4, 17] = n
    ledger.append(dict(step=0, ego='', scene=audit.src.SIX[0], **labels))
    rows = audit.matched_horizons(panel, ledger)
    total, = [r for r in rows if r['seed'] == 'mean' and r['group'] == 'complete'
              and r['mode'] == 'delta']
    assert total['anchors'] == 206 and total['miou_3d'] == 0.
    assert total['two_minus_now'] == pytest.approx(-100/17)
    ledger[0]['car'] = 2
    with pytest.raises(ValueError, match='support'):
        audit.matched_horizons(panel, ledger)


def test_version_comparison_distinguishes_inputs_from_code():
    ref = {k: 'unchanged' for k in ('v131_inputs.json', 'student_backbone.npz', 'rgb_archive.py',
                                   'eval_real_nuscenes_v7.py', 'loop')}
    old = dict(identity=dict(mode='open', code=ref, anchors=list(range(137)), seed=0),
               training=curve()[:3])
    new = copy.deepcopy(old)
    new['training'] = curve()
    new['identity'].update(mode='reflect', initial_lr={}, epochs=6, order_sha256='schedule')
    new['identity']['code']['loop'] = 'revision'
    assert duration.bind(old, new) == ['loop']
    new['identity']['code']['student_backbone.npz'] = 'different'
    with pytest.raises(ValueError, match='inputs'):
        duration.bind(old, new)
    new['identity']['seed'] = 1
    with pytest.raises(ValueError, match='origins'):
        duration.bind(old, new)


def test_additive_duration_contrasts(monkeypatch):
    monkeypatch.setattr(audit, 'geography', lambda: (audit.src.SIX[-3:], audit.src.SIX[:1]))
    panel = {k: np.zeros((2, 6, 5, 18, 18), np.int64) for k in duration.MODES}
    for j, m in enumerate(duration.MODES):
        panel[m][:, :, :, 4, 4] = j
        panel[m][:, :, :, 4, 17] = 2-j
    rows = duration.contrasts(panel)
    assert len(rows) == len(list(audit.subsets()))*9
    assert rows[0]['miou_3d'] == pytest.approx(50/17)
    for k in ('miou_3d', 'miou_4d', 'miou_2s', 'f1', 'f4'):
        assert rows[1][k] == pytest.approx(rows[0][k]+rows[2][k])
