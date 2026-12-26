"""CPU contracts for v144 data alignment, scoring and source checks."""
from math import comb
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import audit_v144 as audit
from tools.eval import camera_swap_v144 as swap
from tools.eval import provenance_v144 as source
from tools.eval import revisions_v144 as revisions
from tools.eval import tracks_v144 as tracks


def test_prefix_excludes_only_two_current_frames():
    scenes = ['x']*404
    for s, first, n in zip(audit.SCENES, audit.STARTS, audit.LENGTHS):
        scenes[first:first+n] = [s]*n
    expected = set()
    for pair in swap.pairing(scenes):
        for j, frame_pair in enumerate(zip(*pair)):
            for i, ids in zip(frame_pair, pair):
                for k, target in enumerate(swap.targets(ids, j)):
                    expected.add((scenes[i], i, target, k))
    assert len(audit.KEYS) == 714
    assert len(expected) == 160+4*138
    assert expected == {key for key, ok in zip(audit.KEYS, audit.COMMON) if ok}
    assert set(audit.KEYS)-expected == {('scene-0553', 119, 119, 0), ('scene-0916', 282, 282, 0)}
    scenes[79] = 'x'
    with pytest.raises(ValueError):
        list(swap.pairing(scenes))


def test_pairing_checks_history_and_camera_but_never_swaps_receiver_geometry():
    a = dict(token='A', K=torch.ones(2, 6, 3, 3), image_valid=torch.tensor([False, True]))
    b = dict(a, token='B')
    swap.check_pair(a, b)
    for wrong in (a, dict(b, K=b['K']+1), dict(b, image_valid=torch.tensor([True, True]))):
        with pytest.raises(ValueError):
            swap.check_pair(a, wrong)
    received = []

    def geometry(pose, k, device):
        assert device == 'cpu'
        return pose[0].item()

    def spatial(features, placeholder, points):
        received.append(points)
        return (features[None],)

    ar = SimpleNamespace(adapter=SimpleNamespace(frustum=geometry))
    model = SimpleNamespace(spatial=SimpleNamespace(forward_frame=spatial))
    streams = {}
    for ordinal in range(2):
        features = [torch.tensor([1.+ordinal, .1]), torch.tensor([.1, 2.+ordinal])]
        for side in (0, 1):
            row = dict(a, s2e=torch.tensor([0, 10+side]),
                       image_valid=torch.tensor([ordinal > 0, True]))
            pairs = swap.stage(ar, model, streams, side, row, features)
            for name, idx in [('real', side), ('swap', 1-side)]:
                old, now = pairs[name]
                assert int(now.argmax()) == idx
                if not ordinal:
                    assert not old.any()
                else:
                    assert int(old.argmax()) == idx and not torch.equal(old, now)
    assert received == [10, 10, 11, 11]*2
    with pytest.raises(ValueError):
        swap.stage(ar, model, {}, 1, row, features)


def test_sparse_sites_match_dense_readout():
    from tools.eval import forecast_paths as fp
    head = fp.PathHead('flux').eval()
    head.occupancy = fp.PathHead('dual').eval()
    rng = torch.Generator().manual_seed(144)
    pair = tuple(torch.rand(4, 4, 3, 18, generator=rng).half() for _ in range(2))
    table = torch.randint(-1, 16, (16, 3), generator=rng)
    where = np.array([0, 3, 10, 28, 42, 46], np.int64)
    with torch.inference_mode():
        for p in head.parameters():
            p.copy_(torch.randn(*p.shape, generator=rng))
        for k in range(5):
            expected = head.decide(fp.query(pair, table), k).numpy()[where]
            result = swap.readout(fp, head, pair, table, where, k)
            np.testing.assert_array_equal(result, expected)


def test_confusion_errors_and_nonfree_geometry():
    cm = np.zeros((18, 18), np.int64)
    cm[7, [7, 17, 13, 15]] = [10, 4, 3, 1]
    cm[[17, 13], 7] = [5, 2]
    errors = audit.errors(7, cm)
    assert [errors[k] for k in ('gt', 'tp', 'to_free', 'to_other', 'from_free', 'from_other')] == [
        18, 10, 4, 4, 5, 2]
    assert errors['top_missed'] == '13=3|15=1'
    actual = audit.metric(cm)
    assert actual[7] == pytest.approx(100*10/25)
    assert actual[17] == pytest.approx(100*16/25)
    assert actual[8] == 0.


def test_ground_truth_change_is_rejected_even_with_equal_row_mass():
    cm = np.zeros((2, len(audit.KEYS), 18, 18), dtype=np.int32)
    cm[:, :, 17, 17] = 1
    truth = audit.validate_truth(cm)
    cm[:, 3, 17, 17] = 0
    cm[:, 3, 7, 17] = 1
    with pytest.raises(ValueError, match='histogram'):
        audit.validate_truth(cm)
    with pytest.raises(ValueError, match='targets'):
        audit.validate_truth(cm, truth, subset=True)
    cm[1, 3, 7, 17] = 2
    with pytest.raises(ValueError, match='Seed'):
        audit.validate_truth(cm)


def test_count_change_is_only_a_lower_bound():
    a = np.zeros((2, 2, 18, 18), np.int64)
    a[:, :, 4, 4] = 3
    b = a.copy()
    b[0, 0, 4, 4] -= 1
    b[0, 0, 4, 17] += 1
    assert audit.changes(a, b, np.ones(2, bool)) == dict(
        rows=4, changed_rows=1, min_disagreements=1, visible=12)
    b[1, 1, 4, 4] += 1
    with pytest.raises(ValueError):
        audit.changes(a, b, np.ones(2, bool))


def test_error_attribution_includes_absent_labels_and_two_types_of_fp():
    a = np.zeros((18, 18), np.int64)
    b = a.copy()
    a[7, [17, 13, 7]] = [5, 2, 3]
    b[7, [17, 13, 7]] = [4, 2, 4]
    a[17, [7, 17]] = [1, 40]
    b[17, [7, 17]] = [39, 2]
    a[13, [7, 13]] = [1, 1]
    b[13, [7, 13]] = [2, 0]
    t = audit.error_terms(a, b)
    np.testing.assert_allclose(t.sum(-1), (audit.metric(a)-audit.metric(b))[:17], atol=1.e-12)
    assert t[7, 0] < 0 and t[7, 1] == 0 and t[7, 2] > t[7, 3] > 0
    assert not t[5].any()
    np.testing.assert_allclose(audit.error_terms(b, a), -t)


def test_delete_scene_before_ranking_and_equal_horizon_weights():
    a = np.zeros((2, 4, 5, 18, 18), np.int64)
    b = np.zeros_like(a)
    a[:, 0, :, 4, 4] = 1000
    b[:, 0, :, 4, 17] = 1000
    a[:, 1:, :, 4, 17] = 10
    b[:, 1:, :, 4, 17] = 10
    a[:, 1:, 1, 7, 7] = 1
    b[:, 1:, 1, 7, 17] = 1
    a[:, 1:, 2:, 7, 17] = 100
    b[:, 1:, 2:, 7, 17] = 100
    rows = {(r['n'], r['scenes'], r['group']): r for r in audit.sensitivity('x', a, b)
            if r['seed'] == 'mean'}
    subset = '0553+0796+0916'
    assert rows[4, '0103+0553+0796+0916', 'all17']['current'] == pytest.approx(100/17*1000/1030)
    assert rows[3, subset, 'all17']['current'] == 0
    assert rows[3, subset, 'all17']['future'] == pytest.approx(25/17)
    assert rows[3, subset, 'no_top1_gain']['future'] == 0
    assert rows[3, subset, 'no_top1_gain']['excluded'].split('|')[1] == '7'


def test_exact_permutation_keeps_seeds_and_horizons_together():
    a = np.zeros((2, 4, 5, 18, 18), np.int64)
    b = np.zeros_like(a)
    a[..., 4, 4] = 1
    b[..., 4, 17] = 1
    row = next(audit.paired_swaps('x', a, b))
    assert row['permutations'] == 16
    assert row['current_ge'] == row['future_ge'] == 1
    row = next(audit.paired_swaps('x', a, a))
    assert row['current_ge'] == row['future_ge'] == 16


def test_exchange_interaction_subtracts_swapped_gain():
    bank = {}
    for name, hits in [('gpu_locked', 3), ('gpu_open', 7), ('cpu_locked_real', 4),
                       ('cpu_open_real', 7), ('cpu_locked_swap', 1), ('cpu_open_swap', 2)]:
        cm = np.zeros((2, 4, 5, 18, 18), np.int64)
        cm[..., 7, 7], cm[..., 7, 17] = hits, 10-hits
        bank[name] = cm
    item = next(r for r in audit.exchange_effects(bank) if r['group'] == 'pedestrian')
    assert [item[k] for k in ('gain_gpu', 'gain_real', 'gain_swap', 'interaction', 'replay_drift')] == [
        40., 30., 10., 20., -10.]


def test_motion_requires_identical_site_and_box_counts():
    records = {(z, m, s, 4, 7, 'vacated'): np.array([1, 2, 0, 1, 0])
               for z in (0, 1) for m in ('real', 'swap') for s in audit.SCENES}
    audit.check_motion(records, ('real', 'swap'), cpu=True)
    records[0, 'swap', audit.SCENES[0], 4, 7, 'vacated'][1] += 1
    with pytest.raises(ValueError):
        audit.check_motion(records, ('real', 'swap'), cpu=True)


def test_sampling_probability_without_replacement():
    for n in range(1, 16):
        for k in range(n+1):
            for d in range(1, n+1):
                assert source.omission(k, n, d) == pytest.approx(comb(n-k, d)/comb(n, d))
    with pytest.raises(ValueError):
        source.omission(0, 10, 11)


def test_line_endings_are_checked_without_normalizing_the_raw_digest():
    lf = revisions.variants(b'a\nb\n')
    crlf = revisions.variants(b'a\r\nb\r\n')
    assert lf['raw'] == crlf['lf'] and crlf['raw'] == lf['crlf']
    assert crlf['raw'] != lf['raw']


def test_pose_scale_and_translation_round_trip():
    q = np.sqrt(.5)
    r = dict(rotation=[q, 0, 0, q], translation=[20000.25, -12345., 1.],
             camera_intrinsic=[[10., 0., 12.], [0., 12., 13.], [0., 0., 1.]])
    p = source.pose(r)
    np.testing.assert_allclose(p[:3, :3] @ [1., 0., 0.], [0., 1., 0.], atol=1.e-10)
    ext, k = source.calibrated_view(dict(width=1408, height=512), p, p, r)
    np.testing.assert_allclose(ext, p, atol=1.e-10)
    np.testing.assert_allclose(k, [[5., 0., 5.75], [0., 6., 6.25], [0., 0., 1.]])


def test_motion_unique_membership_and_repeated_sites():
    point = np.array([0, 0, 0])
    y = np.full((3, 3, 3), 17, np.uint8)
    y[tuple(point)] = 4
    ext = np.eye(4)
    ext[:3, 3] = tracks.ORIGIN+tracks.SPACING*.5
    box = 4, True, ext, np.full(3, .1)
    mask = np.ones_like(y, bool)
    seen = tracks.sites(y, mask, np.eye(4), {'a': box}, False)
    assert seen['a'].shape == (1, 3)
    assert not tracks.sites(y, mask, np.eye(4), {'a': box, 'b': box}, False)
    points = np.repeat(seen['a'], 3, 0)
    assert not len(tracks.empty(points, np.eye(4), y == 17))
    assert len(tracks.empty(points, np.eye(4), mask)) == 1
    c = tracks.concentration({'a': 8, 'b': 2})
    assert c['largest_pct'] == 80.
    assert c['effective_tracks'] == pytest.approx(1/.68)
