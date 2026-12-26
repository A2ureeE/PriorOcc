"""Offline-only diagnostics for the paired frozen RGB heads."""
import numpy as np
import pytest
import torch

from tools.eval import audit_groups_v133 as a


def test_dense_extra_matches_full_grid_and_ignores_unrequested_or_occluded_hits():
    grid = {k: (0., n, 1.) for k, n in zip('xyz', (8, 8, 2))}
    # The 4x4 offsets hit each of the voxels of a 4x4 block exactly once.
    depth, row, col = torch.meshgrid(torch.tensor([.5, 1.5]), torch.tensor([2., 6.]),
                                     torch.tensor([2., 6.]), indexing='ij')
    points = torch.stack([col, row, depth], -1)[None]
    gt = torch.full((8, 8, 2), 17)
    gt[:, :, 1] = 7
    gt[:2, :, 0] = 3
    valid = torch.ones_like(gt, dtype=torch.bool)
    valid[:1, :, 0] = False
    request = torch.tensor([[[True, False], [False, True]]])
    extra = a.dense_extra(points, gt, valid, grid, request)
    assert extra.shape == (1, 2, 2, 17)
    assert not extra[~request].any()
    # Four invisible front hits must not expose four pedestrians behind them.
    torch.testing.assert_close(extra[0, 0, 0, [3, 7]], torch.tensor([1/3, 2/3]))
    assert extra[0, 1, 1, 7] == 1.
    assert not a.dense_extra(points, gt, valid, grid, ~torch.ones_like(request)).any()
    assert not a.dense_extra(points, gt, ~torch.ones_like(valid), grid, request).any()


def test_strata_use_only_mapped_conflicts_and_never_double_count_dense_proxy():
    y = np.eye(17, dtype=np.float32)[[3, 7, 16, 16, 10, 10, 10]]
    y[4] = (y[4]+y[0])/2
    y[-2:] = 0.
    dense = np.zeros_like(y)
    dense[-1, 7] = 1.
    tags = np.array([4, 7, 255, 7, 3, 3, 7])
    masks = a.strata(y, dense, tags)
    assert np.flatnonzero(masks['visible']).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(masks['teacher_conflict']).tolist() == [0, 3]
    assert np.flatnonzero(masks['vehicle_conflict']).tolist() == [0]
    assert np.flatnonzero(masks['vru_conflict']).tolist() == [3]
    assert np.flatnonzero(masks['mixed']).tolist() == [4]
    assert np.flatnonzero(masks['dense_proxy']).tolist() == [6]
    assert np.flatnonzero(masks['unresolved']).tolist() == [5]
    np.testing.assert_array_equal(masks['dense_proxy'] | masks['unresolved'], masks['unprojected'])
    with pytest.raises(ValueError):
        a.strata(y, y, tags)


def test_unresolved_exposure_is_never_recorded_as_false_positive():
    before = np.array([3, 7, 16, 10])
    after = np.array([4, 16, 7, 7])
    row = a.transitions(before, after, None)
    assert row['ped_pred'] == 2 and row['ped_added'] == 2 and row['ped_removed'] == 1
    assert row['ped_fp'] is row['ped_tp'] is row['ped_fp_added'] is row['ped_fp_removed'] is None
    assert row['dynamic_flips'] == 2 and row['vehicle_flips'] == 1
    assert row['other_flips'] == 1 and row['dynamic_fp'] is None
    y = np.eye(17)[[3, 16, 16, 7]]
    y[2] = .25*y[3] + .75*y[2]
    known = a.transitions(before, after, y)
    assert known['ped_tp'] == 1.25 and known['ped_fp'] == .75
    assert known['ped_fp_added'] == .75 and known['ped_fp_removed'] == 1
    assert known['ped_fp_veg'] == .75 and known['bus_tp_to_car'] == 1
    assert known['dynamic_fp'] == .75
    with pytest.raises(ValueError):
        a.transitions(before, after, np.zeros_like(y))


def test_visible_scores_match_reference_and_lock_has_no_probability_metrics():
    rng = np.random.default_rng(5)
    p = rng.dirichlet(np.ones(17), 130).astype(np.float32)
    p[:10] = p[0]
    y = rng.dirichlet(np.ones(17), 130).astype(np.float32)
    scores = a.visible_scores(y, p.argmax(1), p)
    hard = a.visible_scores(y, p.argmax(1), None)
    reference = a.t.class_scores(y, p)
    for k, name in enumerate(a.t.NAMES):
        for field in ('mass', 'pred', 'tp', 'fp', 'iou', 'recall', 'precision', 'fp_from_vegetation'):
            assert scores[k][field] == pytest.approx(reference[name][field])
            assert hard[k][field] == pytest.approx(reference[name][field])
        assert scores[k]['brier'] == pytest.approx(reference[name]['brier'])
        assert hard[k]['brier'] is hard[k]['ap'] is None
        if k in a.v.SHARED:
            assert scores[k]['ap'] == pytest.approx(reference[name]['ap'])


def test_fixed_17_macro_zero_for_undefined_and_leave_one_subtracts_mass():
    y = np.eye(17)[[3, 7, 7, 3]]
    pred = np.array([3, 3, 7, 7])
    scores = a.visible_scores(y, pred, None)
    only = a.visible_scores(y[:2], pred[:2], None)
    whole = a.ious(scores)
    partial = a.ious(scores, only)
    assert whole[3] == whole[7] == pytest.approx(1/3)
    assert partial[3] == 0. and partial[7] == .5 and partial.mean() == pytest.approx(.5/17)


def test_predictions_are_label_free_and_guards_are_exact():
    rng = torch.Generator().manual_seed(7)
    weights = {name: torch.randn(17, 257, generator=rng) for name in a.v.ARMS}
    features = [torch.randn(2, 3, 5, 256, generator=rng) for _ in range(2)]
    outputs = a.predict(weights, features)
    assert set(outputs) == set(a.ARMS)
    assert outputs['coarse'].shape == (60, 17) and outputs['lock_within'].shape == (60,)
    before = outputs['coarse'].argmax(1)
    folded = outputs['fold_within'].argmax(1)
    locked = outputs['lock_within']
    np.testing.assert_array_equal(a.v.lock_decisions(before, folded), locked)
    assert a.transitions(before, folded, None)['other_flips'] == 0
    assert a.transitions(before, locked, None)['dynamic_flips'] == 0
    assert a.transitions(before, locked, None)['old_nonshared_flips'] == 0


def test_mass_transfer_preserves_11_classes_and_both_foreground_probabilities():
    rng = np.random.default_rng(23)
    b = rng.dirichlet(np.ones(17), 100).astype(np.float32)
    f = rng.dirichlet(np.ones(17), 100).astype(np.float32)
    y = np.eye(17)[rng.integers(17, size=100)]
    merged = a.transfer_mass(b, f)
    other = [k for k in range(17) if k not in a.v.SHARED]
    np.testing.assert_array_equal(merged[:, other], b[:, other])
    for group in (a.v.SHARED, a.t.cs.DYNAMIC):
        np.testing.assert_allclose(merged[:, group].sum(1), b[:, group].sum(1), atol=2.e-7)
    def fractions(p):
        return p[:, a.v.SHARED] / p[:, a.v.SHARED].sum(1, keepdims=True)
    np.testing.assert_allclose(fractions(merged), fractions(f), atol=2.e-7)
    drift = a.drift(b, merged, y, np.ones(len(y), dtype=bool))
    assert drift['dynamic_max'] < 1.e-7 and drift['binary_flips'] == 0
    assert drift['dynamic_brier'] == pytest.approx(a.drift(b, b, y, np.ones(len(y), bool))['dynamic_brier'])
    # A threshold based on summed probability can be unchanged even when argmax changes.
    b = np.zeros((1, 17), dtype=np.float32)
    b[:, [3, 7, 16]] = [.3, .3, .4]
    f = b.copy()
    f[:, [3, 7]] = [.1, .5]
    assert b.argmax() == 16 and a.transfer_mass(b, f).argmax() == 7
    with pytest.raises(ValueError):
        a.transfer_mass(b, np.zeros_like(b))


def test_grouping_exactly_removes_one_vehicle_conditional_term():
    rng = torch.Generator().manual_seed(33)
    z = torch.randn(2, 17, 4, 3, generator=rng, requires_grad=True)
    q = torch.rand(2, 6, 4, 3, generator=rng)/6
    q[0, a.v.VEHICLE_COLS] = 0
    full = a.t.within_loss(z, q)
    ordinary = a.v.group_loss(z, q, 'ordinary')
    inside = -(q[:, a.v.VEHICLE_COLS]*z[:, a.v.VEHICLE].log_softmax(1)).sum(1).mean()
    torch.testing.assert_close(ordinary+inside, full)
    def grad(value):
        return torch.autograd.grad(value, z, retain_graph=True)[0]
    torch.testing.assert_close(grad(ordinary+inside), grad(full))
    stop = grad(a.v.group_loss(z, q, 'stop'))
    torch.testing.assert_close(stop[:, a.v.VRU], grad(full)[:, a.v.VRU])
    assert not stop[:, a.v.OTHER].any()


def test_partition_checks_pair_false_positives_and_reject_scored_unknown_cells():
    before, after = np.array([3, 7, 16]), np.array([7, 4, 7])
    y = np.eye(17)[before]
    parts = dict(all_cells=[0, 1, 2], visible=[0], unprojected=[1, 2], dense_proxy=[1], unresolved=[2])
    stats = []
    for arm, pred in (('coarse', before), ('other', after)):
        for name, take in parts.items():
            truth = None if name in a.NO_TRUTH else y[take]
            stats.append(dict(seed=0, arm=arm, scene='s', stratum=name,
                              **a.transitions(before[take], pred[take], truth)))
    a.verify_changes(stats)
    stats[-1]['ped_fp'] = 1.
    with pytest.raises(ValueError, match='Unsupported'):
        a.verify_changes(stats)
