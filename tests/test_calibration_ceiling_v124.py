import itertools

import numpy as np
import pytest

from tools.eval import calibration_ceiling_v124 as c


def test_transition_profiles_equal_actual_argmax_even_at_ties():
    rng = np.random.default_rng(124)
    y = rng.integers(0, 18, 91, dtype=np.uint8)
    p = rng.integers(0, 5, (len(y), 17)).astype(np.float32)
    p[:3] = 0
    p[1, :2] = [4, 1]
    p[2, :2] = [1, 4]
    p[3:6, 0] = 20
    original = p.copy()
    base, fixed, prof, ranks, ambiguous = c.profiles(y, p)
    np.testing.assert_array_equal(p, original)
    np.testing.assert_array_equal(base, c.confusion(y, p.argmax(1)))
    assert not ambiguous[3:6].any() and ambiguous[:3].all()
    for k, w in enumerate(c.GRID):
        for label in range(17):
            logits = p.astype(float)
            logits[:, label] *= w
            win = logits.argmax(1) == label
            np.testing.assert_array_equal(prof[label, k],
                                          [(win & (y == label)).sum(), (win & (y != label)).sum()])
    for label in range(17):
        candidates = p[y == label].astype(float)
        ranks_naive = np.argsort(-candidates, axis=1, kind='stable')
        index = np.where(ranks_naive == label)[1]
        expected = np.bincount(index.clip(max=3), minlength=4)
        candidates[:, label] *= 4
        np.testing.assert_array_equal(ranks[label, :4], expected)
        assert ranks[label, 4] == (candidates.argmax(1) == label).sum()
    for _ in range(10):
        scaled = p * rng.uniform(.5, 2., 17)
        predicted = scaled.argmax(1)
        np.testing.assert_array_equal(fixed + c.confusion(y[ambiguous], predicted[ambiguous]),
                                      c.confusion(y, predicted))


def test_only_train_scene_labels_are_eligible():
    with pytest.raises(ValueError, match='six training scenes'):
        c.choose_sites({'scenes': ['scene-0553']}, [0], 8)


def test_hard_constants_do_not_see_held_labels_and_ignore_empty_classes():
    cm = np.zeros((6, 5, 18, 18), dtype=np.int64)
    profile = np.zeros((6, 5, 17, len(c.GRID), 2), dtype=np.int64)
    scales, indices, votes = c.fit(cm, profile, 3, 8)
    assert (scales == 1).all() and (indices == c.NEUTRAL).all() and not votes.any()
    # Class 4 wins more TP at the same threshold in three fitting scenes.
    cm[:3, :, 4, 5] = 1000
    profile[:3, :, 4, c.NEUTRAL+2:, 0] = 1000
    before = c.fit(cm, profile, 3, 8)
    assert before[0][c.MODES.index('guard'), 4] == c.GRID[c.NEUTRAL+2]
    assert 1 < before[0][c.MODES.index('matched'), 4] <= 2
    cm[3] = 999
    profile[3] = 10000
    for old, new in zip(before, c.fit(cm, profile, 3, 8)):
        np.testing.assert_array_equal(old, new)
    cm[2] = profile[2] = 0
    after = c.fit(cm, profile, 3, 8)[0]
    assert after[c.MODES.index('guard'), 4] == 1 and after[c.MODES.index('solo'), 4] > 1


def test_crossfit_exact_hard_confusions_include_both_free_error_types():
    rng = np.random.default_rng(7124)
    base = np.zeros((6, 5, 18, 18), dtype=np.int64)
    locked = np.zeros_like(base)
    profiles = np.zeros((6, 5, 17, len(c.GRID), 2), dtype=np.int64)
    rivals = np.zeros((6, 5, 17, len(c.GRID) + 1, 17, 2), dtype=np.int64)
    ranks = np.zeros((6, 5, 17, 5), dtype=np.int64)
    blocks = [[] for _ in range(6)]
    original = {}
    for s, k in itertools.product(range(6), range(5)):
        y = rng.integers(0, 18, 37, dtype=np.uint8)
        p = rng.random((len(y), 17), dtype=np.float32)
        p[:5, 3] = 99
        base[s, k], locked[s, k], profiles[s, k], ranks[s, k], keep = c.profiles(y, p, rivals[s, k])
        base[s, k, 1, 17] = locked[s, k, 1, 17] = 20
        blocks[s].append((k, y[keep], p[keep]))
        original[s, k] = y, p
    result = c.crossfit(base, locked, profiles, ranks, blocks, 1, rivals)
    assert result['all_train_scales'].shape == (len(c.ALL_MODES), 17)
    limits = c.ceilings(result)
    assert (limits['scene_oracle'] >= limits['step_oracle'] - 1.e-10).all()
    assert (limits['step_oracle'] >= limits['actual_iou'] - 1.e-10).all()
    assert (limits['top3'] >= limits['top2']).all()
    training_scores = c.displaced(profiles, rivals)
    before = c.fit_cost(base, training_scores, 0)
    changed = training_scores.copy()
    changed[0] = 0
    np.testing.assert_array_equal(c.fit_cost(base, changed, 0), before)
    support = base[..., :17, :].sum(-1)
    for left, right in zip(c.select_one(training_scores, support, 0), c.select_one(changed, support, 0)):
        assert left[:3] == right[:3]
        for a, b in zip(left[3:], right[3:]):
            np.testing.assert_array_equal(a, b)
    choices, checked = c.check_transfer(result, dict(run='toy', seed=0))
    assert len(choices) == 18 and len(checked) == 3
    in_sample = list(c.single_grid(result, dict(run='toy', seed=0)))
    selected = [sum([r['in_sample_3d'], r['in_sample_4d']]) for r in in_sample if r['selected']]
    best = max(r['in_sample_3d'] + r['in_sample_4d'] for r in in_sample)
    assert len(selected) <= 1 and sum(selected) == pytest.approx(best, abs=1.e-10)
    for row in choices:
        if row['label'] == 'none':
            assert abs(row['held_3d']) < 1.e-10 and abs(row['held_4d']) < 1.e-10
        elif row['method'] == 'inner_delete':
            assert min(row['inner_min_3d'], row['inner_min_4d']) > 0
        elif row['method'] == 'worst_scene':
            assert min(row['scene_min_3d'], row['scene_min_4d']) > 0
    for s, k in original:
        y, p = original[s, k]
        for j, scales in enumerate(result['scales'][s]):
            direct = c.confusion(y, (p * scales).argmax(1))
            direct[1, 17] = 20
            np.testing.assert_array_equal(result['cm'][j, s, k], direct)
        for label in range(17):
            w = result['scales'][s, c.MODES.index('solo'), label]
            ix = np.where(c.GRID == w)[0][0]
            np.testing.assert_array_equal(result['solo'][s, k, label], profiles[s, k, label, ix])


def test_displaced_class_cost_matches_exhaustive_relabeling():
    y = np.arange(18, dtype=np.uint8)
    p = np.random.default_rng(124).integers(0, 5, size=(18, 17)).astype(np.float32)
    p[0] = 0
    hist = np.zeros((17, len(c.GRID) + 1, 17, 2), dtype=np.int64)
    _, _, profile, _, _ = c.profiles(y, p, hist)
    all_labels = c.displaced(profile[None, None], hist[None, None])[0, 0]
    for label, ix in itertools.product(range(17), range(len(c.GRID))):
        values = p.astype(np.float64)
        values[:, label] *= c.GRID[ix]
        cm = c.confusion(y, values.argmax(1))
        np.testing.assert_array_equal(all_labels[label, ix, :, 0], cm.diagonal()[:17])
        np.testing.assert_array_equal(all_labels[label, ix].sum(-1), cm.sum(0)[:17])


def test_labelwise_scene_ceiling_matches_all_pooled_threshold_assignments():
    rng = np.random.default_rng(124)
    counts = rng.integers(0, 5, (4, 3, 2, 5, 2)).cumsum(-2)
    support = np.full((4, 3, 2), 25)
    expected = np.zeros((3, 2))
    for assignment in itertools.product(range(5), repeat=4):
        selected = np.stack([counts[s, :, :, j] for s, j in enumerate(assignment)]).sum(0)
        expected = np.maximum(expected, selected[..., 0] / (support.sum(0) + selected[..., 1]))
    np.testing.assert_allclose(c.scene_oracle(counts, support), expected, rtol=0, atol=1.e-12)
    assert not c.scene_oracle(counts * 0, support * 0).any()


def test_opposite_scene_bias_can_disappear_when_counts_are_pooled():
    cm = np.zeros((2, 5, 18, 18), dtype=np.int64)
    cm[0, :, 2, 3] = cm[1, :, 3, 2] = 100
    cm[0, :, 17, 0] = cm[1, :, 0, 17] = 500  # Held gate errors do not contribute.
    rates = c.balance_rates(cm)
    np.testing.assert_allclose(rates['local_tv'], 100.)
    np.testing.assert_allclose(rates['pooled_tv'], 0.)
    np.testing.assert_allclose(rates['cancellation'], 100.)
    np.testing.assert_allclose(rates['macro_error'], 200. / 17)
