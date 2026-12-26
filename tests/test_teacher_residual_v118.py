"""CPU-only checks for the train-scene conditional teacher probe."""
import numpy as np
import pytest

from tools.eval import teacher_residual_v118 as probe


def test_simplex_projection_preserves_probabilities_and_permutations():
    scores = np.array([[1.2, .4, -.6], [.2, .5, .3], [-1., -2., -3.]])
    expected = np.array([[.9, .1, 0.], [.2, .5, .3], [1., 0., 0.]])
    np.testing.assert_allclose(probe.simplex(scores), expected, atol=1e-12)
    np.testing.assert_allclose(probe.simplex(scores[:, ::-1]), expected[:, ::-1], atol=1e-12)
    with pytest.raises(ValueError):
        probe.simplex(np.array([[.1, np.nan]]))


def test_split_teacher_preserves_camera_row_and_orthogonal_groups():
    q = np.eye(19)[np.arange(16).reshape(2, 2, 4)]
    blocks = probe.teacher_blocks(q)
    np.testing.assert_allclose(blocks['row'], np.broadcast_to(q.mean(2, keepdims=True), q.shape))
    np.testing.assert_allclose(blocks['shift'], q[:, :, [2, 3, 0, 1]])
    np.testing.assert_allclose(blocks['coarse'] + blocks['fine'], q, atol=1e-12)
    np.testing.assert_allclose(blocks['shift_fine'], np.roll(blocks['fine'], 2, axis=2))
    for group in probe.TEACHER_GROUPS:
        np.testing.assert_allclose(blocks['fine'][..., group].sum(-1), 0., atol=1e-12)
    assert probe.MISSING == (0, 5, 8, 9, 12)


def test_held_out_target_does_not_affect_fit():
    x = np.array([[1., 0.], [1., 1.]])
    residual = np.array([[.5, -.5], [0., 0.]])
    train = probe.moments(x, residual)
    by_scene = {'a': train, 'b': train, 'c': probe.moments(x, -residual)}
    w = probe.held_out_fit(by_scene, 'c', [0, 1])
    expected = np.linalg.solve(x.T @ x + 2*probe.RIDGE*np.eye(2), x.T @ residual)
    np.testing.assert_allclose(w, expected, atol=1e-12)
    by_scene['c'] = probe.moments(x, 3*residual)
    np.testing.assert_allclose(probe.held_out_fit(by_scene, 'c', [0, 1]), w, atol=1e-12)
    with pytest.raises(ValueError):
        probe.held_out_fit(by_scene, 'unknown', [0])


def test_expected_brier_includes_false_positives_and_fractional_labels():
    y = np.array([[1., 0.], [.25, .75]])
    p = np.array([[.6, .4], [.8, .2]])
    result = probe.totals(y, p)
    # E[(onehot-p)^2] for each coordinate, summed across both cells.
    np.testing.assert_allclose(result['brier'], [.16 + .25*.04 + .75*.64]*2)
    np.testing.assert_allclose(result['mass'], [1.25, .75])
    np.testing.assert_allclose(result['hit'], [1.25, 0.])
    np.testing.assert_allclose(result['pred'], [2., 0.])
    np.testing.assert_allclose(result['positive_loss'] + result['negative_loss'], result['brier'])
    with pytest.raises(ValueError):
        probe.totals(np.zeros_like(y), p)


def test_fine_features_do_nothing_when_the_teacher_is_uniform():
    rng = np.random.default_rng(42)
    p = rng.dirichlet(np.ones(17), 8)
    y = np.eye(17)[np.arange(8)]
    blocks = probe.teacher_blocks(np.full((1, 2, 4, 19), 1/19))
    x, arms = probe.design(p, {k: v.reshape(8, 19) for k, v in blocks.items()})
    stats = {k: probe.moments(x, y - p) for k in ('a', 'b')}
    fits = {}
    for variant in ('coarse', 'aligned', 'shift_fine'):
        ids = arms[variant]
        fits[variant] = x[:, ids] @ probe.held_out_fit(stats, 'a', ids)
    np.testing.assert_allclose(fits['aligned'], fits['coarse'], atol=1e-12)
    np.testing.assert_allclose(fits['aligned'], fits['shift_fine'], atol=1e-12)


def test_richer_student_uses_no_neighboring_camera_or_horizontal_wrap():
    p = np.eye(17, dtype=np.float32)[np.zeros((2, 3, 4), dtype=int)]
    p[0, 0, 0] = np.eye(17)[1]
    ctx = probe.student_context(p)
    # First 17 columns give row mean, then a clipped 3 by 3 patch mean.
    np.testing.assert_allclose(ctx[0, 0, :, 1], .25)
    np.testing.assert_allclose(ctx[0, 0, :, 18], [.25, 1/6, 0., 0.], atol=1e-7)
    np.testing.assert_allclose(ctx[1, :, :, [1, 18]], 0.)
    np.testing.assert_allclose(ctx[0, 2, :, 18], 0.)
