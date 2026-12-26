"""Invariants of the CPU leave-one-scene-out head experiment."""
import inspect

import numpy as np
import pytest
import torch

from tools.eval import learn_teacher_v122 as v


def test_weighted_rank_ties_and_permutation():
    q = torch.tensor([.5, .5, .9, .1])
    y = torch.tensor([.5, 1., .5, 1.])
    # Tied middle group has 1.5 positive mass out of 3.
    expected = torch.tensor([3.5/3, 3.5/3, 5.5/3, 1/3])
    torch.testing.assert_close(v.rank_weights(q, y), expected)
    torch.testing.assert_close(v.rank_weights(q.flip(0), y.flip(0)), expected.flip(0))
    torch.testing.assert_close(v.rank_weights(torch.ones_like(q), y), torch.ones_like(q))
    with pytest.raises(ValueError):
        v.rank_weights(torch.tensor([float('nan')]), torch.ones(1))


def test_rank_preserves_per_camera_per_class_mass_and_protects_vegetation():
    y = torch.zeros(2, 17, 1, 4)
    y[0, 7] = 1.
    y[1, 7, 0, 0] = 1.
    y[1, 16, 0, 1] = 1.
    y[1, 8, 0, 2] = 1.
    q = torch.zeros(2, 19, 1, 4)
    q[:, 11] = torch.tensor([.1, .2, .3, .4])
    q[:, 8] = 1. - q[:, 11]
    right = v.reweight(y, q, False)
    wrong = v.reweight(y, q, True)
    torch.testing.assert_close(right[0, 7, 0], torch.tensor([.25, .75, 1.25, 1.75]))
    torch.testing.assert_close(wrong[0, 7, 0], right[0, 7, 0].roll(2))
    assert v.SHARED_MOVABLE == (2, 3, 4, 6, 7, 10)
    for result in (right, wrong):
        torch.testing.assert_close(result.sum((2, 3)), y.sum((2, 3)))
        torch.testing.assert_close(result[1], y[1])
        assert torch.equal(result > 0, y > 0)


def test_fold_filter_and_rgb_only_prediction():
    scenes = ['a', 'b', 'a', 'c']
    train, test = v.split([0, 1, 2], scenes, 'a')
    assert train == [1] and test == [0, 2]
    with pytest.raises(ValueError):
        v.split([0, 1, 2], scenes, 'c')
    x = torch.arange(2*256*3*4, dtype=torch.float32).reshape(2, 256, 3, 4)
    features = v.features(x)
    torch.testing.assert_close(features.norm(dim=-1), torch.full((2, 3, 4), 16.))
    assert list(inspect.signature(v.predict).parameters) == ['model', 'x']
    p = v.predict(torch.nn.Linear(256, 17), features)
    assert p.shape == (2, 3, 4, 17)
    torch.testing.assert_close(p.sum(-1), torch.ones(2, 3, 4))


def test_plain_and_coarse_match_original_cross_entropies():
    z = torch.randn(2, 17, 2, 4, requires_grad=True)
    y = torch.randn_like(z).softmax(1)
    y[:, :, 0, 0] = 0.
    q = torch.randn(2, 19, 2, 4).softmax(1)
    expected = -.25*(y*z.log_softmax(1)).sum()/14
    torch.testing.assert_close(v.loss(z, y, 14, None, y), expected)
    expected = expected + .25*v.guard.loss(z, q, y, 'both')
    result = v.loss(z, y, 14, q, y)
    torch.testing.assert_close(result, expected)
    assert torch.isfinite(torch.autograd.grad(result, z)[0]).all()


def test_fractional_metrics_and_tie_safe_average_precision():
    gt = np.array([1., .25, 0.])
    score = np.array([.7, .7, .1])
    assert v.average_precision(gt, score) == pytest.approx(.625)
    assert v.average_precision(gt[::-1], score[::-1]) == pytest.approx(.625)
    assert v.average_precision(np.zeros_like(gt), score) is None
    y = np.zeros((3, 17))
    y[:, 7], y[:, 16] = gt, 1.-gt
    p = np.zeros_like(y)
    p[:, 7], p[:, 16] = score, 1.-score
    result = v.class_scores(y, p)
    ped = result['pedestrian']
    assert ped['tp'] == pytest.approx(1.25)
    assert ped['fp'] == pytest.approx(.75)
    assert ped['fp_from_vegetation'] == pytest.approx(.75)
    assert ped['iou'] == pytest.approx(.625)
    assert ped['brier'] == pytest.approx((1.25*.09+.75*.49+.01)/3)
    assert result['all']['brier'] == pytest.approx(2*ped['brier'])
    with pytest.raises(ValueError):
        v.class_scores(y, 2*p)


def test_conditional_row_control_preserves_two_margins_and_ignores_static():
    q = torch.zeros(2, 19, 2, 4)
    q[:, 8] = 1.
    q[0, 8, 0] = torch.tensor([0., .5, .5, 1.])
    q[0, 11, 0, 0] = 1.
    q[0, 12, 0, 1] = .5
    q[0, 13, 0, 2] = .5
    direct, row, shifted = v.within_targets(q)
    torch.testing.assert_close(direct[0, v.SHARED_MOVABLE.index(7), 0],
                               torch.tensor([1., .5, 0., 0.]))
    torch.testing.assert_close(row[0, v.SHARED_MOVABLE.index(7), 0],
                               torch.tensor([.75, .375, .375, 0.]))
    torch.testing.assert_close(row.sum(1), direct.sum(1))
    torch.testing.assert_close(row.sum(3), direct.sum(3))
    torch.testing.assert_close(shifted, direct.roll(2, 3))
    assert torch.count_nonzero(row[1]) == 0


def test_within_term_does_not_supervise_the_group_or_other_classes():
    z = torch.randn(2, 17, 2, 4, requires_grad=True)
    q = torch.randn(2, 19, 2, 4).softmax(1)
    direct, _, _ = v.within_targets(q)
    base = v.within_loss(z, direct)
    changed = z.detach().clone()
    changed[:, v.SHARED_MOVABLE] += 5.
    changed[:, 16] -= 10.
    torch.testing.assert_close(v.within_loss(changed, direct), base)
    grad, = torch.autograd.grad(base, z)
    assert not grad[:, [k for k in range(17) if k not in v.SHARED_MOVABLE]].any()
    torch.testing.assert_close(grad.sum(1), torch.zeros_like(grad[:, 0]), atol=1e-7, rtol=0.)


def test_preparation_never_requests_held_teacher():
    class TrainOnly(dict):
        def __getitem__(self, key):
            assert key == 1
            return super().__getitem__(key)

    x = {1: torch.randn(1, 2, 4, 256)}
    y = {1: torch.randn(1, 17, 2, 4).softmax(1)}
    raw = torch.rand(1, 19, 4, 8)
    teacher = TrainOnly({1: (raw, raw), 2: None})
    result = v.prepare_train([1], x, y, teacher)
    assert list(result) == [1]
    torch.testing.assert_close(result[1].surface, y[1])


def test_within_differs_from_both_response_models_on_unsupported_or_static_cells():
    z = torch.zeros(1, 17, 1, 2, requires_grad=True)
    y = torch.zeros_like(z)
    y[0, 16, 0, 1] = 1.
    q = torch.zeros(1, 19, 1, 2)
    q[:, 11] = 1.  # teacher sees people with absent or static projection
    t = v.tr.response(torch.arange(17*19, dtype=torch.float64).reshape(17, 19))
    direct = v.within_loss(z, v.within_targets(q)[0])
    grad, = torch.autograd.grad(direct, z)
    torch.testing.assert_close(grad[0, 7, 0], torch.full((2,), -5/12))
    for mode in ('within', 'expected'):
        g, = torch.autograd.grad(v.tr.observed(z, q, y, t, mode), z)
        torch.testing.assert_close(g[0, 7, 0], torch.zeros(2))
        assert not g[0, :, 0, 0].any()


def test_inner_tables_exclude_held_scene_and_own_frame():
    y = {i: torch.zeros(1, 17, 1, 2) for i in range(4)}
    city = {}
    for i in range(4):
        y[i][:, 7] = 1.
        hard = torch.zeros(1, 19, 2, 4)
        hard[:, i] = 1.
        city[i] = (hard, None)
    scenes = ['held', 'b', 'c', 'd']
    city[0] = None  # Any teacher read from the outer holdout would fail.
    tables = v.inner_tables([1, 2, 3], y, city, scenes)
    assert set(tables) == {'b', 'c', 'd'}
    city[1] = city[3]
    changed = v.inner_tables([1, 2, 3], y, city, scenes)
    torch.testing.assert_close(tables['b'], changed['b'])
    assert not torch.allclose(tables['c'], changed['c'])


def test_mechanism_losses_use_exact_response_and_complementary_support():
    x = {k: torch.randn(1, 2, 4, 256) for k in range(2)}
    y = {k: torch.randn(1, 17, 2, 4).softmax(1) for k in range(2)}
    for target in y.values():
        target[:, :, 0] = 0.
    city = {k: (torch.rand(1, 19, 4, 8), torch.rand(1, 19, 4, 8)) for k in range(2)}
    f = v.prepare_train([0, 1], x, y, city, True, ['a', 'b'])[0]
    torch.testing.assert_close(f.visible + f.unsupported, f.within)
    assert not f.visible[:, :, 0].any() and not f.unsupported[:, :, 1].any()
    z = torch.randn(1, 17, 2, 4, requires_grad=True)
    base = v.loss(z, f.surface, f.count, None, f.surface)
    for mode in ('within', 'expected'):
        expected = base + .25*v.tr.loss(z, f.hard, f.surface, f.table, mode)
        torch.testing.assert_close(v.training_loss(z, f, 'v117_'+mode), expected)
    torch.testing.assert_close(v.training_loss(z, f, 'within_plain'),
                               base + .25*v.within_loss(z, f.within))
