"""Algebra and prediction invariants for vehicle grouping."""
import numpy as np
import pytest
import torch

from tools.eval import learn_groups_v133 as v


def test_same_forward_value_different_vehicle_gradients():
    rng = torch.Generator().manual_seed(3)
    z = torch.randn(2, 17, 3, 4, generator=rng).requires_grad_()
    q = torch.rand(2, 6, 3, 4, generator=rng)/6
    losses = {m: v.group_loss(z, q, m) for m in ('ordinary', 'tied', 'stop')}
    grads = {k: torch.autograd.grad(loss, z)[0] for k, loss in losses.items()}
    for mode in losses:
        torch.testing.assert_close(losses[mode], losses['ordinary'])
        torch.testing.assert_close(grads[mode][:, v.VRU], grads['ordinary'][:, v.VRU])
    assert not grads['stop'][:, v.OTHER].any()
    g = grads['tied'][:, v.VEHICLE]
    torch.testing.assert_close(g[:, 0], g[:, 1])
    torch.testing.assert_close(g[:, 1], g[:, 2])
    torch.testing.assert_close(g.sum(1), grads['ordinary'][:, v.VEHICLE].sum(1))
    assert not torch.allclose(g, grads['ordinary'][:, v.VEHICLE])


def test_redistributing_teacher_mass_inside_vehicle_pool_has_no_effect():
    z = torch.linspace(-1., 1., 17).reshape(1, 17, 1, 1).requires_grad_()
    assert tuple(v.SHARED[i] for i in v.VEHICLE_COLS) == (3, 4, 10)
    assert tuple(v.SHARED[i] for i in v.VRU_COLS) == (2, 6, 7)
    q = torch.zeros(1, 6, 1, 1)
    q[:, v.VEHICLE_COLS[0]] = .4
    for policy in ('ordinary', 'tied', 'stop'):
        expected = v.group_loss(z, q, policy)
        for i in v.VEHICLE_COLS:
            other = torch.zeros_like(q)
            other[:, i] = .4
            torch.testing.assert_close(expected, v.group_loss(z, other, policy))
    with pytest.raises(ValueError):
        v.group_loss(z, q[:, :5], 'stop')


def test_folding_keeps_all_non_vru_rows_and_candidate_contrasts():
    rng = torch.Generator().manual_seed(5)
    before = torch.randn(17, 257, generator=rng)
    candidate = torch.randn(17, 257, generator=rng)
    kept = before.clone()
    merged = v.fold_head(before, candidate)
    assert torch.equal(before, kept)
    assert torch.equal(merged[list(v.OTHER)], before[list(v.OTHER)])
    def contrasts(w):
        return w[list(v.VRU)] - w[list(v.VEHICLE)].mean(0)
    torch.testing.assert_close(contrasts(merged), contrasts(candidate))
    torch.testing.assert_close(v.fold_head(before, before), before)
    # A per-feature offset shared by all candidate classes is irrelevant.
    shifted = candidate + torch.randn(257, generator=rng)
    torch.testing.assert_close(v.fold_head(before, shifted), merged)


def test_lock_keeps_all_nonshared_decisions_and_coarse_group():
    old, new = np.indices((17, 17))
    out = v.lock_decisions(old, new)
    np.testing.assert_array_equal(np.isin(old, v.SHARED), np.isin(out, v.SHARED))
    np.testing.assert_array_equal(np.isin(old, v.base.cs.DYNAMIC), np.isin(out, v.base.cs.DYNAMIC))
    assert out[4, 7] == 7 and out[7, 16] == 7 and out[16, 7] == 16
    assert out[5, 10] == 5 and out[9, 3] == 9


def test_serialized_head_predicts_from_features_only():
    model = torch.nn.Linear(256, 17)
    frames = [torch.randn(2, 3, 4, 256) for _ in range(3)]
    expected = torch.cat([v.base.predict(model, x).reshape(-1, 17) for x in frames])
    actual = v.probabilities(v.head_matrix(model), frames)
    assert v.prediction_hash(actual) == v.prediction_hash(expected)
