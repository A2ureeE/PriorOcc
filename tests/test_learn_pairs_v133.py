"""The pair intervention targets only gradients between road vehicle classes."""
import numpy as np
import pytest
import torch

from tools.eval import learn_pairs_v133 as p


def example():
    rng = torch.Generator().manual_seed(17)
    z = torch.randn(3, 17, 6, 8, generator=rng).requires_grad_()
    q = torch.rand(3, 6, 6, 8, generator=rng) / 6.
    y = torch.zeros_like(z)
    y[:, 3, 0] = 1.
    y[:, 4, 1] = 1.
    y[:, 10, 2] = 1.
    y[:, (3, 4), 3] = .5
    return z, q, y


def test_raw_paired_gradient_exactly_reproduces_full_six_way_gradient():
    z, q, y = example()
    raw = p.vehicle_target(q, 'raw').requires_grad_()
    term, stats = p.pair_term(z, raw, y, 'raw')
    pool = p.v.group_loss(z, q, 'ordinary')
    expected = p.t.within_loss(z, q)
    torch.testing.assert_close(torch.autograd.grad(term+pool, z, retain_graph=True)[0],
                               torch.autograd.grad(expected, z)[0], atol=2.e-9, rtol=2.e-5)
    assert torch.autograd.grad(term, raw, allow_unused=True)[0] is None
    assert stats.shape == (3, len(p.FIELDS)) and not stats.requires_grad
    assert p.PAIRS == ((3, 4), (3, 10), (4, 10))


def test_guard_zeros_adverse_positive_gradients_and_balance_preserves_each_bias():
    z, q, y = example()
    raw = p.vehicle_target(q, 'raw')
    gradients = {}
    for mode in ('raw', 'protect', 'balance', 'both', 'budget'):
        term, stat = p.pair_term(z, raw, y, mode)
        g = torch.autograd.grad(term, z)[0]
        gradients[mode] = g
        assert not g[:, [k for k in range(17) if k not in p.v.VEHICLE]].any()
        torch.testing.assert_close(g.sum(1), torch.zeros_like(g[:, 0]), atol=1.e-8, rtol=0.)
        if mode in ('protect', 'both'):
            assert (g[y > 0] <= 1.e-9).all() and not stat[:, p.FIELDS.index('kept_conflict')].any()
        if mode in ('balance', 'both'):
            torch.testing.assert_close(g.sum((2, 3)), torch.zeros_like(g[:, :, 0, 0]),
                                       atol=2.e-8, rtol=0.)
    assert gradients['both'].abs().sum() > 0.
    assert (gradients['raw'][y > 0] > 0.).any()
    assert not torch.allclose(gradients['budget'], gradients['both'])


def test_equal_budget_reduces_the_same_absolute_gradient_for_each_pair_and_camera():
    grad = torch.tensor([[[[2., -1., -2., 3.]], [[-4., 3., -2., 1.]]],
                         [[[5., 0., 3., 2.]], [[0., 0., 0., 0.]]]])
    blocked = torch.zeros_like(grad, dtype=torch.bool)
    blocked[0, 0, 0, 0] = True
    both = p.gain(grad, blocked, 'both')
    budget = p.gain(grad, blocked, 'budget')
    assert ((both >= 0) & (both <= 1.)).all() and not both[blocked].any()
    torch.testing.assert_close((both*grad).abs().sum((2, 3)), (budget*grad).abs().sum((2, 3)))
    torch.testing.assert_close((both*grad).sum((2, 3)), torch.zeros(2, 2))
    assert not both[1].any() and not budget[1].any()
    assert budget[0, 0, 0, 0] > 0
    with pytest.raises(ValueError):
        p.gain(grad, blocked, 'unrecognized')


def test_row_and_roll_act_only_within_the_vehicle_target():
    _, q, _ = example()
    q[0].zero_()
    preserved = q.clone()
    v = p.vehicle_target(q, 'both')
    row = p.vehicle_target(q, 'both_row')
    wrong = p.vehicle_target(q, 'both_wrong')
    torch.testing.assert_close(v, q[:, [1, 2, 5]])
    torch.testing.assert_close(v.roll(4, 3), wrong)
    torch.testing.assert_close(row.sum(1), v.sum(1))
    torch.testing.assert_close(row.sum(3), v.sum(3))
    assert not torch.allclose(row, v)
    assert torch.equal(q, preserved) and not row[0].any()
    with pytest.raises(ValueError):
        p.vehicle_target(q[:, :, :, :-1], 'both_wrong')


def test_blank_or_unilateral_vehicle_evidence_yields_zero_balanced_gradient():
    z, q, y = example()
    raw = p.vehicle_target(q, 'raw')
    for only in (None, 0, 1, 2):
        value = torch.zeros_like(raw)
        if only is not None:
            value[:, only] = 1.
        term, report = p.pair_term(z, value, y, 'both')
        assert term.item() == 0.
        assert np.isfinite(report.numpy()).all() and not torch.autograd.grad(term, z)[0].any()
