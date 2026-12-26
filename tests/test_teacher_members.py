"""CPU checks of the training-only v12.7 member classification term."""
import math

import pytest
import torch

from tools.eval import city_supervision as cs
from tools.eval import teacher_members as members


def test_modes_and_direct_mapping_include_riders_but_not_rail_or_trailers():
    assert members.MODES == ('soft', 'wrong', 'masked', 'hard')
    assert members.MEMBERS == tuple(i for i in cs.DYNAMIC if i in cs.SHARED)
    assert members.MEMBERS == (2, 3, 4, 6, 7, 10)
    raw = torch.eye(19).reshape(19, 19, 1, 1).expand(-1, -1, 2, 2)
    z = torch.zeros(19, 17, 1, 1, requires_grad=True)
    result = members.loss(z, (None, raw), torch.zeros_like(z), 'soft')
    assert result.item() == pytest.approx(7*math.log(6)/19, abs=1e-7)
    g, = torch.autograd.grad(result, z)
    expected = torch.zeros_like(z)
    for source in cs.CITY_MOVABLE:
        expected[source, members.MEMBERS] = 1/6
        expected[source, cs.TABLE[source]] -= 1.
    torch.testing.assert_close(g*19, expected, atol=1e-7, rtol=1e-6)


def test_mask_preserves_static_projection_and_denominator_and_unsupported_gradient():
    raw = torch.zeros(1, 19, 2, 4)
    raw[:, 11] = 1.
    z = torch.zeros(1, 17, 1, 2, requires_grad=True)
    y = torch.zeros_like(z)
    y[:, 16, :, 1] = 1.
    soft = members.loss(z, (None, raw), y, 'soft')
    mask = members.loss(z, (None, raw), y, 'masked')
    assert soft.item() == pytest.approx(math.log(6))
    assert mask.item() == pytest.approx(.5*math.log(6))
    g, = torch.autograd.grad(mask, z)
    torch.testing.assert_close(g[0, 7, 0], torch.tensor([0., -5./12]))
    empty = members.loss(z, (None, raw), torch.zeros_like(y), 'masked')
    assert empty.item() == pytest.approx(0.)
    assert not torch.autograd.grad(empty, z)[0].any()


@pytest.mark.parametrize('mode', ['soft', 'wrong', 'masked', 'hard'])
def test_reference_loss_and_gradients_for_both_cache_formats(mode):
    rng = torch.Generator().manual_seed(7)
    hard = torch.randint(0, 10, (6, 19, 4, 8), dtype=torch.uint8, generator=rng)
    soft = torch.rand(6, 19, 4, 8, generator=rng).half().requires_grad_()
    z = torch.randn(6, 17, 2, 4, generator=rng, requires_grad=True)
    y = torch.rand(6, 17, 2, 4, generator=rng)
    y[:, :, 0] = 0.
    before = tuple(v.detach().clone() for v in (z, hard, soft, y))
    actual = members.loss(z, (hard, soft), y, mode)
    q = cs.distribution(hard if mode == 'hard' else soft)
    target = torch.stack([q[:, [j for j in cs.CITY_MOVABLE if cs.TABLE[j] == k]].sum(1)
                          for k in members.MEMBERS], 1)
    if mode == 'masked':
        target *= y.sum(1, keepdim=True) > 0
    if mode == 'wrong':
        target = target.roll(2, dims=3)
    p = z[:, members.MEMBERS].softmax(1)
    expected = -(target*p.log()).sum(1).mean()
    torch.testing.assert_close(actual, expected)
    g, = torch.autograd.grad(actual, z)
    ref = torch.zeros_like(g)
    ref[:, members.MEMBERS] = (p*target.sum(1, keepdim=True)-target)/(6*2*4)
    torch.testing.assert_close(g, ref, atol=2e-8, rtol=2e-6)
    assert not actual.requires_grad or torch.autograd.grad(
        members.loss(z, (hard, soft), y, mode), soft, allow_unused=True)[0] is None
    for current, saved in zip((z, hard, soft, y), before):
        torch.testing.assert_close(current.detach(), saved)


def test_wrong_never_crosses_cameras_or_rows_and_uniform_shift_is_invisible():
    rng = torch.Generator().manual_seed(4)
    q = torch.rand(6, 19, 4, 8, generator=rng)
    z = torch.randn(6, 17, 2, 4, generator=rng)
    y = torch.zeros_like(z)
    expected = members.loss(z.roll(2, 3), (None, q), y, 'soft')
    torch.testing.assert_close(members.loss(z, (None, q), y, 'wrong'), expected)
    z[:, members.MEMBERS] += 3.
    z[:, 16] -= 8.
    torch.testing.assert_close(members.loss(z, (None, q), y, 'wrong'), expected)


def test_rejects_incompatible_geometry_or_mode():
    z = torch.zeros(2, 17, 2, 4)
    q = torch.zeros(2, 19, 4, 8)
    for mode, city, surface in [('invalid', (q, q), z), ('hard', (q,), z),
                                ('soft', (q, q[:, :-1]), z), ('masked', (q, q), z[:, :-1])]:
        with pytest.raises(ValueError):
            members.loss(z, city, surface, mode)
    with pytest.raises(ValueError):
        members.loss(z[..., :3], (q, q[..., :6]), z[..., :3], 'wrong')
