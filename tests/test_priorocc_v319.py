import torch

from tools.eval import support_v319 as layer


def test_conservation_empty_and_bounds():
    torch.manual_seed(319)
    p = torch.rand(24, 88)
    p = p/p.sum(-1, keepdim=True)
    p[0] = 0.
    p[1, 1:] = 0.
    s = torch.sigmoid(torch.randn_like(p))
    a = layer.old.balance(p, torch.rand(24, 1))
    left = (p - a.abs()).clamp_min(0.)
    for weight in (p, left):
        b = layer.zero_sum(weight, s)
        assert b.isfinite().all() and (b.abs() - weight).max() < 2.e-7
        assert not b[:2].any()
        assert b.sum(1).abs().max() < 2.e-7
    for first in (-1., .3, 1.):
        for second in (-1., -.4, 1.):
            total = p + a * first + b * second
            assert total.min() > -2.e-7
            torch.testing.assert_close(total.sum(1), p.sum(1))
    torch.testing.assert_close(layer.zero_sum(p, torch.full_like(p, .8)), torch.zeros_like(p))


def test_projection_linear_cost_and_gradients():
    torch.manual_seed(139)
    ids = torch.tensor([0, 1, 1, 2, 0, 2])
    col = torch.tensor([4, 3, 1, 1, 2, 3])
    amount = torch.tensor([.1, .2, -.2, -.4, -.1, .4])
    grid = torch.zeros(1, 64, 200, 200)
    image = torch.randn(3, 64)
    w = torch.randn(64, requires_grad=True)
    old = torch.randn(64)
    frame = layer.RayFrame(grid, None, image, ids, col, amount, {'residual_surface': -amount}, old)
    out = layer.write(frame, 'residual_surface', w)
    expect = torch.zeros(40000, 64)
    for i, row, delta in zip(ids, col, amount):
        expect[row] += image[i] * (old.tanh() - w.tanh()) * delta
    torch.testing.assert_close(out, expect.T.reshape_as(out))
    out.square().sum().backward()
    assert w.grad.isfinite().all() and w.grad.count_nonzero() == 64



def test_all_fitted_and_replay_routes_are_addressable():
    from tools.eval import compare_v319 as replay
    empty = torch.empty(0)
    weight = torch.zeros(64)
    keys = {prefix+name: empty for prefix in ('', 'residual_')
            for name in ('surface', 'wrong', 'depth', 'shift')}
    frame = layer.RayFrame(torch.zeros(1,64,200,200), None, torch.empty(0,64),
                           empty.long(), empty.long(), empty, keys, weight)
    for arm in replay.ARMS[1:]:
        source = arm.replace('reverse','surface').replace('shift','surface')
        assert source == 'refit' or source in layer.ARMS
        assert not layer.write(frame, arm.replace('reverse','surface'), weight).any()
