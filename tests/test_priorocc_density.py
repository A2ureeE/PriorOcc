"""Check when the low-rank reconstruction preserves 2D probabilities."""
import pytest
import torch

from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.priorocc_surface_pairs import pair_margin


def case():
    torch.manual_seed(47)
    layer = bench.pv7.DensityRatioLifter(6, 17, 5, 2)
    x = torch.randn(2, 6, 2, 3, requires_grad=True)
    depth = torch.randn(2, 5, 2, 3, requires_grad=True)
    return layer, x, depth


def predictions(layer, x, depth):
    dp, sv, alpha, u, v = layer.forward_marginal(depth, x)
    # Enumerate every bin, keeping the same camera/pixel convention as the lift.
    cam, d, hw = [z.flatten() for z in torch.meshgrid(
        torch.arange(2), torch.arange(5), torch.arange(6), indexing='ij')]
    q = layer.compute_live_joint_q(sv, None, alpha, u, v, cam, d, cam*6+hw, hw, 5, 6)
    return dp.reshape(2, 5, 6), sv.softmax(1).reshape(2, 17, 6), q.reshape(2, 5, 6, 17), u, v


def test_neutral_initialization_and_gradients():
    layer, x, depth = case()
    dp, p, q, u, v = predictions(layer, x, depth)
    torch.testing.assert_close(dp, depth.softmax(1).reshape_as(dp))
    torch.testing.assert_close(q, p.transpose(1, 2)[:, None].expand_as(q))
    pairs = torch.tensor([[1, 1, 3, 5, 6], [9, 4, 0, 2, 15]])
    margin = pair_margin(u, v, layer, pairs, 5, 6)
    torch.testing.assert_close(margin, torch.zeros(2), atol=1e-6, rtol=0)
    margin.mean().backward()
    assert layer.v_head.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        layer.forward_marginal(depth, x, p)


def test_dense_reference_class_marginal_and_depth_control():
    layer, x, depth = case()
    with torch.no_grad():
        layer.u_head.weight.normal_()
        layer.v_head.weight.normal_()
    dp, p, q, u, v = predictions(layer, x, depth)
    p0 = depth.softmax(1).reshape_as(dp)
    r = (layer.scale_d*layer.u_head(x).view(2, 2, 5, 6)).softmax(1)
    a = (layer.j_scale*layer.v_head(x).view(2, 2, 17, 6)).softmax(1)
    mass = p0[..., None] * torch.einsum('nrdh,nrch->ndhc', r*.9999 + .00005, a)
    expected = mass / mass.sum(1, keepdim=True) * p.transpose(1, 2)[:, None]
    joint = dp[..., None] * q
    torch.testing.assert_close(joint, expected)
    torch.testing.assert_close(joint.sum(1).transpose(1, 2), p)
    torch.testing.assert_close(dp.sum(1), torch.ones(2, 6))
    assert not torch.allclose(dp, p0)
    pairs = torch.tensor([[1, 1, 3, 5, 6], [9, 4, 0, 2, 15]])
    got = pair_margin(u, v, layer, pairs, 5, 6)
    mat = joint.transpose(1, 2).reshape(12, 5, 17).log()
    i, d, e, c, f = pairs.T
    torch.testing.assert_close(got, mat[i,d,c] + mat[i,e,f] - mat[i,d,f] - mat[i,e,c])
    (got.sum()+joint.square().sum()).backward()
    for t in (layer.u_head.weight, layer.v_head.weight, layer.s_vis.weight, x, depth):
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0
    layer.locked = True
    locked, _, fixed, _, _ = predictions(layer, x, depth)
    torch.testing.assert_close(locked, p0)
    torch.testing.assert_close(fixed, q)
    assert not torch.allclose((locked[..., None]*fixed).sum(1), p.transpose(1, 2))


def test_saturated_features_are_finite():
    layer, x, depth = case()
    with torch.no_grad():
        layer.v_head.weight.normal_()
    dp, p, q, u, v = predictions(layer, x*5000, depth*5000)
    for t in (dp, p, q, u, v):
        assert torch.isfinite(t).all()
    torch.testing.assert_close(q.sum(-1), torch.ones_like(dp))
    torch.testing.assert_close((dp[..., None]*q).sum(1).transpose(1, 2), p)
