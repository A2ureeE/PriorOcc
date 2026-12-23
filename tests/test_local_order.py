"""Local class-depth inference without an external order cue."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

probe = SimpleNamespace(**runpy.run_path(str(
    Path(__file__).resolve().parents[1] / 'tools/eval/probe_local_order.py')))
ray = probe.ray


def test_two_layers_recovered_in_both_directions_and_class_equivariance():
    p = torch.zeros(1, 5, 1, 3)
    p[:, 1] = torch.tensor([1., .5, 0.])
    p[:, 3] = 1 - p[:, 1]
    q = torch.zeros(1, 17, 1, 3)
    q[:, 7], q[:, 11] = p[:, 1], p[:, 3]
    u = ray.local_order(p, q)
    assert u[0, 7, 0, 1] < -.95 and u[0, 11, 0, 1] > .95
    torch.testing.assert_close(ray.local_order(p.flip(1), q), -u)
    torch.testing.assert_close(ray.local_order(p, q.flip(1)), u.flip(1))
    torch.testing.assert_close(ray.local_order(p, q).transpose(2, 3),
                               ray.local_order(p.transpose(2, 3), q.transpose(2, 3)))
    assert not ray.local_order(p, q[..., 1:].mean(-1, keepdim=True).expand_as(q)).any()
    assert not ray.local_order(p[..., :1].expand_as(p), q).any()
    assert not ray.local_order(p[..., 1:2], q[..., 1:2]).any()


def test_no_wrap_or_cross_camera_vote_and_finite_gradients():
    torch.manual_seed(24)
    d = torch.randn(4, 88, 3, 6, requires_grad=True)
    c = torch.randn(4, 17, 3, 6, requires_grad=True)
    p, q = d.softmax(1), c.softmax(1)
    r, t = ray.local_split(p, q)
    joint = p[:, :, None] * q[:, None] * (1 + r[:, :, None] * t[:, None])
    assert joint.min() >= 0
    torch.testing.assert_close(joint.sum(1), q)
    torch.testing.assert_close(joint.sum(2), p)
    joint[0, :, :, 1, 0].square().sum().backward()
    for value in (d, c):
        assert value.grad.isfinite().all()
        assert not value.grad[1:].any() and not value.grad[..., 2:].any()
        assert value.grad[..., 1].abs().sum() > 0
    assert not ray.local_split(p, q, 0.)[1].any()


def test_scene_resampling_keeps_counts_and_denominators_matched():
    row = torch.tensor([[10, 8, 4, 3, 8, 5, 4]], dtype=torch.double)
    old = row.clone()
    old[:, -1] -= 1
    assert probe.paired(row, old, 10)['covered'] == [20.] * 3
    with pytest.raises(ValueError, match='identical'):
        probe.paired(row, old*2, 10)
    s = probe.scene(773)
    assert s.y.numel() == 24 * 16 * 44
    assert torch.bincount(s.cell).eq(24).all()
    assert s.mixed.any() and not s.mixed.all()
    for prior in (s.p, s.q):
        torch.testing.assert_close(prior.sum(0), torch.ones(16, 44))
