from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


BASE = Path(__file__).resolve().parents[1]/'tools/eval'
sim = SimpleNamespace(**runpy.run_path(str(BASE/'probe_paired_rays.py')))
panels = SimpleNamespace(**runpy.run_path(str(BASE/'probe_panel_transport.py')))
r = sim.r


def test_angular_split_preserves_every_class_by_depth_and_first_moment():
    torch.manual_seed(78)
    d = torch.randn(2, 9, 4, 5, requires_grad=True)
    q = torch.randn(2, 17, 4, 5, requires_grad=True)
    p, prior = d.softmax(1), q.softmax(1)
    assignment, offsets = r.directional_split(p, prior)
    rays = sim.pair.separate_rays(p, prior, assignment, offsets, spread=.5)
    assert rays.depth.min() >= 0 and rays.semantic.min() >= 0
    assert rays.x.abs().max() <= .500001 and rays.y.abs().max() <= .500001
    torch.testing.assert_close(rays.depth.sum(0), p)
    for position, center in zip((rays.x, rays.y), offsets):
        torch.testing.assert_close((rays.depth*position).sum(0), p*center, atol=2e-7, rtol=1e-6)
    target = (p[:, :, None]*prior[:, None]
              * (1+assignment.rank[:, :, None]*assignment.tilt[:, None]))
    joint = (rays.depth[:, :, :, None]*rays.semantic[:, :, None]).sum(0)
    torch.testing.assert_close(joint, target, atol=1e-7, rtol=1e-6)
    assert not torch.equal(rays.x[0], rays.x[1])
    (joint.square().sum()+rays.depth.square().mean()).backward()
    for tensor in (d, q):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_zero_spread_and_uninformative_camera():
    p = torch.ones(1, 4, 3, 3, requires_grad=True)
    q = torch.ones(1, 17, 3, 3, requires_grad=True)
    d, prior = p/4, q/17
    a, offsets = r.directional_split(d, prior)
    pair = sim.pair.separate_rays(d, prior, a, offsets)
    assert not pair.x.any() and not pair.y.any()
    torch.testing.assert_close(pair.depth[0], d*.5)
    torch.testing.assert_close(pair.semantic[0], prior)
    (pair.depth[1].sum()+pair.semantic[1].sum()).backward()
    assert torch.isfinite(p.grad).all() and torch.isfinite(q.grad).all()
    with pytest.raises(ValueError):
        sim.pair.separate_rays(d, prior, a, offsets, spread=-.1)
    d = torch.rand_like(d).softmax(1)
    a, offsets = r.directional_split(d, prior)
    collapsed = sim.pair.separate_rays(d, prior, a, offsets, spread=0.)
    for center, z in zip(offsets, (collapsed.x, collapsed.y)):
        torch.testing.assert_close(z, center.expand_as(z))


def test_panel_reconstruction_preserves_areas_and_excludes_absent_classes():
    torch.manual_seed(147)
    q = torch.rand(2, 8, 5, 6)
    q[:, 0] = 0
    q /= q.sum(1, True)
    rgb = torch.rand(2, 3, 40, 48)
    for color in (True, False):
        x = panels.refine(q, rgb, color=color)
        assert x.min() >= 0 and not x[:, 0].any()
        torch.testing.assert_close(F.avg_pool2d(x, 4), q, atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(x.sum(1), torch.ones_like(x[:, 0]), atol=1e-6, rtol=1e-6)
        # Uniform labels stay uniform, even at a colour boundary.
        pure = torch.zeros_like(q)
        pure[:, 2] = 1.
        y = panels.refine(pure, rgb, color=color)
        torch.testing.assert_close(y, F.interpolate(pure, scale_factor=4))


def test_fine_predictions_are_evaluated_on_identical_known_labels():
    target = torch.tensor([[0, 1, 3, 18, 19, 20, 255]])
    pred = torch.tensor([[0, 7, 1, 3, 0, 0, 0]])
    h = panels.histogram(pred, target)
    assert h.sum() == 4 and h[0, 0] == h[1, 7] == h[3, 1] == h[7, 3] == 1
