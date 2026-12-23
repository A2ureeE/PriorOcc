from pathlib import Path
import runpy
from types import SimpleNamespace as NS

import torch


study = NS(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                               'tools/eval/probe_subpixel_order.py')))


def test_per_class_order_only_compares_cross_class_pairs():
    depth = torch.tensor([[1., 2., 2., 5.], [1., 3., 7., 8.]])
    y = torch.tensor([[0, 0, 1, 1], [2, 2, 2, 2]])
    order = study.relative_order(depth, y, 3)
    torch.testing.assert_close(order, torch.tensor([[-.75, .75, 0.], [0., 0., 0.]]))
    torch.testing.assert_close(study.relative_order(depth.flip(1), y.flip(1), 3), order)
    torch.testing.assert_close(study.relative_order(8-depth, y, 3), -order)


def test_spatial_order_never_reads_held_out_rays(monkeypatch):
    sim = study.sim
    seed = 152000
    expected = study.spatial_order(seed, 'clean')
    dep, sem, _ = sim.pixel_split(seed)
    z, y = sim.render(seed)
    z[~dep] = float('nan')
    y[~sem] = -1
    monkeypatch.setattr(sim, 'render', lambda *args, **kwargs: (z, y))
    actual = study.spatial_order(seed, 'clean')
    torch.testing.assert_close(actual, expected)
    assert expected.abs().max() <= 1
    assert not torch.equal(expected, study.spatial_order(seed, 'clean', rotate=True))
    assert not study.spatial_order(seed, 'clean', resolution=1).any()
    for resolution in (2, 4):
        compressed = study.spatial_order(seed, 'clean', resolution=resolution)
        assert torch.isfinite(compressed).all() and compressed.abs().max() <= 1
        assert not torch.equal(expected, compressed)
        soft = study.spatial_order(seed, 'clean', resolution=resolution, soft=True)
        assert torch.isfinite(soft).all() and soft.abs().max() <= 1


def test_soft_order_equals_explicit_class_vs_rest_pairs_and_backpropagates():
    rng = torch.Generator().manual_seed(172)
    p = torch.rand(2, 4, 8, generator=rng, requires_grad=True)
    q = torch.rand(2, 4, 3, generator=rng, requires_grad=True)
    estimate = study.sim.ray.subcell_preference
    order = estimate(p, q)
    bins = torch.arange(8)
    sign = (bins[:, None] - bins[None, :]).sign().float()
    joint = q.transpose(1, 2) @ (p / p.sum(2, keepdim=True))
    other = joint.sum(1, keepdim=True) - joint
    exact = ((joint @ sign) * other).sum(-1) / (joint.sum(-1) * other.sum(-1))
    torch.testing.assert_close(order, exact)
    torch.testing.assert_close(order, estimate(p.flip(1), q.flip(1)))
    torch.testing.assert_close(-order, estimate(p.flip(2), q))
    order.square().sum().backward()
    for x in (p, q):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_soft_order_respects_empty_sites_and_rare_classes():
    fn = study.sim.ray.subcell_preference
    depth = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    classes = torch.tensor([[1., 0., 0.], [0., 7., 0.], [0., 0., 9.]])
    torch.testing.assert_close(fn(depth, classes), torch.tensor([-1., 1., 0.]))
    assert not fn(depth, classes*0).any()
    assert not fn(depth*0, classes).any()
    assert not fn(depth[:1], classes[:1]).any()
    torch.testing.assert_close(fn(depth, classes), fn(depth, classes*5))
    assert not fn(torch.ones_like(depth), classes).any()
