"""Position-aware semantic lifting, including matched-input negative controls."""
import importlib
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
student = NS(**runpy.run_path(str(ROOT/'tools/eval/probe_depth_rows_student.py')))
study, p, s, m = student.study, student.p, student.s, student.m
lift, kernel = study.probe.lift, m.kernel


def test_interpolation_preserves_ground_mass_and_class_permutation():
    pair = torch.tensor([.4, .4]).view(1, 2, 1, 1).requires_grad_()
    rows = torch.tensor([-.25, -.125, .125, .25]).view(1, 4, 1, 1).requires_grad_()
    index = torch.tensor([[0, 0, 0, 0, 0, 1, 0]])
    y = torch.tensor([[-.75, -.25, 0., .25, .75, 2., .75]])
    w = torch.tensor([[.8, .8, .8, .8, .8, 1., 0.]], requires_grad=True)
    out = lift.row_projection(pair, rows, index, w, y)
    check = lift.project(pair, index, w)
    torch.testing.assert_close(out.sum(0), check.sum(0))
    assert (out[:, -2:] == 0).all()
    assert (out[1, 1:5] > out[1, :4]).all() and out[0, 2] == out[1, 2]
    torch.testing.assert_close(out.flip(0), lift.row_projection(pair.flip(1), -rows, index, w, y))
    torch.testing.assert_close(out.flip(0), lift.row_projection(pair, rows.flip(1), index, w, y))
    out[1, 0].backward()
    for tensor in (pair, rows, w):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0
    assert not rows.grad[:, 1:].any()


def test_zero_detail_retains_identical_geometry_and_equal_ground_total():
    pair = torch.rand(2, 2, 4, 5)*.5
    idx = torch.arange(20)[None].expand(2, -1)
    weight = torch.rand(2, 20)
    centers = torch.zeros_like(weight)
    blank = pair.new_zeros(2, 4, 4, 5)
    result = lift.row_projection(pair, blank, idx, weight, centers)
    torch.testing.assert_close(result.sum(0), lift.project(pair, idx, weight).sum(0))
    # The unnormalized class difference is attenuated where there is little ground.
    mass = pair.sum(1).flatten(1)*weight
    signed = (mass*(pair[:, 1]-pair[:, 0]).flatten(1)).sum(0)
    torch.testing.assert_close(result[1]-result[0], signed/(mass.sum(0)+.1))
    with pytest.raises(ValueError):
        lift.row_projection(pair, blank[:, :2], idx, weight, centers)


def test_training_ignores_missing_rows_and_constant_offsets():
    target = torch.tensor([11, 13, 255, 4]).view(1, 4, 1)
    score = torch.zeros(1, 4, 1, 1, requires_grad=True)
    loss = kernel.subrow_loss(score, target)
    torch.testing.assert_close(loss, kernel.subrow_loss(score+2, target))
    loss.backward()
    assert score.grad[0, 0] > 0 and score.grad[0, 1] < 0 and score.grad[0, 2] == 0
    for labels in (target*0+255, target*0+4, torch.tensor([11, 255, 255, 255]).view_as(target)):
        assert kernel.subrow_loss(score, labels) == 0.
    torch.testing.assert_close(kernel.subrow_contrast(score+1.5), kernel.subrow_contrast(score))


def test_actual_injector_shares_weights_and_disables_detail_for_flat_control(monkeypatch):
    # Import the production head in a package with only the registry stubbed.
    cnn = NS(build_conv_layer=lambda cfg, *a, **k: nn.Conv2d(*a, **k),
             build_norm_layer=lambda cfg, n: ('bn', nn.BatchNorm2d(n)))
    monkeypatch.setitem(sys.modules, 'mmcv.cnn', cnn)
    monkeypatch.setitem(sys.modules, 'mmdet.models', NS(NECKS=NS(register_module=lambda: lambda cls: cls)))
    cls = importlib.import_module('_probe_ground.semantic_injector').SemanticInjector
    module = cls(8, 8, 17).eval()
    x = torch.randn(2, 8, 3, 4)
    params = tuple(module.state_dict())
    original = module(x, return_raw=True)
    detailed = module(x, return_raw=True, return_rows=True)
    assert tuple(module.state_dict()) == params
    for a, b in zip(original, detailed[:3]):
        torch.testing.assert_close(a, b)
    rows = detailed[-1]
    torch.testing.assert_close(rows.mean(1), torch.zeros_like(rows[:, 0]))
    rows.square().mean().backward()
    grad = module.seg_head[-1].weight.grad.flatten(1).abs().sum(1)
    assert torch.where(grad > 0)[0].tolist() == [11, 13]
    module.spatial_prior = False
    assert not module(x, return_raw=True, return_rows=True)[-1].any()


def test_same_pixels_and_no_measured_detail_in_student(monkeypatch):
    seed = study.TEST.start
    layout = m.g.bend
    item = p.sim.scene(seed, layout=layout)
    d, q, _ = s.perturb(item.p[None], item.q[None], seed)
    d = .9*d+.05*d.mean((-2, -1), keepdim=True)+.05/p.sim.D
    q = .95*q+.05/17
    depth, semantics, pixels = study.measurements(seed, d, q, layout)
    for step in (1, 2):
        _, full = p.past(seed, layout, step, step*p.speed(seed), all_classes=True)
        torch.testing.assert_close(semantics[step], full[0], atol=0., rtol=0.)
    depth0, pair = p.sequence(seed, layout, d, q, p.speed(seed))
    torch.testing.assert_close(depth0, depth)
    torch.testing.assert_close(semantics[:, 11:14:2], pair)
    _, count = kernel.row_targets(pixels, (p.sim.H, p.sim.W), 4)
    assert (count.sum(1) == 20).all()
    detail = study.observed(pixels)
    torch.testing.assert_close(detail.sum(1), torch.zeros_like(detail[:, 0]))
    estimate = student.train_student(ids=range(364000, 364002), steps=3)
    monkeypatch.setitem(study.observe.__globals__, 'observed', lambda _: pytest.fail('Read teacher at inference'))
    result = student.observe(seed, d, q, layout, ('student', 'flipped', 'flat'), None, 0.,
                             predict=estimate, previous=lambda z, x: x[:, :8])
    assert torch.isfinite(result).all()
    for mode in result[1:]:
        torch.testing.assert_close(mode.sum(0), result[0].sum(0))
    assert not torch.equal(result[0], result[1])


def test_trained_pixel_audit_agrees_with_per_ray_projection_and_uses_no_labels():
    audit = NS(**runpy.run_path(str(ROOT/'tools/eval/audit_ground_detail.py')))
    prob = torch.zeros(1, 17, 1, 1)
    prob[:, 11:14:2] = .5
    detail = torch.tensor([-.3, -.1, .1, .3]).view(1, 4, 1, 1)
    result = audit.trained_scores(prob, detail)
    y = (torch.arange(16)[None]+.5)/8-1
    index = torch.zeros_like(y, dtype=torch.long)
    a, b = lift.row_projection(prob[:, 11:14:2], detail, index, torch.ones_like(y), y)
    torch.testing.assert_close(result['trained_rows'].flatten(), (b-a)/(b+a))
    torch.testing.assert_close(result['trained_flip'], result['trained_rows'].flip(-1))
    links = torch.full((1, 16, 16), -1, dtype=torch.long)
    links[0, 1, 2], links[0, 15, 3] = 0, 3
    volume = torch.tensor([11, 13])
    rows = list(audit.measure(links, volume, torch.ones_like(volume), 2, links*0+255, result, prob))
    assert any(t[:5] == ('mixed', 13, 'trained_rows', 0, 1) for t in rows)
    assert any(t[:5] == ('mixed', 13, 'trained_flip', 1, 0) for t in rows)


def test_relative_row_control_reduces_to_previous_lift_when_flat():
    pair = lift.local_odds(torch.rand(3, 2, 3, 5))
    blank = torch.zeros(3, 4, 3, 5)
    index = torch.arange(16).repeat(3, 1)
    w = torch.rand(3, 16)
    actual = lift.row_projection(pair, blank, index, w, w, relative=True)
    torch.testing.assert_close(actual, lift.project(pair, index, w))
