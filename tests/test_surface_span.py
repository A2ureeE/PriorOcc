"""A spatial prior may change ground features, never the ray sides or targets."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


span = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                           'tools/eval/probe_surface_span.py')))


@pytest.mark.parametrize('study', [span.SPAN, span.LINE, span.SUPPORT])
def test_signed_pair_and_projection_are_preserved(study):
    gen = torch.Generator().manual_seed(201)
    prior = torch.rand(2, 17, 19, 23, generator=gen, requires_grad=True)
    side = torch.randn(prior.shape, generator=gen, requires_grad=True)
    hit = span.r.class_surface(prior)
    channels = list(range(11))+[15, 16]
    for mode in study.modes:
        a, b = span.read(prior, side, mode, study).chunk(2, 1)
        torch.testing.assert_close((a-b)/2, side)
        centre = (a+b)/2
        torch.testing.assert_close(centre[:, channels], hit[:, channels])
        if mode in ('ordered', 'directional'):
            torch.testing.assert_close(centre, hit)
        if mode == 'contrast':
            torch.testing.assert_close(centre.sum(1), hit.sum(1))
        if mode == 'blind':
            delta = (centre-hit)[:, 11:15]
            torch.testing.assert_close(delta, delta[:, :1].expand_as(delta))
        if mode in ('square', 'surface'):
            avg = F.avg_pool2d(hit[:, 11:15], 17, 1, 8, count_include_pad=False)
            torch.testing.assert_close(centre[:, 11:15]-hit[:, 11:15], avg)
        loss = a.square().mean()+b.square().mean()
        gradients = torch.autograd.grad(loss, (prior, side))
        assert all(t.isfinite().all() and t.abs().sum() > 0 for t in gradients)
    with pytest.raises(ValueError):
        span.read(prior, side, 'invalid', study)


def test_along_does_not_fill_adjacent_parallel_strips():
    x = torch.zeros(1, 17, 21, 21)
    x[:, 11, 10, 10] = 1.
    x[:, 7, 10, 10] = 1.
    a = span.read(x, torch.zeros_like(x), 'along', span.LINE)
    assert torch.count_nonzero(a[0, 7]) == 1
    assert torch.count_nonzero(a[0, 11]) == 17
    assert not a[0, 11, :, :10].any() and not a[0, 11, :, 11:].any()
    assert a[0, 11, 2, 10] > 0 and not a[0, 11, 1, 10]


def test_transverse_strip_and_fixed_samples():
    study = span.LINE
    ids = range(study.test.start, study.test.start+2)
    data = span.dataset(ids, 'transverse', 'directional', study)
    group = span.g.groups(ids, data, 'median')
    assert (group % 6 >= 4).any()
    for mode in ('along', 'unpaired', 'blind'):
        other = span.dataset(ids, 'transverse', mode, study)
        assert torch.equal(data.col, other.col) and torch.equal(data.target, other.target)
        assert torch.equal(data.features[:, :2], other.features[:, :2])
        assert not torch.equal(data.features, other.features)
    for plan in (span.SPAN, span.LINE, span.SUPPORT):
        expected = span.probe.dataset(ids, 'bend', 'directional')
        actual = span.dataset(ids, 'bend', 'directional', plan)
        assert torch.equal(expected.features, actual.features)


def test_bias_sweep_matches_a_direct_decision_including_ties():
    check = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                                'tools/eval/check_surface_bias.py')))
    # Each of the four spatial groups contributes one row. The final row
    # predicts a non-ground object, so every setting must leave it alone.
    truth = torch.tensor([11, 11, 13, 13, 7])
    data = SimpleNamespace(counts=[5], col=torch.arange(5),
                           target=torch.stack((torch.zeros_like(truth), truth), 1))
    scores = torch.zeros(5, 18)
    scores[:, 13] = 2.
    scores[:, 11] = torch.tensor([2., 3., 1., 2., 2.])
    scores[4, 7] = 5.
    group = torch.tensor([0, 1, 4, 5])
    h, c, d = check.measure(lambda _, rows: scores[rows], data, group)
    record = {'a': h, 'a_counts': c, 'a_delta': d}
    for j in (0, check.ZERO-20, check.ZERO, check.ZERO+20, len(check.BIAS)-1):
        ref = scores.argmax(1)
        ref[:4] = torch.where(scores[:4, 11]+float(check.BIAS[j]) >= scores[:4, 13], 11, 13)
        hist, counts = check.at(record, 'a', j)
        assert (hist == check.g.histograms(data, ref, 1)).all()
        assert (counts == check.g.counts(data, ref, group, 1)).all()


def test_support_never_introduces_an_unseen_ground_class():
    x = torch.zeros(2, 17, 21, 21)
    x[0, 11, :, 10] = 1.
    x[0, 11, 10, 10] = 0.
    x[0, 13, 10, 10] = 1.
    x.requires_grad_()
    zero = torch.zeros_like(x)
    candidate = span.read(x, zero, 'supported', span.SUPPORT)
    a = candidate[:, :17]
    h = span.r.class_surface(x)
    assert torch.equal(a == 0, x == 0)
    assert a[0, 11, 9, 10] > h[0, 11, 9, 10]
    assert a[0, 11, 10, 10] == 0
    assert (a >= h).all() and not a[1].any()
    candidate.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_common_effect_does_not_change_ground_total_in_contrast_control():
    x = torch.rand(1, 17, 22, 21)
    sides = torch.rand_like(x)
    broad = span.read(x, sides, 'surface', span.SPAN)
    common = span.read(x, sides, 'blind', span.SPAN)
    torch.testing.assert_close(broad.sum(1), common.sum(1))
