"""Physical and statistical checks for the ground-row research code."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F


margin = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                              'tools/eval/probe_ground_margin.py')))
m, k = margin.m, margin.k


def test_partial_dot_products_preserve_logits_weights_and_gradients():
    gen = torch.Generator().manual_seed(5423)
    x, w, b = [torch.randn(shape, generator=gen, requires_grad=True) for shape in
               ((2, 64, 5, 7), (17, 64, 1, 1), (17,))]
    base = F.conv2d(x, w, b)
    original = torch.autograd.grad(base.sum(), (x, w, b))
    logits, score = k.grouped_logits(x, w, b)
    torch.testing.assert_close(logits, base)
    torch.testing.assert_close(score.mean(1), base[:, 13]-base[:, 11])
    grad = torch.autograd.grad(logits.sum(), (x, w, b), retain_graph=True)
    for a, b0 in zip(original, grad):
        torch.testing.assert_close(a, b0)
    row_grad = torch.autograd.grad(score[:, 1].sum(), (x, w, b))[0]
    assert (row_grad[:, 8:16] != 0).any()
    assert not row_grad[:, :8].any() and not row_grad[:, 16:].any()
    with pytest.raises(ValueError):
        k.grouped_logits(x, w, b, 7)


def test_row_counts_from_only_the_same_twenty_semantic_pixels():
    seed = m.TEST.start
    sim = m.sim
    _, image = sim.render(seed, layout=m.span.transverse)
    marked = image.masked_fill(~sim.pixel_split(seed)[1], 255)
    target, n = k.row_targets(marked[None], (sim.H, sim.W))
    rows, coarse = m.observations(seed, m.span.transverse, False)
    assert (n.sum(1) == 20).all()
    torch.testing.assert_close((target*n).sum(1, True)/20, coarse)
    torch.testing.assert_close(rows, torch.where(n > 0, target, coarse))
    empty, zero = k.row_targets(torch.full((1, 16, 4), 255), (2, 1))
    assert not zero.any() and not empty.any()


def test_plane_keeps_total_road_and_walk_mass_at_the_selected_depth():
    q = torch.zeros(1, 17, 1, 1)
    q[:, 11], q[:, 12], q[:, 13], q[:, 14] = .4, .1, .3, .2
    p = torch.tensor([.75, .25]).view(1, 2, 1, 1).requires_grad_()
    rows = torch.tensor([-1., 1.]).view(1, 2, 1, 1).requires_grad_()
    grid = torch.tensor([[[[0., -.5, -.5], [0., .5, .5], [8., 0., .5]]]])
    votes = k.query_ground(q, p, rows, grid, saturate=False)
    # With H=1 and zero padding, both coarse samples retain 75% (p and q).
    torch.testing.assert_close(votes[0, 0, 0, 0], torch.tensor(.75*.75*.75*.7))
    torch.testing.assert_close(votes[0, 2, 0, 1], torch.tensor(.25*.75*.75*.7))
    assert not votes[..., 2].any() and not votes[0, 2, 0, 0] and not votes[0, 0, 0, 1]
    swapped = k.query_ground(q, p, rows.flip(1), grid, saturate=False)
    torch.testing.assert_close(swapped.sum(1), votes.sum(1))
    votes[:, 0].sum().backward()
    assert torch.isfinite(rows.grad).all() and p.grad.abs().sum() > 0


def test_height_estimator_follows_unknown_level_ground_and_falls_back():
    q = torch.zeros(3, 17, 1, 1)
    q[:2, 11] = 1.
    p = torch.eye(3).view(3, 3, 1, 1)
    heights = k.estimate_height(q, p, torch.tensor(.1), torch.tensor([13., 21., 30.])[None, :, None, None], 1.85)
    torch.testing.assert_close(heights, torch.tensor([1.3, 2.1, 1.85]))


def test_post_decision_changes_only_within_ground_pair():
    label = torch.arange(18).to(torch.uint8)
    gap = torch.zeros(18)
    votes = torch.ones(18, 2)
    after = k.ground_margin(label, gap, votes, 0., 10.)
    changed = torch.where(label != after)[0].tolist()
    assert changed == [11] and after[11] == 13 and after.dtype == label.dtype


def test_sparse_confusion_and_overlap_counts_agree_with_direct_recomputation():
    truth = torch.tensor([13, 11, 13, 11, 7, 17, 11, 13, 7])
    before = torch.tensor([11, 11, 13, 13, 13, 11, 7, 13, 7])
    after = torch.tensor([13, 11, 11, 11, 11, 13, 7, 13, 7])
    group = torch.tensor([4, 1, 5, 0, -1, -1, 1, 2, -1])
    data = SimpleNamespace(col=torch.arange(len(truth)), target=torch.stack((truth*0, truth), 1))
    record = dict(labels=before[None].numpy(), truth=truth.numpy(), scene=np.zeros(len(truth), int),
                  group=group.numpy(), hist=m.g.histograms(data, before, 1)[None])
    h, counts = margin.metrics(record, after[None].numpy())
    np.testing.assert_array_equal(h[0], m.g.histograms(data, after, 1))
    np.testing.assert_array_equal(counts[0], m.g.counts(data, after, group[group >= 0], 1))


def test_compressed_estimator_has_no_access_to_fine_semantic_labels(monkeypatch):
    def forbid(*args):
        raise AssertionError('Read fine labels at test time')
    monkeypatch.setitem(m.dataset.__globals__, 'observations', forbid)
    def estimate(p, q):
        return q[:, :1].expand(-1, 8, -1, -1)
    learned = m.dataset(m.TEST[:1], 'bend', 'learned', estimator=estimate)
    base = m.dataset(m.TEST[:1], 'bend', 'baseline')
    assert torch.equal(learned.col, base.col) and torch.equal(learned.target, base.target)
    assert torch.equal(learned.features[:, :2], base.features[:, :2])
    assert not torch.equal(learned.features, base.features)


def test_training_exposure_edits_labels_without_changing_depth_or_input_budget():
    seed = m.TRAIN.start+1
    a, l = m.sim.render(seed, layout=m.span.varied)
    b, r = m.sim.render(seed, layout=m.training_cross)
    assert torch.equal(a, b)
    assert ((l == r) | ((l == 11) & (r == 13))).all()
    old = m.dataset(m.TRAIN[:3], 'train', 'baseline')
    new = m.dataset(m.TRAIN[:3], 'cross_train', 'baseline')
    assert torch.equal(old.col, new.col)
    assert torch.equal(old.features[:, :2], new.features[:, :2])
    assert (old.target[:, 1] != new.target[:, 1]).any()


def test_native_votes_ignore_extra_subrow_information(monkeypatch):
    q = torch.rand(1, 17, 16, 44).softmax(1)
    p = torch.rand(1, 88, 16, 44).softmax(1)
    def fake(sign):
        return lambda *args: (torch.full((1, 8, 16, 44), sign), torch.zeros(1, 1, 16, 44))
    monkeypatch.setattr(m, 'observations', fake(1.))
    x, h = margin.votes(1, p, q, m.g.bend)
    monkeypatch.setattr(m, 'observations', fake(-1.))
    y, t = margin.votes(1, p, q, m.g.bend)
    assert torch.equal(h, t) and torch.equal(x[1], y[1])
    assert not torch.equal(x[2], y[2])


def test_fresh_render_matches_original_at_default_and_varies_with_height():
    a, x = m.sim.render(51, boxes=[])
    b, y = m.sim.render(51, boxes=[], camera_height=1.6)
    assert torch.equal(a, b) and torch.equal(x, y)
    c, _ = m.sim.render(51, boxes=[], camera_height=1.3)
    torch.testing.assert_close(c[-1], a[-1]*(1.3/1.6))


def test_height_intercept_handles_an_additive_depth_bias():
    # True distances are 15m and 10m, but both estimates are long by 0.5m.
    slope = torch.tensor([.1, .15]).reshape(1, 1, 2, 1)
    bins = torch.tensor([10.5, 15.5]).reshape(1, 2, 1, 1)
    p = torch.tensor([0., 1., 1., 0.]).reshape(1, 2, 2, 1)
    q = torch.zeros(1, 17, 2, 1)
    q[:, 13] = 1.
    fit = k.estimate_height(q, p, slope, bins, 1.25, fit_offset=True)
    torch.testing.assert_close(fit, torch.tensor([1.5]))
    assert k.estimate_height(q, p, slope, bins, 1.25).item() > 1.55
