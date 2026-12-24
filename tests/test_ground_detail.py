"""Verify which signals are available and which quantities each experiment fixes."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch


def probe(filename):
    path = Path(__file__).resolve().parents[1]/'tools/eval'/filename
    return SimpleNamespace(**runpy.run_path(str(path)))


t = probe('probe_ground_tiles.py')
r = probe('probe_ground_range.py')
audit = probe('audit_ground_detail.py')
panel = probe('probe_printed_ground.py')


def test_vertical_tiles_recover_footprint_with_identical_samples_and_ignore_empty_rows():
    x = torch.full((1, 8, 16), 255)
    x[:, 0, 0], x[:, 1, 0], x[:, 2, 5], x[:, 7, 1] = 11, 13, 13, 11
    y = t.tile(x, (1, 2), (4, 1))
    expected = torch.tensor([0., 1., 0., -1.])
    torch.testing.assert_close(y[0, 0, 0, :, 0], expected)
    assert not y[0, 0, 1].any()
    assert torch.equal(t.image(y)[0, 0, :, 0], expected)
    with pytest.raises(ValueError):
        t.tile(x, (1, 2), (3, 1))


def test_four_to_one_and_two_by_two_do_not_mix_cells_or_views():
    y = torch.randint(11, 14, (2, 24, 32))
    z = t.tile(y, (3, 4), (1, 1))
    for scale in t.SIZES.values():
        scores = t.tile(y, (3, 4), scale)
        torch.testing.assert_close(scores.mean((-2, -1), True), z)
        tiled = t.image(scores)
        assert tiled.shape == (2, 1, 3*scale[0], 4*scale[1])


def test_detail_is_invariant_to_a_constant_offset_and_preserves_the_coarse_mean():
    v = torch.rand(2, 3, 4, 4, 1)
    q = torch.randn(2, 17, 3, 4).softmax(1)
    packed = t.pack(q, v)
    torch.testing.assert_close(t.pack(q, v+.2), packed)
    torch.testing.assert_close(packed.mean((-2, -1)), q[:, 13]-q[:, 11])
    assert not torch.equal(t.image(packed), t.image(packed.flip(-2)))


def test_same_distribution_as_previous_vertical_query_at_equal_resolution():
    p = torch.rand(1, 88, 3, 5).softmax(1)
    q = torch.rand(1, 17, 3, 5).softmax(1)
    v = torch.rand(1, 3, 5, 4, 1)*2-1
    grid = torch.rand(1, 16, 24, 3)*2-1
    projected = t.query(p, q, grid, [v]*(len(t.MODES)-1))
    ref = t.a.k.query_ground(q, p, v[..., 0].permute(0, 3, 1, 2), grid, saturate=False)
    torch.testing.assert_close(projected[:1], ref[:, ::2])
    assert projected.shape == (len(t.MODES), 2, 16, 24)


def test_compressed_and_range_variants_do_not_use_subrow_or_scene_labels(monkeypatch):
    def forbid(*args, **kwargs):
        raise AssertionError('Access to fine labels')
    monkeypatch.setitem(t.observe.__globals__, 'pixels', forbid)
    monkeypatch.setattr(t.sim, 'render', forbid)
    monkeypatch.setattr(r.m.sim, 'render', forbid)
    p = torch.rand(1, 88, 16, 44).softmax(1)
    q = torch.rand(1, 17, 16, 44).softmax(1)
    rows = t.inferred_rows(p, q, lambda p, q: q[:, :8])
    assert rows.shape == (1, 16, 44, 4, 1)
    x, _ = r.observe(0, p, q, forbid)
    assert x.shape == (len(r.MODES), 2, 100, 140)


def test_mean_depth_control_preserves_average_per_view_and_masks_invalid_locations():
    p = torch.tensor([.1, .9, .4, .6]).reshape(2, 2, 1, 1)
    q = torch.zeros(2, 17, 1, 1)
    q[:, 11] = 1
    grid = torch.tensor([[[[0., 0., -.5], [0., 0., .5], [3., 4., 0.]]]]).expand(2, -1, -1, -1)
    pair, mass, avg, split = r.support(p, q, grid)
    torch.testing.assert_close(avg[..., :2], torch.full_like(mass[..., :2], .5))
    assert not avg[..., 2].any()
    torch.testing.assert_close(pair.sum(1), split.sum(1))
    assert not r.support(p, q, grid+10.)[2].any()


def test_row_ridge_recovers_a_shared_signal_and_cannot_move_the_cell_average():
    torch.manual_seed(426)
    early = torch.randn(3, 8, 20, 24)
    late = torch.randn(3, 8, 5, 6)
    z = audit.features(early, late)
    assert z['early'].shape == z['late'].shape == (3, 5, 6, 4, 8)
    y = audit.center(z['early'])[..., 2]
    count = torch.ones_like(y)
    weights = {k: audit.solve(audit.statistics(x, y, count)) for k, x in z.items()}
    prob = torch.rand(3, 17, 5, 6).softmax(1)
    pred = audit.predict(prob, early, late, weights)
    for k in z:
        scores = z[k] @ weights[k]
        torch.testing.assert_close(pred[k], pred['head']+(scores-scores.mean(-1, True)))
        torch.testing.assert_close(pred[k].mean(-1), prob[:, 13]-prob[:, 11])
        torch.testing.assert_close(pred[k].flip(-1), pred[k+'_reverse'])
    assert (pred['early']-pred['head']-y).square().mean() < .03*y.square().mean()
    with pytest.raises(ValueError):
        audit.solve(audit.statistics(z['early'], y, count*0))


def test_ground_links_separate_teacher_mistakes_compression_and_sparse_visibility():
    # One cell contains a distant sidewalk row and three road rows.
    png = torch.full((1, 16, 16), 11)
    png[:, :4] = 13
    links = torch.full_like(png, -1)
    links[0, 0, 0], links[0, 12, 1], links[0, 12, 2] = 7, 8+1, 16+3
    vol = torch.tensor([13, 11, 13])
    visible = torch.tensor([1, 1, 0])
    def read():
        return {(s, c, k): (r, w, other) for s, c, k, r, w, other, *_ in
                audit.measure(links, vol, visible, 8, png)}
    m = read()
    assert m['all', 13, 'pixel'] == (0, 1, 0)
    assert m['mixed', 13, 'cell'] == (1, 0, 0)
    counts = list(audit.measure(links, vol, visible, 8, png))
    assert ('mixed', 13, 'cell', 1, 0, 0, 1, 0, 0, 0, None, None) in counts
    assert m['mixed', 13, 'rows'] == (0, 1, 0)
    assert m['mixed', 11, 'rows'] == (1, 0, 0)
    links[0, 0, 0] = 1
    png[:, :4] = 255
    n = read()
    base, rows, _ = audit.teacher_rows(png)
    signals = dict(head=base.expand_as(rows), early=-rows)
    counts = list(audit.measure(links, vol, visible, 8, png, signals))
    assert ('all', 13, 'early', 0, 1, 0, 0, 0, 1, 1, 0, 1) in counts
    assert n['all', 13, 'pixel'] == (0, 0, 1)
    assert n['mixed', 13, 'rows'] == (0, 0, 0)


def test_anchor_split_excludes_other_frames_of_a_scene():
    info = [dict(scene_token=i//3) for i in range(36)]
    a, b = audit.choose(info, 4, 8, 123)
    assert len({i//3 for i in a+b}) == 12
    assert (a, b) == audit.choose(info, 4, 8, 123)
    with pytest.raises(ValueError):
        audit.choose(info, 4, 9, 123)


def test_colorless_guidance_matches_bilinear_and_reversal_is_within_one_cell():
    rgb = torch.ones(2, 3, 32, 48)
    pred = torch.rand(2, 2, 32, 48).softmax(1)
    controls = dict(panel.candidates(rgb, pred, 8))
    torch.testing.assert_close(controls['guided'], controls['coarse'])
    assert not torch.equal(controls['reverse'], controls['vertical'])
    assert controls['fine'].shape == controls['vertical'].shape


def test_subtracting_identical_log_odds_cannot_add_a_class_bias():
    labels = np.asarray([[11, 13, 17, 7]], dtype=np.uint8)
    record = dict(labels=labels, gap=np.asarray([[1., -2., 0., 1.]], dtype='float32'),
                  evidence=np.random.default_rng(17).random((4, len(t.MODES), 2)))
    assert np.array_equal(t.scores(record, 'flat', (4., 4.), 'difference'), labels)


def test_unknown_subrow_allocation_bound_is_tight_under_an_adversarial_partition():
    # Four equally sized parts. The entire minority is in the first part.
    x = torch.linspace(.5, 1., 51)
    for k in (1, 2, 4):
        worst = (1-k*(1-x)).clamp_min(0.)
        torch.testing.assert_close(r.floor_margin(x, k), (2*worst-1).relu())
    assert not r.floor_margin(torch.tensor(.875))
    with pytest.raises(ValueError):
        r.floor_margin(x, 0)


def test_zero_ground_support_means_no_native_or_bounded_votes():
    p = torch.full((1, 88, 16, 44), 1./88)
    q = torch.zeros(1, 17, 16, 44)
    q[:, 4] = 1.
    votes, _ = r.observe_bounds(84, p, q)
    # The last, intentionally wrong control infers ground from an absent opposite label.
    assert not votes[:-1].any()
    assert votes[-1].any()
