"""Window training must keep measured input cost separate from supervision."""
from types import SimpleNamespace

import pytest
import torch

from tools.eval import bench_priorocc_window as w

bench = w.bench


@pytest.fixture
def cache(monkeypatch):
    monkeypatch.setattr(bench, 'FH', 3)
    monkeypatch.setattr(bench, 'FW', 4)
    q = torch.zeros(6, 6, 17, 3, 4, dtype=torch.float16)
    q[:, :, 7] = torch.arange(1, 37).reshape(6, 6, 1, 1) / 64
    q[:, :, 8] = .125  # Legacy ID discarded by mapped_cityscapes.
    q[:, :, 11] = .875 - q[:, :, 7]
    xy = torch.zeros(6, 6, 3, 4, 2, 17, dtype=torch.float16)
    xy[..., 0, 7], xy[..., 1, 11] = .375, -.25
    return dict(scenes=['a'] * 3 + ['b'] * 3, feats=None, segs=q, layout=xy)


def student(name):
    return SimpleNamespace(variant=name, student=True, requires_prior=name in bench.PRIOR_INPUTS)


@pytest.mark.parametrize('name', bench.PNG_STUDENTS)
def test_window_sources_and_cost_per_frame(cache, monkeypatch, name):
    monkeypatch.setattr(bench, '_augment_prior_train', lambda q, rng: (q, 'clean'))
    net = student(name)
    w.prepare_cache(cache, name)
    policy = w.semantic_protocol(name)
    layout = name in bench.LAYOUT_STUDENTS
    assert 'feats' not in cache and ('layout' in cache) == layout
    assert policy['prior_channels'] == (51 if layout else 17 if net.requires_prior else 0)
    assert (policy['model_input'] == 'rgb') == (not net.requires_prior)
    assert (policy['classification_target'] == 'mapped_png') == (name in bench.PNG_TARGETS)
    assert policy['joint_target'] == 'visible_surface' and not policy['online_segmentation']
    for offset in (-1, 0):
        prior, target, kinds, size = w.semantic_batch(net, cache, [2, 5], offset, 'cpu')
        expected = torch.cat([bench.external_input(net, cache, i + offset, 'cpu') for i in [2, 5]])
        if net.requires_prior:
            torch.testing.assert_close(prior, expected)
            assert kinds == ('clean', 'clean')
        else:
            assert prior is None and not kinds
        if not offset and name in bench.PNG_TARGETS + bench.CAMERA_STUDENTS[1:]:
            torch.testing.assert_close(target, expected[:, :17])
            assert not target[:, 8].any()
        else:
            assert target is None
        transferred = (prior is not None or target is not None)
        assert size == (expected.numel() * 2 if transferred else 0)


@pytest.mark.parametrize('name', ['Real_v97_both', 'Real_v98_combined'])
def test_prior_corruption_only_changes_current_input(cache, monkeypatch, name):
    def corrupt(q, rng):
        return bench._corrupt_val_seg(q, 'local_vru_miss'), 'local_vru'
    monkeypatch.setattr(bench, '_augment_prior_train', corrupt)
    net = student(name)
    original = {k: cache[k].clone() for k in ('segs', 'layout')}
    clean = bench.external_input(net, cache, 2, 'cpu')
    prior, target, kinds, _ = w.semantic_batch(net, cache, [2], 0, 'cpu')
    assert kinds == ('local_vru',) and not prior[:, 7].any()
    torch.testing.assert_close(prior[:, 11], clean[:, 7] + clean[:, 11])
    if name == 'Real_v97_both':
        torch.testing.assert_close(target, clean)
    else:
        assert target is None
        for start in (17, 34):
            assert not prior[:, start + 7].any()
            torch.testing.assert_close(prior[:, start + 11], clean[:, start + 7] + clean[:, start + 11])
    previous, target, kinds, _ = w.semantic_batch(net, cache, [2], -1, 'cpu')
    assert target is None and kinds == ('clean',)
    torch.testing.assert_close(previous, bench.external_input(net, cache, 1, 'cpu'))
    for k in original:
        torch.testing.assert_close(cache[k], original[k])


def test_augmentation_replay_and_causality(cache):
    net = student('Real_v98_combined')
    ids = [5, 2, 4]
    prior, _, kinds, _ = w.semantic_batch(net, cache, ids, 0, 'cpu')
    for x, kind, i in reversed(list(zip(prior.chunk(len(ids)), kinds, ids))):
        single, _, single_kind, _ = w.semantic_batch(net, cache, [i], 0, 'cpu')
        torch.testing.assert_close(single, x, atol=0, rtol=0)
        assert single_kind == (kind,)
    for batch, offset in (([2], 1), ([0], -1), ([3], -1)):
        with pytest.raises(ValueError):
            w.semantic_batch(net, cache, batch, offset, 'cpu')


def test_require_only_cache_fields_in_protocol(cache):
    no_png = {'scenes': cache['scenes']}
    with pytest.raises(ValueError, match='histograms'):
        w.prepare_cache(no_png, 'Real_v97_prior')
    with pytest.raises(ValueError, match='offsets'):
        w.prepare_cache(dict(no_png, segs=cache['segs']), 'Real_v98_layout')
    legacy = dict(cache)
    w.prepare_cache(legacy, 'Real_v8_pair')
    prior, target, _, size = w.semantic_batch(student('Real_v8_pair'), legacy, [2], 0, 'cpu')
    assert prior is None and size == target.numel() * 4
    torch.testing.assert_close(target, cache['segs'][2].float())
    assert target[:, 8].any() and 'layout' not in legacy
    w.prepare_cache(cache, 'Real_v86_surface')
    assert cache.keys() == no_png.keys()
    for offset in (0, -1):
        assert w.semantic_batch(student('Real_v86_surface'), cache, [2], offset, 'cpu') == (None, None, (), 0)


def test_png_classification_preserves_surface_support(monkeypatch):
    grid = dict(x=(0., 2., 1.), y=(0., 2., 1.), z=(0., 1., 1.))
    monkeypatch.setattr(bench, 'GRID_CFG', grid)
    pts = torch.zeros(12, 2, 2, 2, 3)
    pts[..., 0] = torch.tensor([1., 3.])
    pts[:, 1, :, :, 1] = 1.
    gt = torch.tensor([[7, 17, 17, 15], [4, 17, 17, 3]]).view(2, 2, 2, 1)
    mask = torch.ones_like(gt, dtype=torch.bool)
    baseline = gt.clone()
    surface, expected_pairs = bench.surface.surface_targets(pts, gt, mask, grid)
    png = torch.zeros_like(surface)
    png[:, 11] = 1.
    for name in bench.PNG_STUDENTS + ('Real_v8_pair',):
        cls = png if name in bench.PNG_TARGETS + ('Real_v8_pair',) else None
        support, target, pairs = w.training_targets(name, cls, pts, gt, mask)
        torch.testing.assert_close(support, png if name == 'Real_v8_pair' else surface)
        torch.testing.assert_close(target, surface if cls is None else png)
        torch.testing.assert_close(pairs, expected_pairs)
    torch.testing.assert_close(gt, baseline)
    with pytest.raises(ValueError):
        w.training_targets('Real_v97_prior', png, pts, gt, mask)


@pytest.mark.parametrize('name', ['Real_v97_prior', 'Real_v98_norm', *bench.LAYOUT_STUDENTS])
def test_prior_batch_backpropagates_through_both_temporal_heads(cache, monkeypatch, name):
    torch.manual_seed(7001)
    monkeypatch.setattr(bench, 'GRID_CFG', dict(x=(-4., 4., 1.), y=(-4., 4., 1.), z=(-1., 5.4, .4)))
    net = bench.RealV7BenchModel(name, torch.randn(152, 256, 1, 1) * .02, torch.zeros(152))
    features = torch.randn(12, 256, 3, 4, requires_grad=True)
    xyz = torch.rand(12, 88, 3, 4, 3) * 3
    net.eval()
    with torch.no_grad():
        previous = w.semantic_batch(net, cache, [2, 5], -1, 'cpu')[0]
        old = net.forward_frame(features, previous, xyz, batch_size=2)[0]
        singles = [net.forward_frame(x, p, points)[0]
                   for x, p, points in zip(features.chunk(2), previous.chunk(2), xyz.chunk(2))]
        torch.testing.assert_close(old, torch.cat(singles), atol=2e-5, rtol=1e-4)
    net.train()
    prior = w.semantic_batch(net, cache, [2, 5], 0, 'cpu')[0]
    y, _, aux, _ = net.forward_frame(features, prior, xyz, batch_size=2, return_aux=True)
    assert aux['joint'][2].size(1) == (4 if name in bench.LAYOUT_STUDENTS else 2)
    head = w.fp.PathHead('flux')
    head.occupancy = w.fp.PathHead('dual')
    maps = torch.randint(-1, 64, (2, 5, 3, 64), dtype=torch.int32)
    ix = torch.randint(0, 64 * 16, (2, 5, 20))
    votes = w.selected_votes(y, old.half(), maps, ix)
    w.temporal_loss(head, votes, torch.randint(0, 18, ix.shape)).backward()
    for grad in (features.grad, head.routes.grad[1:], head.occupancy.routes.grad[1:]):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
