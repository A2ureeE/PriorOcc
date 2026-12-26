"""Counterfactual ray averaging: arithmetic, training graph and scoring support."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import fit_flat_v153 as fit
from tools.eval import score_flat_v153 as score


def test_flat_retains_pixel_mass_and_ignores_column_identity():
    q = torch.tensor([[.8, .2], [.1, .9], [.3, .7], [.6, .4]], dtype=torch.double)
    mass = q.new_tensor([.25, .3, .75, .1])
    pix = torch.tensor([4, 0, 4, 3])
    actual = fit.flat(q, mass, pix, 6, torch.zeros_like(pix), 1)
    expected = q.clone()
    expected[0] = expected[2] = .25*q[0] + .75*q[2]
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1), torch.ones_like(mass))
    for p in pix.unique():
        sel = pix == p
        torch.testing.assert_close(mass[sel]@actual[sel], mass[sel]@q[sel])
    assert fit.flat(q[:0], mass[:0], pix[:0], 6, pix[:0], 5).shape == (0, 2)


def test_gradient_includes_mass_denominator_and_all_depths():
    q = torch.tensor([[.8, .2], [.25, .75], [.1, .9]], dtype=torch.double, requires_grad=True)
    mass = torch.tensor([.1, .2, .25], dtype=torch.double, requires_grad=True)
    pix = torch.tensor([3, 3, 1])
    f = lambda y, p: fit.flat(y, p, pix, 5, torch.arange(3), 3)
    assert torch.autograd.gradcheck(f, (q, mass))
    a = f(q, mass)[0, 0]
    q_grad, mass_grad = torch.autograd.grad(a, (q, mass))
    torch.testing.assert_close(q_grad, q.new_tensor([[1./3, 0.], [2./3, 0.], [0., 0.]]))
    torch.testing.assert_close(mass_grad[:2], (q[:2, 0]-a)/mass[:2].sum())
    assert mass_grad[2] == 0 and mass_grad[0] > 0 > mass_grad[1]


def test_v130_backprop_and_pair_supervision_are_live(monkeypatch):
    b = fit.b
    monkeypatch.setattr(b, 'GRID_CFG', dict(x=(-4., 4., 1.), y=(-4., 4., 1.), z=(-1., 5.4, .4)))
    monkeypatch.setattr(fit, 'max_memory', lambda: 0)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(153)
        feat = torch.randn(4, 256, 3, 4)
        points = torch.rand(4, 88, 3, 4, 3)*3.
        net = b.RealV7BenchModel(fit.probe.MODEL, torch.randn(152, 256, 1, 1)*.02, torch.zeros(152))
        with torch.no_grad():
            net.lifter.v_head.weight.normal_(std=.1)
        ref = deepcopy(net)
        hook = fit.TrainHook()
        net.live_transform = hook
        assert fit.fingerprint(ref) == fit.fingerprint(net)
        assert sum(p.numel() for p in net.parameters()) == 150111
        clean, dp0, aux0, _ = ref.forward_frame(feat, None, points, return_aux=True, batch_size=2)
        pred, dp1, aux1, _ = net.forward_frame(feat, None, points, return_aux=True, batch_size=2)
        assert torch.equal(dp0, dp1) and torch.equal(aux0['s_vis_log'], aux1['s_vis_log'])
        assert not torch.equal(clean, pred)
        pairs = torch.tensor([[1, 0, 8, 2, 4], [47, 87, 27, 7, 12]])
        p0 = b.surface.pair_loss(aux0['joint'], pairs, 88, 12)
        p1 = b.surface.pair_loss(aux1['joint'], pairs, 88, 12)
        assert torch.equal(p0, p1) and p1.requires_grad
        # Only post-lift loss contributes to the following gradient checks.
        pred.square().mean().backward()
        assert hook.calls == 1 and hook.initial[0]['mass_error'] < 1.e-6
        assert min(hook.initial[0][k] for k in ('q_grad', 'flat_grad', 'mass_grad')) > 0
        for h in (net.lifter.u_head, net.lifter.v_head, net.lifter.s_vis, net.depth_conv):
            assert h.weight.grad.isfinite().all() and h.weight.grad.abs().sum() > 0


def test_held_window_rejects_cross_scene_history():
    d = SimpleNamespace(ids=list(range(8)), pack={'scenes': ['a']*7+['b']}, anchors={2})
    obs = SimpleNamespace(j=2, i=2, old=torch.ones(1), scene='a', odom='predict')
    assert score.validate_targets(d, obs)[1] == 'predict'
    d.pack['scenes'][6] = 'b'
    with pytest.raises(ValueError, match='Invalid motion'):
        score.validate_targets(d, obs)
    obs.j, obs.i, obs.scene = 6, 6, 'b'
    with pytest.raises(ValueError, match='across scene'):
        score.validate_targets(d, obs)
    obs.old, obs.raw = None, torch.ones(1)
    old, delta = score.validate_targets(d, obs)
    assert old.item() == 0 and np.array_equal(delta, np.eye(4))


def test_fixed17_pooling_is_first_over_sites_then_over_times():
    rows = [dict(scene=scene, tier=tier) for scene in ('a', 'b') for tier in score.TIERS]
    hist = np.zeros((2, len(rows), 18, 18), np.int64)
    hist[:, :6, 7, 7] = 1
    hist[:, 6:, 7, 17] = 9
    hist[:, 8, 7, 17] = 0
    hist[:, 8, 7, 7] = 9
    result = list(score.summarize(hist, rows, ('joint', 'flat')))
    future = next(r for r in result if r['scene'] == 'all' and r['horizon'] == 'future')
    assert future['frames'] == 2
    assert future['pedestrian'] == pytest.approx(32.5)
    assert future['miou17'] == pytest.approx(32.5/17.)
    assert future['no_truck'] == pytest.approx(32.5/16.)
    hist[1, 0, 0, 1] += 1
    with pytest.raises(ValueError, match='target sites'):
        list(score.summarize(hist, rows, ('joint', 'flat')))


def test_readout_agrees_with_generic_fixed_flux():
    g = torch.Generator().manual_seed(153)
    head = score.fp.PathHead('flux')
    head.occupancy = score.fp.PathHead('dual')
    with torch.no_grad():
        for par in head.parameters():
            par.normal_(std=.3, generator=g)
        for cold in (False, True):
            x = torch.rand((4, 4, 3, 18), generator=g).half()
            old = torch.zeros_like(x) if cold else torch.rand(x.shape, generator=g).half()
            table = score.fp.indices(np.eye(4), 2, 4, 4, 'cpu')
            table[0, 0] = -1
            rows = torch.arange(48)
            state = score.tp.normalized(old), score.tp.normalized(x)
            fast = score.tp.predict(state, table, rows, head, 2, {})[0]
            generic = head.decide(score.fp.query((old, x), table, rows), 2)
            assert torch.equal(fast, generic)


def test_summarizer_does_not_pool_seeds_or_count_a_seed_twice():
    from tools.eval import summarize_flat_v153 as summ
    rows = [dict(scene='a', tier=tier) for tier in score.TIERS]
    a = np.zeros((4, len(rows), 18, 18), dtype=np.int64)
    a[:, :, 7, 7], a[:, :, 17, 17] = 1, 9
    b = a.copy()
    b[0, :, 17, 7], b[0, :, 17, 17] = 9, 0
    runs = [(rows, x, dict(seed=seed, fold='A')) for seed, x in enumerate([a, b])]
    results, deltas, breakdown = summ.aggregate(runs)
    pooled = next(r for r in results if r['model'] == 'joint' and r['seed'] == 'average')
    assert pooled['pedestrian'] == pytest.approx(55.)
    contrast = next(r for r in deltas if r['left'] == 'joint' and r['right'] == 'flat'
                    and r['seed'] == 'average' and r['horizon'] == 'future')
    assert contrast['miou17'] == pytest.approx(-45./17.)
    class_count = next(r for r in breakdown if r['model'] == 'joint' and r['seed'] == 1
                       and r['category'] == 'pedestrian')
    assert class_count['extra_on_free'] == 9 and class_count['extra_on_other'] == 0
    with pytest.raises(ValueError, match='independent seeds'):
        summ.aggregate([runs[0], runs[0]])


def test_latent_probe_uses_intersection_without_counting_missing_depths():
    from tools.eval import probe_flat_v153 as diagnostics
    q = torch.tensor([[.9, .1], [.3, .7], [.6, .4], [.4, .6]])
    p, group = torch.full((4,), .2), torch.tensor([1, 0, 0, 1])
    depth = torch.tensor([0, 2, 1, 2])
    pairs = torch.tensor([[1, 0, 2, 0, 1], [0, 1, 2, 0, 1]])
    def entry(indices):
        y, g, mass = q[indices], group[indices], p[indices]
        return dict(clean=y, ray=fit.flat(y, mass, g, 3, None, 0)), g, mass, depth[indices]
    output = diagnostics.compare({'joint': entry([0, 1, 2, 3]), 'flat': entry([3, 0, 1])},
                                 pairs, 3, 3)
    assert (output['joint']['eligible'], output['flat']['eligible']) == (2, 1)
    for record in output.values():
        assert record['common'] == record['win'] == 1
        assert record['margin_sum'] == pytest.approx(.5)
    blank = diagnostics.compare({'a': entry([0, 1, 2]), 'b': entry([3, 0, 1])}, pairs, 3, 3)
    assert diagnostics.pool([blank['a']])['win_avg'] is None


def test_common_target_check_pairs_frames_not_origins():
    from tools.eval import summarize_flat_v153 as summ
    rows = [dict(scene='scene', tier=tier, target=j) for tier in score.TIERS for j in [10, 11]]
    rows.append(dict(scene='scene', tier='current', target=20))
    counts = np.zeros((4, len(rows), 18, 18), dtype=np.int64)
    counts[:, :, 7, 7] = 1
    kept, hist, _ = summ.matched_targets((rows, counts, {}))
    assert len(kept) == 12 and hist.shape == (4, 12, 18, 18)
    assert {r['target'] for r in kept} == {10, 11}
    counts[:, 3, 7, 7] = 0
    with pytest.raises(ValueError, match='Changed truth'):
        summ.matched_targets((rows, counts, {}))
