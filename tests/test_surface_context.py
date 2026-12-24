"""End-to-end proxy checks with independent, moving earlier observations."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch


probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                            'tools/eval/probe_history_surface.py')))
ray, bench = probe.ray, probe.bench


def test_corruptions_change_only_the_requested_distributions():
    p = torch.zeros(1, 88, 5, 5)
    p[:, 4], p[:, -1] = .6, .4
    q = torch.zeros(1, 17, 5, 5)
    q[:, 7] = 1.
    shifted, semantic = bench.corrupt(p, q, 'depth')
    assert semantic is q and torch.equal(shifted[:, 5], p[:, 4])
    torch.testing.assert_close(shifted.sum(1), p.sum(1))
    for condition, amount in [('weak', .25), ('missing', 0.)]:
        fixed, corrupt = bench.corrupt(p, q, condition)
        assert fixed is p and (corrupt[:, 7] == amount).all()
        torch.testing.assert_close(corrupt.sum(1), q.sum(1))
    assert (q[:, 7] == 1).all()


def test_one_group_keeps_the_measurement_and_the_other_sees_neighbours():
    hit = torch.zeros(1, 17, 5, 5)
    hit[0, 7, 2, 2] = 1.
    hit.requires_grad_()
    sides = torch.randn_like(hit, requires_grad=True)
    pair = ray.surface_context(hit, sides)
    a, b = pair.chunk(2, 1)
    torch.testing.assert_close(a, ray.class_surface(hit))
    raw = ray.surface_context(hit, None)[:, 17:]
    torch.testing.assert_close(b, raw - 2*sides)
    assert a[0, 7, 2, 1] == 0 and raw[0, 7, 2, 1] > 0 and raw[0, 7, 0, 0] == 0
    pair.square().mean().backward()
    assert torch.isfinite(hit.grad).all() and torch.isfinite(sides.grad).all()


def test_prior_history_is_conditional_on_current_evidence():
    now = torch.zeros(2, 17, 6, 6)
    now[0, 4, 2, 2] = .9
    old = torch.zeros_like(now)
    old[:, 7, 2, 3] = 1.
    old.requires_grad_()
    a, b = ray.history_surface(now, old).chunk(2, 1)
    assert torch.equal(a, ray.class_surface(now))
    assert b[0, 7, 2, 2] > 0 and b[0, 7, 2, 3] == 0 and not b[1].any()
    b.sum().backward()
    assert old.grad[0].abs().sum() and torch.isfinite(old.grad).all()
    sides = torch.rand_like(now)
    torch.testing.assert_close(ray.history_surface(now, old.detach()*0, sides),
                               bench.read('balanced', now, sides))


def test_temporal_inputs_have_identical_targets_and_no_future_access(monkeypatch):
    ids = range(182000, 182002)
    original = bench.dataset(ids, 'balanced', 'clean')
    direct = probe.dataset(ids, 'current', 'clean')
    torch.testing.assert_close(original.features, direct.features)
    for mode in probe.MODES:
        other = probe.dataset(ids, mode, 'clean')
        assert torch.equal(direct.target, other.target) and torch.equal(direct.col, other.col)
        assert torch.isfinite(other.features).all()
        if mode != 'current':
            assert not torch.equal(other.features, direct.features)
    # Past inference must be independent of current labels and test-only examples.
    seed = ids.start
    past = probe.previous(seed, 'clean')
    def forbidden(*args, **kwargs):
        raise AssertionError('Past input unexpectedly accessed evaluation labels')
    monkeypatch.setattr(probe.study, 'volume_targets', forbidden)
    monkeypatch.setattr(probe.sim, 'scene', forbidden)
    assert torch.equal(probe.previous(seed, 'missing'), past)
    assert not torch.equal(probe.previous(seed, 'persistent'), past)
    assert not torch.equal(probe.previous(seed, 'stale'), past)


def test_pair_counts_compare_same_people_and_count_false_positives_in_air():
    a = np.array([[[2, 1], [4, 2]]])
    b = a.copy()
    b[..., 1] = 0
    assert bench.paired_rate(a, b, draws=32)['delta'] == -50
    with pytest.raises(ValueError, match='support'):
        bench.paired_rate(a, b*2)
    hist = np.eye(18, dtype=int)[None, None]
    hist[0, 0, 17, 7] = 5
    hist[0, 0, 4, 7] = 2
    assert bench.false_people(hist).tolist() == [[[1, 7]]]


def test_recovery_changes_identity_without_creating_geometry_or_crossing_batches():
    now = torch.zeros(2, 17, 3, 5)
    now[:, 4, 1, 2] = .5
    now[1, 7, 0, 0] = 1.
    old = torch.zeros_like(now)
    old[:, 7, 1, 2:4] = .75
    a = ray.recover_prior(now, old)
    torch.testing.assert_close(a.sum(1), now.sum(1))
    assert not a[:, :, 1, 3].any()
    assert a[0, 7, 1, 2] == .375 and a[0, 4, 1, 2] == .125
    # A stronger witness to the old class elsewhere suppresses the entire transfer.
    torch.testing.assert_close(a[1], now[1])
    torch.testing.assert_close(ray.recover_prior(now, now), now)
    torch.testing.assert_close(ray.recover_prior(now, old*0), now)
    assert ray.recover_prior(now, old, preserve_mass=False)[0, 7, 1, 3] > 0
    assert ray.recover_prior(now, old, limit_drop=False)[1, 7, 1, 2] > 0
    with pytest.raises(ValueError, match='aligned'):
        ray.recover_prior(now, old[:1])


def test_recovery_interventions_are_eval_only_and_damage_is_local():
    rec = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                              'tools/eval/probe_prior_recovery.py')))
    p, q = torch.ones(1, 3, 4, 6)/3, torch.ones(1, 17, 4, 6)/17
    _, partial = rec.inputs(p, q, 'partial')
    torch.testing.assert_close(q[..., 3:], partial[..., 3:])
    assert not partial[:, 7, :, :3].any()
    assert torch.equal(rec.inputs(p, q, 'wrong')[1], rec.inputs(p, q, 'missing')[1])
    data = [rec.dataset(range(181000, 181002), mode, 'clean', training=True) for mode in rec.MODES]
    for other in data[1:]:
        torch.testing.assert_close(data[0].features, other.features)
        assert torch.equal(data[0].target, other.target)


def test_remove_one_keeps_other_people_and_conserves_the_image_histogram_mass():
    one = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                              'tools/eval/probe_one_person.py')))
    q = torch.zeros(1, 17, 3, 4)
    q[:, 7] = 1.
    removed = torch.zeros_like(q[:, :1])
    removed[:, :, 1, 1] = .75
    for other in (0., .25):
        q[:, 4] = other
        q[:, 7] = 1. - other
        out = one.remove_one(q, removed)
        torch.testing.assert_close(out.sum(1), q.sum(1))
        torch.testing.assert_close(out[:, 7:8], q[:, 7:8] - removed)
        assert torch.equal(out[:, :, 0], q[:, :, 0])
    with pytest.raises(ValueError, match='observed'):
        one.remove_one(q, 2*removed)


def test_local_transfer_keeps_mass_but_shared_gain_can_change_a_distant_hit():
    one = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                              'tools/eval/probe_one_person.py')))
    x = torch.zeros(1, 17, 8, 8)
    x[:, 7, 0, 0] = 1.
    x[:, 4, 0, 2:4] = .8
    old = torch.zeros_like(x)
    old[:, 7, 0, 2:4] = 1.
    y = ray.recover_prior(x, old, local=True)
    assert y[0, 7, 0, 2] == 0 and y[0, 7, 0, 3] == .8
    torch.testing.assert_close(x.sum(1), y.sum(1))
    torch.testing.assert_close(ray.recover_prior(x, old), x)
    sides = torch.zeros_like(x)
    a, b, c = [one.surface(x, old, sides, v) for v in ('base', 'local', 'fixed_gain')]
    assert b[0, 7, 0, 0] < a[0, 7, 0, 0] and c[0, 7, 0, 3] > 0
    torch.testing.assert_close(a[..., :3], c[..., :3])
    by_source = one.surface(x, old, sides, 'source_gain')
    torch.testing.assert_close(by_source[..., :3], a[..., :3])
    torch.testing.assert_close(by_source[0, 7, 0, 3], .8 * ray.class_surface(old)[0, 7, 0, 3])
    assert by_source[0, 7, 0, 3] < c[0, 7, 0, 3]
    torch.testing.assert_close(one.surface(x, x, sides, 'source_gain'), a)
