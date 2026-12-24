"""Semantic recovery, ground-only inference and ground policy controls."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
probe = SimpleNamespace(**runpy.run_path(str(ROOT / 'tools/eval/probe_ground_context.py')))
identity = SimpleNamespace(**runpy.run_path(str(ROOT / 'tools/eval/probe_identity.py')))
ray = probe.r


def test_recovery_changes_composition_not_positive_support():
    x = torch.rand((2, 7, 11, 17), generator=torch.Generator().manual_seed(25))
    x[0].zero_()
    y = identity.distribute(x, 'anonymous')
    assert torch.isfinite(y).all() and (y >= 0).all() and not torch.equal(x, y)
    torch.testing.assert_close(y.sum(-1), x.sum(-1))
    torch.testing.assert_close(y.sum((1, 2)), x.sum((1, 2)))
    c = torch.rand(2, 7, 11, 2)
    side = torch.rand_like(x)
    gain = torch.ones(2, 1, 1, 17)
    sparse = c, x, side, gain
    dense = c, torch.rand_like(x), side, gain
    for mode in ('restore', 'anonymous', 'displaced'):
        z = identity.intervene(dense, sparse, mode).view(2, 7, 11, 36)
        a, b = z[..., 2:19], z[..., 19:]
        torch.testing.assert_close(z[..., :2], c)
        torch.testing.assert_close((a-b)/2, side)
        restored = (a+b)/2
        torch.testing.assert_close(restored[..., [11, 13]], x[..., [11, 13]])
        assert restored.min() >= -1e-6


def test_ground_context_is_separable_and_follows_ego_forward():
    p = torch.rand(2, 2, 23, 35)
    raw = F.avg_pool2d(p, (7, 21), 1, (3, 10), divisor_override=1)
    odds = ray.ground_context(p, 'along')
    torch.testing.assert_close(odds, raw[:, 0].log1p()-raw[:, 1].log1p())
    torch.testing.assert_close(odds, ray.ground_context(p.transpose(-1, -2), 'along', False).transpose(-1, -2))
    torch.testing.assert_close(odds, -ray.ground_context(p, 'reverse'))
    torch.testing.assert_close(odds, ray.ground_context(p, 'across', False))
    assert not ray.ground_odds(torch.zeros_like(p)).any()
    assert not ray.ground_odds(p[:, :1].expand_as(p)).any()
    for w in (0, 2, -3):
        with pytest.raises(ValueError):
            ray.ground_odds(p, w)


def test_decisions_move_with_static_grid_and_never_create_occupancy():
    logits = torch.zeros(1, 5, 3, 3, 18)
    logits[..., 13] = 1.
    logits[..., 1, 7] = 2.
    logits[..., 2, 17] = 2.
    before = logits.clone()
    labels = logits.argmax(-1).to(torch.uint8)
    odds = torch.zeros(1, 3, 5)
    odds[0, 1, 3] = 3.
    odds[0, 1, 4] = 10.
    now = ray.compare_ground(logits, labels, odds)
    assert now.dtype == torch.uint8 and now[0, 3, 1, 0] == 11
    assert torch.equal(now[..., 1:], labels[..., 1:])
    grid = F.affine_grid(torch.eye(2, 3)[None], (1, 1, 3, 5), align_corners=False)
    grid[..., 0] += 2/5
    grid[0, 1, 4, 0] = 1.01
    future = ray.compare_ground(logits, labels, odds, grid)
    assert future[0, :, 1, 0].tolist() == [13, 13, 11, 11, 13]
    assert torch.equal(future[..., 1:], labels[..., 1:])
    assert torch.equal(logits, before)
    assert torch.equal(ray.compare_ground(logits, labels, odds*0), labels)
    with pytest.raises(ValueError):
        ray.compare_ground(logits, labels, odds.transpose(1, 2))


def test_calibration_rank_sweep_matches_voxel_decisions_and_protects_subgroups():
    cal = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/probe_ground_calibration.py')))
    # Two road groups, four sidewalk groups and an originally mislabelled car.
    margin = torch.tensor([.5, -.5, -1., -.25, .25, 0., .75])
    truth = torch.tensor([11, 11, 13, 13, 13, 13, 4])
    original = torch.where(margin < 0, 13, 11)
    sample = SimpleNamespace(fixed=torch.zeros(18, 18, dtype=torch.long),
                             margin=margin, original=original, truth=truth,
                             subgroup=torch.tensor([0, 1, 2, 3, 4, 5, -1]),
                             fields={'along': torch.tensor([0., 1., 0., 0., -1., -.5, -1.])})
    for k in (0., .5, 1., 2.):
        biases = torch.tensor([-1., -.5, 0., .25, .5, 1.])
        h, ok = cal.sweep(sample, 'along', k, biases)
        for i, b in enumerate(biases):
            new = ray.ground_labels(original, margin+k*sample.fields['along'], b)
            assert bool(ok[i]) == bool(((original != truth) | (new == truth)).all())
            direct = torch.bincount(truth*18 + new, minlength=324)
            assert torch.equal(torch.from_numpy(h[i]).flatten(), direct)
    _, (k, b) = cal.choose([sample], 'along')
    assert cal.sweep(sample, 'along', k, torch.tensor([b]))[1][0]


def test_real_ground_report_rejects_mismatched_labels_and_profiles():
    compare = runpy.run_path(str(ROOT/'tools/eval/check_4d.py'))['paired_ground']
    base = dict(config='balanced', checkpoint='ckpt', samples=30, anchors='x', params=7,
                current_only=False, forecast_history=True, dataset_size=80,
                timed_samples=20, warmup=10, horizons_sec=[.5, 1., 1.5, 2.],
                gpu='gpu', torch_version='test', prediction_digest='original',
                ground_policy='base', protected_digest='same', p50_ms=10., p95_ms=12.,
                peak_mib=81., scores=[[10.]*17 for _ in range(5)])
    trial = dict(base, ground_policy='along', prediction_digest='changed',
                 scores=[v.copy() for v in base['scores']])
    trial['scores'][4][11] = 12.
    result = compare(base, trial)
    assert result['horizons'][4]['road_delta'] == 2.
    assert result['identical_outside_ground'] and not result['identical_labels']
    for name in ('gpu', 'protected_digest', 'anchors', 'ground_policy', 'checkpoint'):
        with pytest.raises(ValueError):
            compare(base, dict(trial, **{name: 'mismatch'}))
    trial['scores'][1][7] = 11.
    with pytest.raises(ValueError, match='protected class'):
        compare(base, trial)
