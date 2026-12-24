"""Class budgets, shared ranking and fixed-weight projection controls."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
bench = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/bench_ray_budget.py')))
probe = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/probe_ray_budget.py')))
ray = bench.ray


def test_weak_depth_bins_carry_signed_surface_information():
    p = torch.zeros(1, 32, 1, 1)
    p[:, 16] = 1.
    q = torch.ones(1, 17, 1, 1)/17
    a = ray.local_split(p, q)
    side = ray.surface_sides(p)
    keep = ray.ray_support(p, a, side)
    assert torch.where(keep.flatten())[0].tolist() == list(range(12, 21))
    assert torch.equal(ray.ray_support(p, a), p.bool())
    assert ray.ray_support(torch.ones_like(p)/32, a).all()


def test_class_support_veto_preserves_minority_and_signals_before_grid_clipping():
    p = torch.full((1, 88, 1, 1), .08/87)
    p[:, 0] = .92
    # A minority class is entirely in low-depth-probability bins.
    pref = torch.tensor([1., -.08/.92]).view(1, 2, 1, 1)
    rank = torch.full_like(p, .92/.08)
    rank[:, 0] = -1.
    a = ray.Assignment(rank, pref)
    assert ray.ray_support(p, a, mode='joint').sum() == 1
    assert ray.ray_support(p, a).all()
    valid = torch.ones_like(p, dtype=torch.bool)
    assert probe.select(p, a, valid, torch.zeros_like(p), 'scalar').sum() == 1
    with pytest.raises(ValueError):
        ray.ray_support(p, a, mode='bad')


@pytest.mark.parametrize('side', [False, True])
def test_mask_bounds_against_explicit_joint_and_matched_budget(side):
    gen = torch.Generator().manual_seed(319)
    p = (5*torch.randn(3, 88, 4, 7, generator=gen)).softmax(1)
    q = torch.randn(3, 17, 4, 7, generator=gen).softmax(1)
    a = ray.local_split(p, q)
    s = ray.surface_sides(p) if side else None
    full = p[:, :, None]*q[:, None]*(1+a.rank[:, :, None]*a.tilt[:, None])
    mask = ray.ray_support(p, a, s)
    assert not mask.all()
    assert ((full*mask[:, :, None]).sum(1) >= .9*full.sum(1)-1e-6).all()
    if side:
        assert ((s.abs()*mask).sum(1) >= .9*s.abs().sum(1)-1e-6).all()
    valid = torch.rand(p.shape, generator=gen) > .25
    matched = probe.select(p, a, valid, s, 'matched')
    assert torch.equal(matched.sum(1), (mask & valid).sum(1))
    assert not (matched & ~valid).any()


@pytest.mark.parametrize('side', [None, 'signed'])
def test_cpu_view_mask_is_shared_by_all_terms_and_does_not_renormalize(side):
    vt = bench.cpu_view()
    gen = torch.Generator().manual_seed(4487)
    p = torch.full((2, 88, 2, 3), .02/87)
    p[:, 23] = .98
    q = torch.randn(2, 17, 2, 3, generator=gen).softmax(1)
    a = ray.local_split(p, q)
    features = torch.cat((torch.randn(2, 4, 2, 3, generator=gen), q), 1)
    xyz = torch.rand(2, 1, 88, 2, 3, 3, generator=gen)
    xyz[..., :2] *= 10.
    args = (p[:, None], features[:, None], a, side)
    mask = ray.ray_support(p, a, ray.surface_sides(p) if side else None)
    vt.ray_selection = 'bounded'
    actual = vt.voxel_pooling_v2(xyz, *args)
    vt.training = True
    with pytest.raises(ValueError):
        vt.voxel_pooling_v2(xyz, *args)
    vt.training = False
    vt.ray_selection = None
    out_of_grid = xyz.masked_fill(~mask[:, None, ..., None], -500.)
    torch.testing.assert_close(actual, vt.voxel_pooling_v2(out_of_grid, *args))
    assert not torch.equal(actual, vt.voxel_pooling_v2(xyz, *args))


@pytest.mark.parametrize('centered', [True, False])
def test_compact_ranks_preserve_batches_ties_clipping_and_empty_views(centered):
    vt = bench.cpu_view()
    vt.center_bins = centered
    gen = torch.Generator().manual_seed(594)
    for batches in (1, 2):
        points = torch.randn(batches, 3, 19, 4, 8, 3, generator=gen)
        points[..., :2] *= 38.
        points[:, :, :3] = 0
        for coor in (points, torch.full_like(points, -1000)):
            vt.ray_selection = None
            reference = vt.voxel_pooling_prepare_v2(coor)
            vt.ray_selection = 'compact'
            result = vt.voxel_pooling_prepare_v2(coor)
            for before, after in zip(reference, result):
                if before is None:
                    assert after is None
                else:
                    assert torch.equal(before, after)
                    assert after.dtype == torch.int32 and after.is_contiguous()


@torch.no_grad()
@pytest.mark.parametrize('passage', ['signed', None])
def test_compact_changes_no_values_or_inputs_in_inference(passage):
    vt = bench.cpu_view()
    vt.grid_size = torch.tensor([16., 16., 1.])
    vt.grid_lower_bound = torch.tensor([-3.2, -3.2, -1.])
    gen = torch.Generator().manual_seed(217)
    xyz = torch.randn(2, 3, 10, 3, 4, 3, generator=gen)
    p = torch.randn(6, 10, 3, 4, generator=gen).softmax(1)
    q = torch.randn(6, 17, 3, 4, generator=gen).softmax(1)
    a = ray.local_split(p, q)
    features = torch.cat([q, q], 1).reshape(2, 3, 34, 3, 4)
    args = (xyz, p.reshape(2, 3, 10, 3, 4), features, a, passage)
    vt.ray_selection = None
    original = vt.voxel_pooling_v2(*args)
    vt.ray_selection = 'compact'
    assert torch.equal(original, vt.voxel_pooling_v2(*args))
    vt.ray_selection = None
    assert torch.equal(original, vt.voxel_pooling_v2(*args))


def test_paired_pool_reports_all_horizons_label_equality_and_throughput():
    compare = runpy.run_path(str(ROOT/'tools/eval/check_4d.py'))['paired_pool']
    row = dict(config='b', checkpoint='ckpt', samples=30, anchors='x', params=7,
               current_only=False, forecast_history=True, dataset_size=80,
               timed_samples=20, warmup=10, horizons_sec=[.5, 1., 1.5, 2.],
               gpu='device', torch_version='cpu', prediction_digest='original',
               pool_policy='dense', p50_ms=10., p95_ms=12., peak_mib=81.,
               scores=[[10.]*17 for _ in range(5)])
    trial = dict(row, pool_policy='compact', p50_ms=9.)
    result = compare(row, trial)
    assert result['identical_labels'] and not result['full']
    assert result['p50_ms']['change_pct'] == pytest.approx(-10)
    trial.update(scores=[v.copy() for v in row['scores']])
    trial['scores'][2][11] = 8.
    with pytest.raises(ValueError, match='Identical'):
        compare(row, trial)
    trial.update(pool_policy='joint', prediction_digest='different')
    at_one = compare(row, trial)['horizons'][2]
    assert at_one['seconds'] == 1 and at_one['dropped'] == [11]
    assert at_one['miou_delta'] == pytest.approx(-2/17)
    for field in ('samples', 'anchors', 'checkpoint', 'gpu', 'warmup'):
        with pytest.raises(ValueError, match='protocol'):
            compare(row, dict(trial, **{field: None}))
    with pytest.raises(ValueError, match='profile'):
        compare(row, dict(trial, p95_ms=None))
