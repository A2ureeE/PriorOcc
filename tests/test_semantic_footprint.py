from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
bench = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/bench_ray_budget.py')))
study = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/probe_semantic_footprint.py')))
foot, ray = study.foot, study.r
GRID = dict(x=[0., 8., 1.], y=[0., 6., 1.], z=[-1., 2., 3.])


@pytest.mark.parametrize('triangle', [False, True])
def test_interior_stencil_keeps_mass_and_first_moment(triangle):
    torch.manual_seed(24)
    d = torch.rand(2, 12, 4, 5).softmax(1)
    q = torch.rand(2, 17, 4, 5).softmax(1)
    a, _ = ray.directional_split(d, q)
    points = torch.rand(*d.shape, 3)*4+.55
    points[..., 2] = 0.
    sides = ray.surface_sides(d)
    f = foot.footprint(points, d, a, sides, GRID, bins=12, triangle=triangle)
    assert (f.index >= 0).all() and f.depth.min() >= 0
    assert f.depth.size(1) == (36 if triangle else 48)

    def sum_sites(z):
        return z.unflatten(1, (-1, 12)).sum(1)

    torch.testing.assert_close(sum_sites(f.depth), d)
    torch.testing.assert_close(sum_sites(f.ordered), d*a.rank)
    torch.testing.assert_close(sum_sites(f.sides), sides)
    for i, u in enumerate((f.index % 8, f.index//8)):
        torch.testing.assert_close(sum_sites(f.depth*(u+.5)), d*points[..., i])


def test_triangle_budget_and_boundary_clipping():
    d = torch.zeros(1, 88, 1, 1)
    d[0, 3] = 1.
    q = torch.full((1, 17, 1, 1), 1./17)
    a, _ = ray.directional_split(d, q)
    points = torch.zeros(*d.shape, 3)
    points[..., 1] = 2.5
    f = foot.footprint(points, d, a, ray.surface_sides(d), GRID, triangle=True)
    assert f.index.shape == (1, 87, 1, 1)
    assert f.depth[f.index >= 0].sum() == .5  # no renormalization at the image boundary
    points[..., 2] = 2.
    f = foot.footprint(points, d, a, ray.surface_sides(d), GRID, triangle=True)
    assert (f.index == -1).all()
    with pytest.raises(ValueError):
        foot.footprint(points, d, a, ray.surface_sides(d), GRID, bins=89)


def test_peak_priority_matches_all_conditionals():
    torch.manual_seed(41)
    d = torch.randn(2, 12, 4, 3).softmax(1)
    q = torch.randn(2, 17, 4, 3).softmax(1)
    a, _ = ray.directional_split(d, q)
    sides = ray.surface_sides(d)
    score = foot.priority(d, a, sides, 'conditional')
    expected = (d[:, :, None]*(1+a.rank[:, :, None]*a.tilt[:, None])).amax(2)
    torch.testing.assert_close(score, expected+.25*sides.abs())
    with pytest.raises(ValueError):
        foot.priority(d, a, sides, 'unknown')


@pytest.mark.parametrize('policy', ['conditional', 'mass'])
@pytest.mark.parametrize('passage', ['signed', None])
def test_joint_pool_and_gradients_match_unsorted_reference(policy, passage):
    vt = bench.cpu_view()
    vt.footprint, vt.grid_config = policy, GRID
    torch.manual_seed(9827)
    b, n, k, h, w = 2, 3, 18, 4, 4
    p = torch.randn(b*n, k, h, w, requires_grad=True)
    q = torch.randn(b*n, 17, h, w, requires_grad=True)
    x = torch.randn(b*n, 5, h, w, requires_grad=True)
    d, prior = p.softmax(1), q.softmax(1)
    a, _ = ray.directional_split(d, prior)
    feat = torch.cat((x, prior), 1)
    xyz = torch.rand(*d.shape, 3)*torch.tensor([8., 6., 4.])-torch.tensor([0., 0., 1.])
    args = (xyz.unflatten(0, (b, n)), d.unflatten(0, (b, n)), feat.unflatten(0, (b, n)), a, passage)
    actual = vt.voxel_pooling_v2(*args)
    f = foot.footprint(xyz, d, a, ray.surface_sides(d), GRID, policy, triangle=True)
    ref = []
    for start in range(0, b*n, n):
        sl = slice(start, start+n)
        addr = f.index[sl].flatten()
        valid = addr >= 0

        def reduce(values, weights):
            payload = (weights[sl, :, None]*values[sl, None]).permute(0, 1, 3, 4, 2)
            payload = payload.reshape(len(addr), -1)[valid]
            out = payload.new_zeros(48, payload.size(1)).index_add(0, addr[valid], payload)
            return out.T.reshape(1, -1, 6, 8)

        ctx = reduce(x, f.depth)
        hits = reduce(prior, f.depth)+reduce(prior*a.tilt, f.ordered)
        pieces = [ctx, hits.clamp_min(0)]
        if passage:
            pieces.append(ray.passage_code(reduce(prior, f.sides)))
        ref.append(torch.cat(pieces, 1))
    ref = torch.cat(ref)
    torch.testing.assert_close(actual, ref, atol=3e-6, rtol=1e-5)
    v = torch.randn_like(ref)
    gradients = [torch.autograd.grad((t*v).sum(), (p, q, x), retain_graph=True) for t in (actual, ref)]
    for left, right in zip(*gradients):
        assert torch.isfinite(left).all() and left.abs().sum() > 0
        torch.testing.assert_close(left, right, atol=3e-5, rtol=1e-4)
    empty = vt.voxel_pooling_v2(args[0]+100, *args[1:])
    assert empty.shape == actual.shape and not empty.any()


def test_production_projection_matches_simulator():
    vt = bench.cpu_view()
    vt.footprint, vt.grid_config = 'conditional', study.s.GRID
    points, context = study.s.frustum()
    scene = study.s.sim.scene(380211)
    d, q, shift = study.s.perturb(scene.p[None], scene.q[None], 380211)
    points = points + torch.nn.functional.pad(shift, (0, 1))
    a, offsets = ray.directional_split(d, q)
    xyz = ray.place_within_cell(points, offsets)
    x = torch.cat((context, q), 1)
    output = vt.voxel_pooling_v2(xyz, d[:, None], x[:, None], a, 'signed')
    ctx, col, side = output.split([2, 17, 17], 1)
    hit = ray.class_surface(col/col.sum(1, True).clamp_min(1.))
    data, column = study.lift(points, d, q, context, a, offsets, 'tri')
    torch.testing.assert_close(col, column, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(torch.cat((ctx, hit+side, hit-side), 1), data, atol=2e-5, rtol=1e-5)


def test_trim_bounds_conditional_evidence_and_preserves_training():
    torch.manual_seed(113)
    d = (4*torch.randn(2, 88, 4, 5)).softmax(1)
    q = torch.randn(2, 17, 4, 5).softmax(1)
    a, _ = ray.directional_split(d, q)
    points = torch.rand(*d.shape, 3)+.8
    f = foot.footprint(points, d, a, ray.surface_sides(d), GRID, triangle=True)
    drop = ~foot.keep_sites(f, a, .1)
    assert drop.any()
    lost = (f.depth[:, :, None]+f.ordered[:, :, None]*a.tilt[:, None])*drop[:, :, None]
    assert lost.sum(1).amax() <= .100001
    assert (f.sides.abs()*drop).sum(1).amax() <= .400001
    vt = bench.cpu_view()
    vt.footprint, vt.grid_config = 'conditional', GRID
    args = (points[None], d[None], q[None], a, 'signed')
    full = vt.voxel_pooling_v2(*args)
    vt.footprint, vt.training = 'trim', True
    torch.testing.assert_close(full, vt.voxel_pooling_v2(*args))
    vt.training = False
    trimmed = vt.voxel_pooling_v2(*args)
    assert torch.isfinite(trimmed).all() and not torch.equal(full, trimmed)
    with pytest.raises(ValueError):
        foot.keep_sites(f, a, 1.1)


def test_ground_odds_preserve_mass_and_match_the_measured_intervention():
    study = SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/probe_footprint_context.py')))
    torch.manual_seed(340)
    pair = torch.rand(3, 2, 8, 6, requires_grad=True)
    lift = study.probe.lift
    z = lift.sharpen_ground(pair)
    torch.testing.assert_close(z.sum(1), pair.sum(1))
    torch.testing.assert_close(z.flip(1), lift.sharpen_ground(pair.flip(1)))
    assert not lift.sharpen_ground(torch.zeros_like(pair)).any()
    z[:, 0].sum().backward()
    assert torch.isfinite(pair.grad).all() and pair.grad.abs().sum() > 0
    p, layout, seed = study.probe.p, study.probe.g.bend, 381024
    scene = p.sim.scene(seed, layout=layout)
    d, q = scene.p[None], scene.q[None]
    stride = p.speed(seed)
    depths, raw = p.sequence(seed, layout, d, q, stride)
    weights = raw.square()/torch.nn.functional.avg_pool2d(
        raw, 3, 1, 1, count_include_pad=False).clamp_min(.005)
    values = weights*raw.sum(1, True)/weights.sum(1, True).clamp_min(1e-8)
    geometry, poses, grid = study.suite.study.stress.calibration(seed, stride)
    expected = lift.ground_maps(list(zip(values.split(1), depths.split(1))), geometry,
                                poses, (256, 704), grid, (study.s.NY, study.s.NX), 'absolute')
    torch.testing.assert_close(study.ground(seed, d, q, layout, 'sharp'), expected)
