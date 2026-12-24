"""The CPU proxy and the calibrated projection use the same two-channel estimator."""
import importlib
from pathlib import Path
import runpy
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
package = types.ModuleType('_ground_lift_tests')
package.__path__ = [str(ROOT/'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[package.__name__] = package
lift = importlib.import_module('_ground_lift_tests.ground_lift')
stress = types.SimpleNamespace(**runpy.run_path(str(ROOT/'tools/eval/stress_ground_lift.py')))
probe = stress.probe


@pytest.mark.parametrize('axis', ['both', 'vertical', 'horizontal'])
def test_local_odds_preserves_ground_and_class_symmetry(axis):
    pair = torch.rand(2, 2, 5, 6)*.5
    pair[..., :2] = 0.
    ratio = lift.local_odds(pair, axis)
    torch.testing.assert_close(pair.sum(1), ratio.sum(1))
    torch.testing.assert_close(ratio.flip(1), lift.local_odds(pair.flip(1), axis))
    assert (ratio >= 0).all() and torch.isfinite(ratio).all()
    # The information lost on homogeneous regions is an explicit control.
    flat = torch.tensor([.9, .1]).reshape(1, 2, 1, 1).expand_as(pair)
    torch.testing.assert_close(lift.local_odds(flat, axis), flat.new_full(flat.shape, .5))


def test_depth_selects_the_camera_sentinel_and_zero_abstain():
    pair = torch.tensor([[.8, .1], [.2, .6]]).view(2, 2, 1, 1)
    idx = torch.tensor([[0, 0, 0, 0, 1]]*2)
    w = torch.tensor([[1., 0., .3, 0., 1.], [0., 1., .6, 0., 1.]])
    pred = lift.project(pair, idx, w)
    mass = pair.flatten(1).T@w
    mass[:, -1] = 0
    torch.testing.assert_close(pred, mass/(mass.sum(0)+.1))
    assert pred[0, 0] > pred[1, 0] and pred[0, 1] < pred[1, 1]
    with pytest.raises(ValueError):
        lift.project(pair, idx, w, steps=1)


def test_camera_rig_depth_key_pose_batch_and_bda():
    # Two scenes, three timestamps, two cameras. Only camera 0 at t0 and
    # camera 1 at t-1 support the sites. Opposite BDA in the second scene.
    pose = torch.eye(4).repeat(2, 3, 1, 1, 1)
    pose[:, 1, 0, 1, 3] = -1.
    sensor = torch.eye(4).repeat(2, 2, 1, 1)
    sensor[:, :, :3, :3] = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    bda = torch.eye(3).repeat(2, 1, 1)
    bda[1, 0, 0] = -1.
    rot = torch.eye(3).repeat(2, 2, 1, 1)
    k = rot.clone()
    k[..., :2, 2] = 1.
    geometry = [[sensor, None, k, rot, torch.zeros(2, 2, 3), bda]]*3
    grid = dict(x=[-4., 4., 4.], y=[1.5, 2.5, 1.], depth=[1.5, 3.5, 1.])
    observations = []
    for t in range(3):
        pair = torch.full((4, 2, 3, 3), .5)
        depth = torch.full_like(pair, .5)
        if t < 2:
            depth[t::2, t] = .75
            depth[t::2, 1-t] = .25
            pair[t::2, 0] = torch.tensor([.8, .5, .2]) if t == 0 else .6
            pair[t::2, 1] = 1.-pair[t::2, 0]
        observations.append((pair.requires_grad_(), depth.requires_grad_()))
    args = (observations, geometry, pose, (3, 3), grid, (1, 2))
    field = lift.ground_maps(*args, 'absolute')
    expected = torch.tensor([[[1.4, .8]], [[.6, 1.2]]])/2.3
    torch.testing.assert_close(field, torch.stack((expected, expected.flip(-1))))
    relative = lift.ground_maps(*args, 'relative')
    torch.testing.assert_close(relative.sum(1), field.sum(1))
    relative[0, 0].sum().backward()
    for pair, depth in observations[:2]:
        for x in (pair, depth):
            assert torch.isfinite(x.grad).all() and x.grad[:2].abs().sum() > 0
            assert x.grad[2:].abs().sum() == 0
    with pytest.raises(ValueError):
        lift.ground_maps(*args[:-1], (2, 1), 'relative')


def test_projection_only_replaces_two_hit_channels_without_mutating_input():
    modes = ('base', 'relative', 'absolute', 'dual', 'partial', 'cross')
    ids = [probe.TEST.start]
    data, maps = probe.dataset(ids, 'bend', modes)
    original = probe.m.dataset(ids, 'bend', 'baseline')
    for key in ('features', 'col', 'target'):
        torch.testing.assert_close(getattr(data, key), getattr(original, key))
    fields = {k: probe.feature(data, maps, k).features for k in modes}
    loc = [13, 15, 30, 32]
    protected = [i for i in range(36) if i not in loc]
    for x in fields.values():
        torch.testing.assert_close(x[:, protected], original.features[:, protected])
    for mode in ('base', 'absolute', 'relative'):
        x = fields[mode]
        side = x[:, loc[:2]]-x[:, loc[2:]]
        torch.testing.assert_close(side, data.features[:, loc[:2]]-data.features[:, loc[2:]])
    torch.testing.assert_close(fields['dual'][:, :19], fields['absolute'][:, :19])
    torch.testing.assert_close(fields['partial'][:, :19], fields['base'][:, :19])
    torch.testing.assert_close(fields['dual'][:, 19:], fields['relative'][:, 19:])
    torch.testing.assert_close(data.features, original.features)


def test_confusion_is_conservative_and_identical_for_history():
    q = torch.rand(4, 17, 5, 6).softmax(1)
    for transform in (stress.confusion(-.2), stress.confusion(.2), stress.blurred):
        out = transform(q)
        torch.testing.assert_close(out.sum(1), q.sum(1))
        torch.testing.assert_close(out[:, 11:14:2], transform(q[:, 11:14:2]))


def test_homography_matches_full_geometry_with_calibration_and_augmentation():
    cam = importlib.import_module('_ground_lift_tests.ground_history')
    rng = torch.Generator().manual_seed(9421)
    points = torch.rand(2, 1100, generator=rng)*torch.tensor([[30.], [50.]])
    points -= torch.tensor([[15.], [7.]])
    xy1 = torch.cat((points, torch.ones(1, points.size(1))))
    inv = torch.tensor([[.88, -.26, 0.], [.26, .88, 0.], [0., 0., 1.]])
    sensor = torch.eye(4).repeat(2, 1, 1)
    sensor[:, :3, :3] = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    sensor[:, :3, 3] = torch.tensor([[.5, 0., 1.6], [-1., -3., 1.7]])
    k = torch.tensor([[580., 0., 319.5], [0., 562., 83.3], [0., 0., 1.]]).repeat(2, 1, 1)
    rot = torch.eye(3).repeat(2, 1, 1)
    rot[1, :2, :2] = torch.tensor([[-.85, .12], [.12, .85]])
    trans = torch.tensor([[3., -12., 0.], [638., -5., 0.]])
    args = sensor, k, rot, trans, (256, 704), (1., 45.)
    rays, index = lift.plane_queries(xy1, inv, *args, (16, 44))
    expected = cam.camera_rays((inv[:, :2]@points).T, *args)
    valid = (expected.abs() < 1).all(-1)
    assert valid.any() and (~valid).any()
    torch.testing.assert_close(rays[valid], expected[valid], atol=1.e-6, rtol=1.e-5)
    reference = cam.cell_indices(expected[..., :2], (16, 44)).masked_fill(~valid, 16*44)
    assert torch.equal(index, reference)


def test_nominal_rig_and_analytic_simulator_agree_for_the_same_height():
    seed = probe.TEST.start
    item = probe.p.sim.scene(seed, layout=probe.g.bend)
    d, q, _ = probe.s.perturb(item.p[None], item.q[None], seed)
    depth = .9*d+.05*d.mean((-2, -1), keepdim=True)+.05/probe.p.sim.D
    prior = .95*q+.05/17
    args = (seed, depth, prior, probe.g.bend, ('relative',))
    result = stress.rig(*args, None, 0.)
    expected = probe.observe(*args, offset=1.6-probe.p.a.height(depth, prior))
    # Reordered fp32 camera operations can move the interpolated mass by a
    # few ulps, then depth_support scales it by 88 close to its threshold.
    torch.testing.assert_close(result, expected, atol=1.e-4, rtol=1.e-4)
    assert (result-expected).abs().mean() < 1.e-6


def test_common_mass_returns_to_original_semantics_only_where_ambiguous():
    pair = torch.rand(3, 2, 4, 7)
    pair[0] = torch.tensor([.9, .1]).reshape(2, 1, 1)
    pair[1, :, 0] = 0.
    pair[1, 1, 1] = 0.
    restored = stress.redistribute(pair)
    assert torch.isfinite(restored).all() and restored.min() >= 0.
    torch.testing.assert_close(restored.sum(1), pair.sum(1))
    torch.testing.assert_close(restored[0], pair[0])
    torch.testing.assert_close(restored[1, :, :2], pair[1, :, :2])
    torch.testing.assert_close(stress.redistribute(pair.flip(1)), restored.flip(1))


def test_error_decomposition_separates_edges_and_interior_even_for_edited_strips():
    # The visible walk denominator includes original and added strips.
    step = probe.s.NY+2
    plane = step*(probe.s.NX+2)
    truth = torch.tensor([11, 13, 13, 13]*2)
    scene = torch.arange(2).repeat_interleave(4)
    group = torch.tensor([0, 2, 4, 3]*2)
    col = torch.tensor([step+1, step*3+1, step*6+1, step*9+1]*2)+scene*plane
    row = {k: (torch.tensor(y*2),) for k, y in
           dict(base=[11, 13, 13, 11], relative=[11, 11, 17, 11], absolute=[11, 13, 13, 13]).items()}
    measured = {metric: values[1] for name, metric, values in
                stress.errors([row]*3, (truth, scene, group, col), 2) if name == 'relative'}
    assert measured['edge_walk_share'] == 50.
    assert measured['visible_walk_to_road'] == measured['visible_walk_to_free'] == 50.
    assert measured['edge_walk_to_road'] == 100. and measured['interior_walk_to_road'] == 0.


def test_partition_conserves_both_classes_even_when_contrast_clips():
    torch.manual_seed(324)
    q = torch.rand(2, 2, 3, 5)
    q[..., 0] = 0.
    q[:, 0, :, 1] = 0.
    q.requires_grad_()
    rows = (2*torch.randn(2, 4, 3, 5)).requires_grad_()
    detail = rows-rows.mean(1, True)
    out = lift.partition_ground(q, detail)
    assert out.shape == (2, 2, 12, 5) and out.min() >= -1.e-6
    torch.testing.assert_close(out.unflatten(2, (3, 4)).mean(3), lift.sharpen_ground(q))
    torch.testing.assert_close(out.sum(1), q.sum(1).repeat_interleave(4, 1))
    torch.testing.assert_close(out.flip(1), lift.partition_ground(q.flip(1), -detail))
    assert not out[..., 0].any()
    out.square().sum().backward()
    for x in (q, rows):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        lift.partition_ground(q, rows[:, :3])


@pytest.mark.parametrize('conserve', [True, False])
def test_partition_uses_ray_position_and_supported_camera_only(conserve):
    q = torch.full((2, 2, 1, 1), .5, requires_grad=True)
    detail = torch.tensor([[-.8, -.4, .4, .8], [.8, .4, -.4, -.8]]).view(2, 4, 1, 1)
    detail.requires_grad_()
    rays = torch.zeros(2, 5, 3)
    rays[:, :, 1] = torch.tensor([-.75, .75, -.75, .75, 0.])
    support = torch.tensor([[1., 1., 0., 0., 0.], [0., 0., 1., 1., 0.]], requires_grad=True)
    z = lift.partition_projection(q, detail, rays, support, conserve=conserve)
    torch.testing.assert_close(z, torch.tensor([[.9, .1, .1, .9, 0.], [.1, .9, .9, .1, 0.]])/1.1)
    flat = lift.partition_projection(q, detail*0, rays, support, conserve=conserve)
    torch.testing.assert_close(flat[0], flat[1])
    torch.testing.assert_close(z.sum(0), flat.sum(0))
    z[0, 0].backward()
    for x in (q, detail, support):
        assert x.grad.isfinite().all() and x.grad.abs().sum() > 0


def test_paired_narrow_ground_does_not_reward_unconditional_sidewalk():
    study = runpy.run_path(str(ROOT/'tools/eval/probe_thin_structure.py'))
    truth = torch.tensor([11, 11, 11, 13, 7])
    edit = torch.tensor([13, 13, 11, 13, 7])
    before = torch.tensor([[11, 13, 11, 13, 7]])
    after = torch.tensor([[13, 13, 13, 13, 7]])
    for x, y, p, q, rev in [(truth, edit, before, after, False),
                             (24-truth, 24-edit, 24-before, 24-after, True)]:
        masks = study['edit_masks'](x, y, p, q, rev)
        for key, n in [('both_correct', 2), ('spill', 1)]:
            valid, hit = masks[key]
            assert valid.sum() == n and (valid & hit).sum() == 1
    with pytest.raises(ValueError):
        study['edit_masks'](truth, truth+1, before, after)


def test_clipped_pixel_audit_matches_3d_lookup_at_pixel_centers():
    audit = runpy.run_path(str(ROOT/'tools/eval/audit_ground_detail.py'))
    prob = torch.rand(1, 17, 2, 3).softmax(1)
    rows = torch.randn(1, 4, 2, 3)
    scores = audit['clipped_scores'](prob, rows, lift.partition_ground, stride=8)
    y, x = torch.meshgrid((torch.arange(16)+.5)/8-1, (torch.arange(24)+.5)/12-1, indexing='ij')
    rays = torch.stack((x, y, torch.zeros_like(x)), -1).reshape(1, -1, 3)
    for name, detail in [('clipped', rows), ('clipped_flat', rows*0),
                         ('clipped_flip', rows.flip(1))]:
        result = lift.partition_projection(prob[:, 11:14:2], detail, rays, torch.ones(1, 384), conserve=False)
        margin = (result[1]-result[0]).reshape(1, 16, 24)
        assert torch.equal(margin.sign(), scores[name].sign())
