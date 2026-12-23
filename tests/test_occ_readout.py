"""Guard the CPU study against target leakage and axis/metric mistakes."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F


study = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                           'tools/eval/probe_occ_readout.py')))


def test_surface_outranks_free_conflicting_labels_are_unknown():
    # Three almost horizontal rays hit the same voxel at 10m or 10.8m.
    # The nearest voxel is also sampled as free on the longer ray.
    pixels = torch.zeros_like(study.sim.X, dtype=torch.bool)
    pixels[40, 176:179] = True
    s = SimpleNamespace(test_pixels=pixels, test_depth=torch.tensor([10.1, 10.1, 10.9]),
                        y=torch.tensor([4, 4, 10]))
    ids, labels = study.visible_targets(s)
    assert (labels == 4).sum() == (labels == 10).sum() == 1
    assert (labels == 17).any()
    assert (ids // study.NZ % study.NY).max() == 27
    s.y[0] = 7
    tied, _ = study.visible_targets(s)
    assert not torch.isin(ids[labels == 4], tied).any()


def test_factorized_projection_matches_explicit_joint():
    sim = study.sim
    s = sim.scene(51)
    assert (torch.bincount(s.cell) == 24).all()
    p, q = sim.inputs([s], 'clean')
    a, offsets = sim.ray.subcell_split(p, q)
    points, context = study.frustum()
    points = sim.ray.place_within_cell(points, offsets)
    features, column = study.lift(points, p, q, context, a)
    d, v, u = torch.where(p[0] > 0)
    joint = p[0, d, v, u, None] * q[0, :, v, u].T * (
        1 + a.rank[0, d, v, u, None] * a.tilt[0, :, v, u].T)
    xyz = points[0, 0, d, v, u]
    x, y, z = ((xyz + xyz.new_tensor([28, 0, 1])) / .4).floor().long().T
    valid = (x >= 0) & (x < study.NX) & (y >= 0) & (y < study.NY) & (z >= 0) & (z < study.NZ)
    expected = torch.zeros(study.NY, study.NX, 17)
    expected.index_put_((y[valid], x[valid]), joint[valid], accumulate=True)
    torch.testing.assert_close(column[0].permute(1, 2, 0), expected, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(features[:, 0], column.sum(1), atol=5e-6, rtol=1e-5)


def test_sparse_classifier_matches_dense_and_targets_are_fixed():
    data = study.prepare([7, 8], 'subcell-lean', 'clean')
    control = study.prepare([7, 8], 'center-independent', 'shift')
    assert data.height is None and control.height is not None
    torch.testing.assert_close(data.col, control.col)
    torch.testing.assert_close(data.target, control.target)
    net = study.Readout(height=False)
    nx, ny, nf = study.NX, study.NY, study.NFEAT
    image = data.features.view(2, nx+2, ny+2, nf).permute(0, 3, 2, 1)
    first = net.layers[0]
    weight = first.weight.view(-1, 3, 3, nf).permute(0, 3, 2, 1)
    hidden = F.conv2d(image, weight, first.bias).permute(0, 3, 2, 1)
    rows = torch.arange(0, len(data.col), 9)
    bx, y = data.col[rows] // (ny+2), data.col[rows] % (ny+2) - 1
    x, b = bx % (nx+2) - 1, bx // (nx+2)
    dense = net.layers[1:](hidden[b, x, y]).view(len(rows), study.NZ, 18)
    expected = dense[torch.arange(len(rows)), data.target[rows, 0]]
    torch.testing.assert_close(net(data, rows), expected)


def test_grouped_passage_budget_targets_and_repeat_match_original():
    base, repeat, distance, passage = [
        study.prepare([341], mode, 'yaw', perturbed=True, random_free=True)
        for mode in ('subcell-lean', 'subcell-repeat-lean', 'subcell-distance-lean',
                     'subcell-passage-lean')]
    for other in (repeat, distance, passage):
        torch.testing.assert_close(base.col, other.col)
        torch.testing.assert_close(base.target, other.target)
        torch.testing.assert_close(base.features[:, :2], other.features[:, :2])
        a, b = other.features[:, 2:].chunk(2, dim=1)
        torch.testing.assert_close((a+b)/2, base.features[:, 2:])
    torch.testing.assert_close(distance.features[:, 2], passage.features[:, 2])
    assert not torch.equal(passage.features, distance.features)
    orig = study.Readout(height=False)
    paired = study.Readout(height=False, width=36, grouped=True)
    paired.load_state_dict(orig.state_dict(), strict=True)
    rows = torch.arange(len(base.col))
    torch.testing.assert_close(orig(base, rows), paired(repeat, rows))
    assert (paired(passage, rows) - paired(distance, rows)).abs().max() > 1e-4


def test_passage_excludes_hit_and_all_invisible_bins():
    p = torch.zeros(1, 8, 1, 1)
    p[:, 5] = 1.
    assert study.sim.ray.next_surface(p).flatten().tolist() == [0., 1., 1., 1., 1., 0., 0., 0.]
    assert not study.sim.ray.next_surface(p[:, 5:6]).any()
    sides = study.sim.ray.surface_sides(p)
    assert sides.flatten().tolist() == [0., 1., 1., 1., 1., 0., -1., -1.]
    torch.testing.assert_close(study.sim.ray.surface_sides(p.flip(1)), -sides.flip(1))


def test_amplitude_and_fixed_weight_audit_keep_hits_and_signed_geometry():
    weak = torch.tensor([0., .01, 1.], requires_grad=True)
    out = study.sim.ray.surface_amplitude(weak)
    assert out[0] == 0 and out[1] > weak[1]
    out.sum().backward()
    assert torch.isfinite(weak.grad).all()
    signed, geometry = [study.prepare([907], mode, 'clean', perturbed=True) for mode in
                        ('subcell-rootsigned-lean', 'subcell-rootdirection-lean')]
    assert not torch.equal(signed.features, geometry.features)
    study.erase_side_classes(signed)
    torch.testing.assert_close(signed.features, geometry.features)


def test_class_surface_preserves_local_ratios_without_mixing_scenes():
    p = torch.zeros(2, 17, 8, 10)
    p[0, 7, 0, :2] = torch.tensor([.002, .0005])
    p[1, 7] = .3
    p.requires_grad_()
    y = study.sim.ray.class_surface(p)
    torch.testing.assert_close(y[0, 7, 0, 0], 4*y[0, 7, 0, 1])
    assert (y <= 8*p).all() and not y[:, :7].any()
    torch.testing.assert_close(y[0:1], study.sim.ray.class_surface(p[0:1]))
    y[0].sum().backward()
    assert not p.grad[1].any() and torch.isfinite(p.grad).all()


def test_pedestrian_breakdown_and_distance_bins():
    h = np.zeros((1, 2, 18, 18), dtype=int)
    h[..., 7, 7], h[..., 7, 17], h[..., 7, 4] = 4, 2, 4
    h[..., 17, 7], h[..., 6, 7] = 1, 3
    m = study.paired_metrics(h, h, draws=8)
    assert m['ped_precision']['before'] == 50 and m['ped_recall']['before'] == 40
    assert m['ped_fp']['before'] == 8 and m['ped_from_free']['before'] == 2
    assert m['ped_fn']['before'] == 12 and m['ped_to_free']['before'] == 4
    data = study.prepare([6, 7], 'subcell-balanced-lean', 'clean', volume=True, dense=True)
    net = study.fit(data, 1, 2, grouped=True, stratified=True)
    buckets = []
    h1 = study.evaluate(net, data, range_reports=buckets)
    h2 = study.evaluate(net, data)
    np.testing.assert_array_equal(h1, h2)
    assert buckets[0].shape == (2, 3, 18, 18)
    assert (buckets[0].sum((-1,-2)) > 0).all()


def test_instance_coverage_respects_depth_order_and_scene_ids(monkeypatch):
    coverage = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                  'tools/eval/probe_pedestrian_coverage.py'))['coverage']
    boxes = [(7, 1., 1.8, 1., 10., 0.), (4, 2., 1.3, 4., 9., 0.)]
    monkeypatch.setitem(study.sim.oriented_objects.__globals__, 'objects', lambda seed: boxes)
    ids, labels, owner = study.volume_targets(2, (0., 0.), instances=True)
    assert torch.equal(labels == 7, owner > 0)
    assert (owner[ids % study.NZ <= 5] == 0).all()
    assert (owner > 0).any()
    people = np.array([[10, 1, 5], [10, 1, 6], [11, 1, 50], [11, 2, 85]])
    result = list(coverage(people, np.array([False, True, False, True])))
    assert result == [(10, 1, 2.4, 2, 1), (11, 1, 20.2, 1, 0), (11, 2, 34.2, 1, 1)]


def test_volume_targets_score_interior_and_free_with_no_observation(monkeypatch):
    target = study.volume_targets
    # A wide box blocks all the central rays to the smaller car.
    monkeypatch.setitem(study.sim.oriented_objects.__globals__, 'objects', lambda seed: [
        (10, 4., 3., 3., 5., 0.), (4, 2., 1.6, 4., 12., 0.)])
    ids, labels = target(0, (0., 0.))
    def at(j, k):
        return labels[ids == (70*study.NY+j)*study.NZ+k].item()
    assert at(15, 4) == 10 and at(35, 4) == 4
    assert at(25, 4) == 17 and at(25, 2) == 11
    assert at(97, 4) == 15
    other, _ = target(1, (0., 0.))
    torch.testing.assert_close(ids, other)


def test_semantic_interventions_leave_geometry_intact():
    observed = study.prepare([9], 'subcell-lean', 'clean')
    raw = study.prepare([9], 'subcell-raw-lean', 'clean')
    blind = study.prepare([9], 'subcell-anonymous-lean', 'clean')
    erased = study.prepare([9], 'subcell-lean', 'anonymous')
    torch.testing.assert_close(blind.features, erased.features)
    for other in (raw, blind):
        torch.testing.assert_close(other.features[:, :2], observed.features[:, :2])
        assert not torch.equal(other.features[:, 2:], observed.features[:, 2:])
    weight = raw.features[:, 2:].sum(1, keepdim=True).clamp_min(1.)
    torch.testing.assert_close(raw.features[:, 2:] / weight, observed.features[:, 2:])


def test_paired_resampling_uses_whole_scenes_and_checks_labels():
    h = np.zeros((2, 3, 18, 18), dtype=np.int64)
    h[..., 4, 4], h[..., 17, 4], h[..., 4, 17] = 4, 3, 1
    m = study.metrics(h.sum(1))
    np.testing.assert_allclose(m['geometry'], 50.)
    np.testing.assert_allclose(m['recall'], 80.)
    np.testing.assert_allclose(m['miou'], 50. / 9)
    candidate = h.copy()
    candidate[..., 17, 17], candidate[..., 17, 4] = 3, 0
    result = study.paired_metrics(h, candidate, draws=16)
    np.testing.assert_allclose(result['geometry']['interval'], [30, 30])
    np.testing.assert_allclose(result['miou']['seeds'], [30./9]*2)
    with pytest.raises(ValueError, match='Mismatched'):
        study.paired_metrics(h, candidate[::-1] * 2)


def test_perturbation_is_paired_and_preserves_class_and_depth_normalization():
    sim = study.sim
    p, q = sim.inputs([sim.scene(57)], 'clean')
    noisy, blurred, offset = study.perturb(p, q, 57)
    assert (offset.abs() <= .2).all() and not torch.equal(p, noisy)
    assert not torch.equal(q, blurred)
    torch.testing.assert_close(noisy.sum(1), p.sum(1))
    torch.testing.assert_close(blurred.sum(1), q.sum(1))
    base = study.prepare([57], 'center-lean', 'clean', perturbed=True)
    candidate = study.prepare([57], 'subcell-lean', 'clean', perturbed=True)
    torch.testing.assert_close(base.col, candidate.col)
    torch.testing.assert_close(base.target, candidate.target)
    assert not torch.equal(base.features, candidate.features)


def test_collapsed_ray_has_no_placement_information():
    sim = study.sim
    p, q = sim.inputs([sim.scene(97)], 'clean')
    p = torch.zeros_like(p).scatter_(1, p.argmax(1, keepdim=True), 1.)
    a, offsets = sim.ray.subcell_split(p, q)
    points, context = study.frustum()
    moved = sim.ray.place_within_cell(points, offsets)
    torch.testing.assert_close(points[0][p > 0], moved[0][p > 0], rtol=0, atol=0)
    fixed, _ = study.lift(points, p, q, context, None)
    placed, _ = study.lift(moved, p, q, context, a)
    torch.testing.assert_close(fixed, placed, rtol=1e-5, atol=3e-6)


def test_reversing_offsets_and_changing_order_are_distinct_interventions():
    def zeros(inputs):
        return torch.zeros_like(inputs[:, -17:])
    fixed = study.prepare([3], 'subcell-independent-lean', 'clean')
    learned = study.prepare([3], 'subcell-learned-lean', 'clean', order_net=zeros)
    reverse = study.prepare([3], 'subcell-opposite-lean', 'clean')
    torch.testing.assert_close(fixed.features, learned.features)
    torch.testing.assert_close(fixed.target, reverse.target)
    assert not torch.equal(fixed.features[:, :2], reverse.features[:, :2])


@pytest.mark.parametrize('kind', ['warp', 'local', 'bias', 'jitter', 'drift', 'shared'])
def test_corrupted_inputs_never_move_the_reference_voxels(kind):
    a = study.prepare([23], 'subcell', 'clean', perturbed=True)
    b = study.prepare([23], 'subcell-adaptive', kind, perturbed=True)
    torch.testing.assert_close(a.target, b.target)
    torch.testing.assert_close(a.col, b.col)
    if kind != 'shared':
        torch.testing.assert_close(a.features[:, :2], b.features[:, :2])
    assert not torch.equal(a.features[:, 2:], b.features[:, 2:])
