"""Regression tests for causal camera queries and the frozen Next evaluation."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn


real = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                            'tools/eval/eval_ground_history_next.py')))
p, cam = real.probe, real.cam


def test_fold_preserves_gradients_padding_and_channel_order():
    gen = torch.Generator().manual_seed(190)
    maps = torch.randn((3, 2, 5, 6), generator=gen, dtype=torch.double, requires_grad=True)
    classifier = nn.Sequential(nn.Linear(54, 24), nn.ReLU(), nn.Linear(24, 1)).double()
    ids = torch.tensor([[7, 0, 12, 30], [12, 30, 29, 30], [6, 3, 28, 30]])
    obs = cam.patches(maps, ids)
    torch.testing.assert_close(obs[0, :9], maps[0, 0, :3, :3].T.flatten())
    assert not obs[-1].any() and not obs[1, 18:36].any()
    original = classifier(obs).flatten()
    folded = cam.evidence(maps, ids, classifier)
    torch.testing.assert_close(original, folded)
    args = (maps, *classifier.parameters())
    for a, b in zip(torch.autograd.grad(original.sum(), args), torch.autograd.grad(folded.sum(), args)):
        torch.testing.assert_close(a, b)


def test_depth_is_metric_and_neutral_without_observation():
    uv = torch.tensor([[[-.5, -.5], [.5, .5], [1., .2], [0., -2.]]])
    assert cam.cell_indices(uv, (2, 2)).tolist() == [[0, 3, 4, 4]]
    grid = torch.cat([uv, -.75*torch.ones_like(uv[:, :, :1])], -1)
    depth = torch.full((1, 4, 2, 2), .25)
    assert not cam.depth_support(depth, grid).any()
    depth.zero_()
    depth[:, 0] = 1.
    torch.testing.assert_close(cam.depth_support(depth, grid), torch.tensor([[.75, .75, 0., 0.]]))
    grid[:, :, 2] = .75
    assert not cam.depth_support(depth, grid).any()


def test_fixed_world_projection_matches_translated_pinhole():
    xyz = torch.tensor([[2., 15., 0.], [-3., 25., 0.]])
    k = torch.tensor([[530., 0., 351.5], [0., 530., 81.5], [0., 0., 1.]])
    sensor = torch.eye(4).repeat(3, 1, 1)
    sensor[:, :3, :3] = torch.tensor([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    sensor[:, 1, 3] = torch.tensor([0., -4., -8.])
    sensor[:, 2, 3] = 1.6
    rot = torch.eye(3).repeat(3, 1, 1)
    trans = torch.zeros(3, 3)
    args = (sensor, k.expand(3, 3, 3), rot, trans, (256, 704), (1., 45.))
    uv = cam.camera_rays(xyz, *args)
    torch.testing.assert_close(uv, p.viewpoints(uv[:1], 4.))
    assert (cam.camera_rays(-xyz*4, *args) > 1).all()
    rot[:, 0, 0] = -1
    trans[:, 0] = 703.
    flipped = cam.camera_rays(xyz, *args)
    torch.testing.assert_close(flipped, uv*torch.tensor([-1., 1., 1.]))


def test_same_sensor_for_key_and_history_and_fixed_geometry_for_edits():
    seed = p.TEST.start
    item = p.sim.scene(seed, layout=p.g.bend)
    d, q, _ = p.s.perturb(item.p[None], item.q[None], seed)
    depth, pair = p.past(seed, p.g.bend, 0, 0.)
    torch.testing.assert_close(depth, .9*d+.05*d.mean((-2, -1), keepdim=True)+.05/p.sim.D)
    torch.testing.assert_close(pair, .95*q[:, 11:14:2]+.05/17)
    before = p.past(seed, p.g.bend, 1, 4.)
    after = p.past(seed, lambda key, x, y: ~p.g.bend(key, x, y), 1, 4.)
    torch.testing.assert_close(before[0], after[0])
    assert not torch.equal(before[1], after[1])


def test_minorities_defined_by_physical_support_include_stacked_sites():
    xy = torch.tensor([[0, 0], [0, 0], [1, 0], [4, 0]])
    target = torch.tensor([False, False, True, True])
    frac = p.local_fraction(xy, target, (1, 5), radius=1)
    torch.testing.assert_close(frac, torch.tensor([2/3, 2/3, 1/3, 1.]))
    alt = p.projected_fraction(torch.tensor([0, 1, 1, 0]), target)
    torch.testing.assert_close(alt, torch.full((4,), .5))
    pools = p.groups(target, frac, True)
    assert [i.tolist() for i in pools] == [[0, 1], [], [3], [2]]
    with pytest.raises(ValueError):
        p.fit((torch.zeros(4, 54), target, frac), 1, steps=2)


def test_only_two_labels_may_swap_and_ties_keep_original():
    labels = torch.tensor([7, 17, 11, 13, 11, 13])
    gap = torch.tensor([-2., 0., 1., -1., 1., -1.])
    evidence = torch.tensor([-2., 2., 2., -2., 1., -1.])
    assert cam.classify(labels, gap, evidence, 1.).tolist() == [7, 17, 13, 11, 11, 13]


GRID = dict(x=[-.5, 1.5, 1.], y=[-.5, .5, 1.], z=[1., 2., 1.], depth=[1., 3., 1.])


def bundle():
    images = torch.zeros(1, 3, 3, 16, 16)
    sensor = torch.eye(4).repeat(1, 3, 1, 1)
    k = torch.eye(3).repeat(1, 3, 1, 1)
    k[..., :2, 2] = 7.5
    rot = torch.eye(3).repeat(1, 3, 1, 1)
    return [images, sensor, sensor.clone(), k, rot, torch.zeros(1, 3, 3), torch.eye(3)[None]]


class TinyNext(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic_injector = nn.Identity()
        self.img_view_transformer = nn.Identity()

    def _encode(self, inputs):
        for t in range(3):
            seg = torch.zeros(1, 17, 1, 1)
            seg[:, 13] = t+1.
            self.semantic_injector((None, seg, None))
            self.img_view_transformer((None, torch.tensor([1., 0.]).reshape(1, 2, 1, 1)))
        return None, None, None, None

    def _decode(self, bev, motion):
        logits = torch.zeros(1, 2, 1, 1, 18)
        logits[0, 0, :, :, 11] = 1.
        logits[0, 1, :, :, 7] = 1.
        return logits


def test_next_query_has_no_test_labels_and_camera_mask_only_affects_counts():
    model = TinyNext().eval()
    inputs = bundle()
    logits, pair, depth = real.read(model, inputs)
    assert not model.semantic_injector._forward_hooks and not model.img_view_transformer._forward_hooks
    assert pair.shape == (3, 1, 2, 1, 1)
    assert (pair[:, 0, 1].diff(dim=0) > 0).all()
    net = nn.Sequential(nn.Linear(54, 24), nn.ReLU(), nn.Linear(24, 1))
    nn.init.zeros_(net[2].weight)
    nn.init.ones_(net[2].bias)
    models = dict(history=net, single=net, regular=net, exchange=net)
    outputs = real.predictions(inputs, logits, pair, depth, GRID, models)
    assert outputs['original'].flatten().tolist() == [11, 7]
    assert outputs['aligned'].flatten().tolist() == [13, 7]
    masked = real.predictions(inputs, logits, pair, torch.full_like(depth, .5), GRID, models)
    assert all(torch.equal(v, outputs['original']) for v in masked.values())
    truth = torch.tensor([13, 11]).reshape(2, 1, 1)
    mask = torch.tensor([True, False]).reshape_as(truth)
    rows = real.evaluate(truth, mask, outputs)
    assert rows['aligned'].sum() == 1 and rows['aligned'][13, 13] == 1
    assert rows['original'][13, 11] == 1
    data = real.calibration_rows(inputs, logits, pair, depth, GRID, models, truth, mask)
    settings = real.calibrate(data, rows['original'])
    tuned = real.predictions(inputs, logits, pair, depth, GRID, models, settings)
    assert tuned['aligned_joint'].flatten().tolist() == [13, 7]
    assert torch.equal(tuned['exchange_relative'], outputs['original'])
    features, labels, fractions = next(real.collect_train(inputs, pair, truth, mask, GRID))
    assert features.shape == (1, 54) and labels.item() and fractions.item() == 1.
    empty = real.evaluate(truth, torch.zeros_like(mask), outputs)
    assert all(not np.any(v) for v in empty.values())


def test_geometry_undoes_augmentation_and_uses_time_major_pose():
    inputs = bundle()
    inputs[6][0, 0, 0] = -1.
    inputs[2][0, :, 0, 3] = torch.tensor([50., 51., 52.])
    rays, owner = real.geometry(torch.tensor([[1, 0, 0]]), GRID, 1, inputs)
    torch.testing.assert_close(rays[:, 0, 0, 0], torch.tensor([-1., -2., -3.])/(8*1.5))
    assert owner.item() == 0
    inputs[1][0, :, 2, 3] = 3.
    assert real.geometry(torch.tensor([[1, 0, 0]]), GRID, 1, inputs)[1].item() == -1


def test_subsets_are_deterministic_by_scene():
    infos = [dict(scene_token=i//2) for i in range(12)]
    indices = real.sample_indices(infos, 5, 51)
    assert indices == real.sample_indices(infos, 5, 51)
    assert len({i//2 for i in indices}) == 5
    assert real.sample_indices(infos, 0, 51) == list(range(12))
    with pytest.raises(ValueError):
        real.sample_indices(infos, 7, 1)


def test_calibration_rejects_overwriting_the_minority_even_if_total_iou_would_rise():
    # The same signal would fix two sidewalks but erase the sole minority road.
    rows = torch.tensor([[1., 1., cls, minority, 1., 1., 1., 1.]
                         for cls, minority in [(13, 0), (13, 0), (11, 1)]])
    hist = np.eye(18, dtype=np.int64)*100
    hist[13, 11] += 2
    assert set(real.calibrate(rows, hist).values()) == {(0., 0.)}
    assert set(real.calibrate(rows[:0], hist).values()) == {(0., 0.)}


def test_history_information_partitions_and_unchanged_depth():
    audit = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                                  'tools/eval/audit_history_visibility.py')))
    values = audit.support(audit.cal.CONFIRM.start, p.m.span.transverse)
    assert len(values) and (values[:, 1:4].sum(1) == 1).all()
    assert not (values[:, 4] & ~values[:, 3]).any()
    assert audit.cal.feasible([0, 1, 0, 0, 0, 0, 0], False)
    assert not audit.cal.feasible([0, 1, 0, 0, 0, 0, 0], True)
    assert not audit.cal.feasible([0, 0, 0, 10, 10, 1, -1], True)


def test_clip_normalization_preserves_ground_mass_and_removes_global_confusion():
    stress = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                                   'tools/eval/stress_ground_history.py')))
    ramp = torch.linspace(0., 1., 17).reshape(1, 1, 17).expand(3, 5, 17)
    pair = torch.stack((1-ramp, ramp), 1)*.8
    pair[:, :, 0] *= .25
    for beta in (.2, -.2, .5):
        mixed = stress.transfer(pair, beta)
        torch.testing.assert_close(mixed.sum(1), pair.sum(1))
        fixed, used = cam.relative_pair(mixed)
        assert used
        torch.testing.assert_close(fixed, pair)
        torch.testing.assert_close(fixed.sum(1), mixed.sum(1))
    varying = stress.transfer(pair, 'left')
    assert not torch.allclose(cam.relative_pair(varying)[0], pair)


def test_constant_or_missing_class_has_no_supported_pair():
    pair = torch.zeros(3, 2, 4, 8)
    for v in (0., .2, 1.):
        pair[:, 0] = v
        unchanged, used = cam.relative_pair(pair)
        assert not used
        torch.testing.assert_close(unchanged, pair)
    with pytest.raises(ValueError):
        cam.relative_pair(pair[:, :1])
