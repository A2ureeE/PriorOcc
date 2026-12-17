"""Check actual training-only tensor paths with no MMCV/CUDA dependency."""
from pathlib import Path
import runpy

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin'
S = runpy.run_path(str(ROOT / 'models/model_utils/prior_supervision.py'))
P = runpy.run_path(str(ROOT / 'datasets/pipelines/surface_targets.py'))
Predict = runpy.run_path(str(ROOT / 'models/model_utils/ego_residual.py'))['EgoResidualPredictor']


def test_point_lookup_respects_z_and_flipped_grid():
    grid = dict(x=[-1, 1, 1], y=[-1, 1, 1], z=[0, 2, 2])
    labels = torch.full((2, 2, 2), 17)
    labels[0, 0] = torch.tensor([11, 4])
    points = torch.tensor([[.5, -.5, .1], [.5, -.5, 1.9],
                           [1.5, -.5, .1], [-.5, -.5, .1]])
    bda = torch.diag(torch.tensor([-1., 1., 1.]))
    result = P['point_classes'](points, torch.eye(4), bda, labels,
                                torch.ones_like(labels), grid)
    assert result.tolist() == [11, 4, 255, 255]


def test_nearest_occludes_farther_and_empty_views_are_safe():
    uvd = torch.tensor([[0., 2., 13.], [1., 1., 8.], [16., 0., 3.],
                        [17., 3., 7.], [36., 3., 5.]])
    ids = torch.tensor([11, 7, 255, 4, 4])
    result = P['nearest_surface'](uvd, ids, (16, 32), 16, [1, 45])
    assert result.tolist() == [[7, 255]]
    assert P['nearest_surface'](uvd[:0], ids[:0], (16, 32), 16, [1, 45]).min() == 255


def test_native_label_beats_teacher_and_uncertain_mapping_is_ignored():
    logits = torch.zeros(1, 17, 1, 4, requires_grad=True)
    teacher = torch.tensor([[[[11, 11, 8, 8, 9, 9, 4, 4]]]])
    surface = torch.tensor([[[[7, 255, 255, 255]]]])
    S['surface_ce'](logits, surface, teacher).backward()
    assert logits.grad[0, 7, 0, 0] < 0 < logits.grad[0, 11, 0, 0]
    assert logits.grad[..., 1:3].abs().sum() == 0
    assert logits.grad[0, 4, 0, 3] < 0
    assert S['surface_ce'](logits, surface.fill_(255), teacher.fill_(255)) == 0


def test_current_alignment_backpropagates_and_respects_xyz():
    labels = torch.full((1, 16, 8, 2), 17)
    labels[:, 11, 3, 1] = 7
    target, seen = S['mobile_columns'](labels, torch.ones_like(labels))
    assert target[0, S['MOBILE'].index(7), 3, 11] == 1
    evidence = (target * .5).requires_grad_()
    loss = S['alignment_loss'](evidence, target, seen, torch.ones(1, 8, dtype=torch.bool))
    loss.backward()
    assert evidence.grad[0, S['MOBILE'].index(7), 3, 11] < 0
    assert S['alignment_loss'](evidence, target, seen, torch.zeros(1, 8, dtype=torch.bool)) == 0


def test_transport_rewards_correct_direction_without_repainting_key():
    key = torch.zeros(1, 8, 64, 64)
    key[:, S['MOBILE'].index(4), 25:30, 22:26] = 1
    key.requires_grad_()
    future = torch.full((1, 64, 64, 2), 17)
    future[:, 26:30, 25:30, 1] = 4
    grid = F.affine_grid(torch.eye(2, 3)[None], key.shape, align_corners=False)
    present = key.detach().flatten(2).sum(-1) > 0

    def loss(dx):
        offset = torch.stack((dx, dx * 0))
        return S['transport_loss'](key, grid + offset, future,
                                   torch.ones_like(future), present)

    dx = torch.tensor(-3.5 * 2 / 64, requires_grad=True)
    loss(dx).backward()
    assert dx.grad > 0 and key.grad is None
    assert loss(torch.tensor(-.125)) < 1e-6
    assert loss(torch.tensor(.125)) > loss(torch.tensor(0.))
    # Disjoint objects 12 cells (4.8 m) apart. The fine map gives no
    # direction here. The gradient at future cells should point back left.
    future.fill_(17)
    future[:, 34:38, 25:30, 1] = 4
    lookup = grid.clone().requires_grad_()
    S['transport_loss'](key, lookup, future, torch.ones_like(future), present).backward()
    assert lookup.grad[0, 25:30, 34:38, 0].sum() > 0


def test_forecaster_returns_actual_sampling_grid_without_changing_output():
    model = Predict(channels=4, hidden=4, output_channels=18, rank=2).eval()
    bev, logits = torch.randn(1, 4, 16, 16), torch.randn(1, 16, 16, 1, 18)
    prior = [torch.rand(1, 17, 16, 16) for _ in range(2)]
    pose = torch.eye(4)[None]
    args = bev, logits, prior, pose, pose, torch.eye(3)[None]
    original = list(model(*args))
    outputs = list(model(*args, return_grid=True))
    for score, (train_score, grid) in zip(original, outputs):
        assert torch.equal(score, train_score)
        expected = F.grid_sample(logits[..., 0, :].permute(0, 3, 2, 1),
                                 grid, align_corners=False, padding_mode='border')
        torch.testing.assert_close(train_score[..., 0, :], expected.permute(0, 3, 2, 1))


def test_global_control_preserves_raw_segmentation_and_removes_positions(monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    import sys
    cnn = SimpleNamespace(
        build_conv_layer=lambda cfg, *args, **kw: nn.Conv2d(*args, **kw),
        build_norm_layer=lambda cfg, n: ('bn', nn.BatchNorm2d(n)))
    registry = SimpleNamespace(register_module=lambda: lambda cls: cls)
    monkeypatch.setitem(sys.modules, 'mmcv.cnn', cnn)
    monkeypatch.setitem(sys.modules, 'mmdet.models', SimpleNamespace(NECKS=registry))
    cls = runpy.run_path(str(ROOT / 'models/model_utils/semantic_injector.py'))['SemanticInjector']
    injector = cls(4, 4, 17).eval()
    x = torch.randn(2, 4, 8, 8)
    fused, raw = injector(x)
    injector.spatial_prior = False
    global_fused, used, supervised = injector(x, return_raw=True)
    torch.testing.assert_close(supervised, raw)
    torch.testing.assert_close(used, raw.mean((-2, -1), keepdim=True).expand_as(raw))
    assert not torch.allclose(fused, global_fused)
    supervised.square().mean().backward()
    assert injector.seg_head[-1].weight.grad.abs().sum() > 0


def test_comparison_rejects_mismatched_anchors_and_weights():
    import pytest
    compare = runpy.run_path(str(ROOT.parents[1] / 'tools/eval/check_4d.py'))
    row = dict(scores=[[0.] * 17] * 4, anchors='a', forecast_history=True,
               samples=600, checkpoint='full')
    with pytest.raises(ValueError, match='anchors'):
        compare['paired'](row, dict(row, anchors='b'))
    with pytest.raises(ValueError, match='checkpoint'):
        compare['diagnose'](row, row, dict(row, checkpoint='wrong'), row, row)
    compare['diagnose'](row, row, dict(row, shifted=True),
                        dict(row, no_direct=True), dict(row, ego_only=True))
    compare['study'](*([row] * 5))
