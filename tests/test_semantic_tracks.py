"""Checks for the exact class-motion implementation, without CUDA or MMCV."""
from pathlib import Path
import importlib
import runpy
import sys
import types

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin/models'
pkg = types.ModuleType('_track_tests')
pkg.__path__ = [str(ROOT / 'model_utils')]
sys.modules[pkg.__name__] = pkg
motion = importlib.import_module('_track_tests.semantic_tracks')
predict = importlib.import_module('_track_tests.ego_residual').EgoResidualPredictor
supervision = importlib.import_module('_track_tests.prior_supervision')


def maps():
    x, y = torch.arange(80)[None, :], torch.arange(64)[:, None]
    key = torch.zeros(1, 17, 64, 80)
    key[0, 4] = torch.exp(-.5 * ((x-30)**2 + (y-30)**2) / 1.4**2)
    return [key, key.roll(-3, 3), key.roll(-6, 3)]


def grids(b=1):
    eye = torch.eye(2, 3).expand(b, -1, -1)
    grid = F.affine_grid(eye, (b, 1, 64, 80), align_corners=False)
    return grid[:, None].expand(-1, 3, -1, -1, -1)


def test_track_id_and_endpoint_sign():
    p = maps()
    g = grids()
    off = motion.destination_offsets(p, g, .4)
    for i in (1, 2, 3):
        for x in (30, 30 + i * 6):
            torch.testing.assert_close(off[0, i-1, 2, 30, x], torch.tensor([-6*i/40, 0.]))
    assert not off[:, :, [0, 1, 3, 4, 5, 6, 7]].count_nonzero()
    # Ego shift of 2 cells. A destination at x=36 now appears at x=34.
    moved = g + torch.tensor([2/40, 0.])
    off = motion.destination_offsets(p, moved, .4)
    torch.testing.assert_close(off[0, 0, 2, 30, 34], torch.tensor([-6/40, 0.]))


def test_no_tracks_for_occlusion_jitter_or_class_mismatch():
    p = maps()
    for args in ([p[0], torch.zeros_like(p[0]), p[2]],
                 [p[0], p[1], p[2].roll(1, 1)],
                 [p[0], p[0], p[0].roll(1, 3)]):
        assert not motion.destination_offsets(args, grids(), .4).count_nonzero()


def test_different_motion_same_column_and_independent_batches():
    p = maps()
    crossed = []
    for i, frame in enumerate(p):
        frame[:, 7] = p[0][:, 4].roll(3 * i, 1)
        crossed.append(torch.cat([frame, frame.flip(-1)]))
    off = motion.destination_offsets(crossed, grids(2), .4)
    torch.testing.assert_close(off[0, 0, 2, 30, 36], torch.tensor([-6/40, 0.]))
    torch.testing.assert_close(off[1, 0, 2, 30, 43], torch.tensor([6/40, 0.]))
    torch.testing.assert_close(off[0, 0, 5, 24, 30], torch.tensor([0., 6/32]))


def test_preserves_background_and_is_invariant_to_logit_origin():
    p = maps()
    model = predict(channels=4, hidden=8, output_channels=36, track_gain=1.)
    scores = torch.zeros(1, 80, 64, 2, 18)
    scores[..., 1, 17] = 1.
    scores[..., 1, 4] = 3 * p[0][:, 4].transpose(1, 2)
    scores[:, :33, :, 0, 11] = 4
    scores[:, 33:, :, 0, 13] = 4
    pose = torch.eye(4)[None]
    bev = torch.zeros(1, 4, 64, 80)
    def run(logits):
        return list(model(bev, logits, p, pose, pose, pose[:, :3, :3], return_grid=True))
    outputs = run(scores)
    shifted = run(scores + torch.randn_like(scores[..., :1]) * 10.)
    for k, ((out, grid), (other, _)) in enumerate(zip(outputs, shifted), 1):
        assert grid.shape == (1, 8, 64, 80, 2)
        torch.testing.assert_close(out, other, atol=1e-5, rtol=1e-5)
        assert out[0, 30 + 6*k, 30, 1].argmax() == 4
        assert out[0, 30, 30, 1].argmax() == 17
        assert torch.equal(out[..., 0, :].argmax(-1), scores[..., 0, :].argmax(-1))
    labels = scores.argmax(-1).roll(17, 1)
    loss = supervision.transport_loss(p[0][:, motion.MOBILE_IDS], outputs[-1][1],
                                       labels, torch.ones_like(labels),
                                       torch.ones(1, 8, dtype=torch.bool))
    loss.backward()
    grad = model.trunk[-1].bias.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_no_match_reduces_to_v2_distribution_and_parameter_count():
    torch.manual_seed(42)
    base, new = predict(), predict(track_gain=1.)
    torch.nn.init.normal_(base.trunk[-1].weight, std=.03)
    new.load_state_dict(base.state_dict(), strict=True)
    assert sum(p.numel() for p in new.parameters()) == 91446
    scores = torch.randn(2, 11, 7, 16, 18)
    bev = torch.randn(2, 256, 7, 11)
    p = torch.zeros(2, 17, 7, 11)
    pose = torch.eye(4).repeat(2, 1, 1)
    args = pose, pose, pose[:, :3, :3]
    for a, b in zip(base(bev, scores, [p, p], *args), new(bev, scores, [p, p, p], *args)):
        torch.testing.assert_close(a.softmax(-1), b.softmax(-1), atol=1e-5, rtol=1e-5)


def test_centered_projection_and_lower_bounds(monkeypatch):
    shim = types.SimpleNamespace
    monkeypatch.setitem(sys.modules, 'mmcv.runner',
                        shim(BaseModule=torch.nn.Module, force_fp32=lambda: lambda f: f))
    monkeypatch.setitem(sys.modules, 'mmdet3d.models.builder',
                        shim(NECKS=shim(register_module=lambda **k: lambda cls: cls)))
    monkeypatch.setitem(sys.modules, '_track_plugin.ops', shim(bev_pool_v2=None))
    monkeypatch.setitem(sys.modules, '_track_plugin.models.model_utils', shim(DepthNet=None))
    cls = runpy.run_path(str(ROOT / 'necks/view_transformer.py'),
                         run_name='_track_plugin.models.necks.view_transformer')['LSSViewTransformer']
    cfg = dict(x=[-40, 40, .4], y=[-40, 40, .4], z=[-1, 5.4, 6.4], depth=[1., 45., .5])
    legacy = cls(cfg, (256, 704))
    new = cls(cfg, (256, 704), center_bins=True)
    torch.testing.assert_close(legacy.frustum[0, 0, 0], torch.tensor([0., 0., 1.]))
    torch.testing.assert_close(new.frustum[0, 0, 0], torch.tensor([7.5, 7.5, 1.25]))
    torch.testing.assert_close(new.frustum[-1, -1, -1], torch.tensor([695.5, 247.5, 44.75]))
    coor = torch.tensor([[-40.1, 0., 1.], [-39.9, 0., 1.]]).view(1, 1, 1, 1, 2, 3)
    assert new.voxel_pooling_prepare_v2(coor)[1].tolist() == [1]


def test_real_data_gate_rejects_accuracy_or_anchor_regression():
    import pytest
    check = runpy.run_path(str(ROOT.parents[2] / 'tools/eval/check_4d.py'))['tracks']
    base = dict(scores=[[1.] * 17] * 4, anchors='a', forecast_history=True, samples=4818,
                params=10, p50_ms=2., p95_ms=3., peak_mib=100., checkpoint='base')
    full = dict(base, scores=[[2.] * 17] * 4, p50_ms=1., checkpoint='new')
    off = dict(full, no_tracks=True)
    group = dict(track=full, off=off, ep10=base, v2=base)
    assert check(group)
    assert not check(dict(group, v2=dict(base, scores=[[3.] * 17] * 4)))
    with pytest.raises(ValueError, match='anchors'):
        check(dict(group, ep10=dict(base, anchors='b')))


def test_trajectory_prior_rejects_impostor_of_different_class():
    key, middle, past = maps()
    wrong = [key, middle.roll(1, 1), past.roll(1, 1)]
    aware = motion.destination_offsets(wrong, grids(), .4, damped=True)
    blind = motion.destination_offsets(wrong, grids(), .4, damped=True, class_history=False)
    assert aware.count_nonzero() == 0
    assert blind[0, 0, 2, 30, 36, 0] < -.1
    # Same first step, less long-horizon extrapolation.
    assert blind[0, 2, 2, 30, 41, 0].abs() < 12 / 40


def test_half_second_track_uses_seconds_and_damps_only_after_one_second():
    rigid = grids()[:, :1].expand(-1, 4, -1, -1, -1)
    for damped in (False, True):
        off = motion.destination_offsets(maps(), rigid, .4, damped=damped, step_seconds=.5)
        times = torch.tensor([.5, 1., 1.5, 2.])
        if damped:
            times[2:] = 2 - torch.exp(1 - times[2:])
        torch.testing.assert_close(off[0, :, 2, 30, 30, 0], -6 * times / 40)
