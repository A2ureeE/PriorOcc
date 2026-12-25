"""Unit tests for Pillar 2: KinematicTransport GLRT gate & full-resolution advection."""
import importlib
from pathlib import Path
import sys
import types

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('_kin4d_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
history = importlib.import_module('_kin4d_test.semantic_history')
tracks = importlib.import_module('_kin4d_test.semantic_tracks')


def _blob(h, w, cx, cy, sigma=1.1):
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing='ij')
    return torch.exp(-0.5 * ((x - cx).square() + (y - cy).square()) / (sigma ** 2))


def _make_seq(positions, cls_id=7, h=40, w=64, sigma=1.1, feat_seed=0):
    priors = []
    for cx, cy in positions:
        p = torch.zeros(1, 17, h, w)
        p[0, cls_id] = _blob(h, w, cx, cy, sigma)
        priors.append(p)
    rng = torch.Generator().manual_seed(feat_seed)
    feats = [p.sum(1, keepdim=True) + 0.02 * torch.randn(1, 64, h, w, generator=rng)
             for p in priors]
    return feats, priors


def test_kinematic_stationary_jitter_suppressed():
    torch.manual_seed(0)
    mod = history.KinematicTransport((0.5, 1.0, 1.5, 2.0), 0.4)
    # 0.25-cell jitter around stationary parked object
    feats, priors = _make_seq([(30.0, 20.0), (29.8, 20.15), (30.18, 19.85)], cls_id=4)
    m = mod(feats, priors)
    assert isinstance(m, history.KinematicTracks)
    assert m.confidence[4, 0] > 0.5
    # Stationary GLRT should suppress 2s drift to well under 0.5 cell
    assert m.future[4, -1, 0].norm() < 0.5
    assert m.radius[4, 0] >= 0.9


def test_kinematic_slow_motion_tracks_cleanly():
    torch.manual_seed(1)
    mod = history.KinematicTransport((0.5, 1.0, 1.5, 2.0), 0.4)
    # Moving exactly 1.0 cell/s in +x (0.5 cell over -0.5s, 1.0 cell over -1.0s)
    feats, priors = _make_seq([(30.0, 20.0), (29.5, 20.0), (29.0, 20.0)], cls_id=7)
    m = mod(feats, priors)
    # At t=2s, true displacement is +2.0 cells in +x; GLRT must not zero it out!
    pred_2s_x = m.future[7, -1, 0, 0].item()
    assert pred_2s_x > 1.2, f'Slow 1 cell/s track was over-damped: pred_2s_x={pred_2s_x:.3f}'
    assert abs(m.future[7, -1, 0, 1].item()) < 0.2


def test_kinematic_occlusion_fallback_and_gradients():
    torch.manual_seed(2)
    mod = history.KinematicTransport((0.5, 1.0, 1.5, 2.0), 0.4)
    feats, priors = _make_seq([(32.0, 20.0), (30.0, 20.0), (28.0, 20.0)], cls_id=2)
    # Zero out middle frame t=-0.5s (complete occlusion)
    priors_occ = [priors[0], torch.zeros_like(priors[1]), priors[2]]
    m = mod(feats, priors_occ)
    assert m.future[2, 1, 0, 0] > 3.0  # recovers +4 cells/s -> +4 cells at t=1s
    assert not m.support[2, 0, 0].item() > 0.01  # middle lag support zero
    # Full sequence backward gradients must all be finite
    loss = mod(feats, priors).future.square().mean()
    loss.backward()
    for name, p in mod.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
    assert mod.move_slope.grad is not None and mod.move_thresh.grad is not None


def test_full_res_advection_equivariance_and_evacuation():
    h, w = 40, 64
    mod = history.KinematicTransport((0.5, 1.0, 1.5, 2.0), 0.4)
    feats, priors = _make_seq([(30.0, 20.0), (28.0, 20.0), (26.0, 20.0)], cls_id=4)
    m = mod(feats, priors)
    ident = F.affine_grid(torch.eye(2, 3).unsqueeze(0), (1, 1, h, w), align_corners=False)
    shared = ident[:, None].expand(1, 4, h, w, 2)
    source = torch.zeros(1, 18, 1, h, w)
    source[0, 17] = 1.0  # free space
    source[0, 4, 0] = 6.0 * _blob(h, w, 30.0, 20.0, 1.1)
    rel = source - source[:, 17:18]
    out = tracks.advect_classes(rel, shared, m, ident)
    assert len(out) == 4 and out[0].shape == (1, 1, 18, h, w)
    # At t=1.0s (index 1), car moved +4 cells to x=34; destination beats vacated origin x=30!
    pred_1s = out[1][0, 0, 4]
    assert pred_1s[20, 34] > 2.0
    assert pred_1s[20, 30] < 0.0
    # Finite gradient through advection offset coordinates
    out[1].square().mean().backward()
    assert mod.log_speed_scale.grad is None or torch.isfinite(mod.log_speed_scale.grad).all()


def test_full_res_advection_200x200_shapes():
    h, w = 200, 200
    centres = torch.tensor([[[100.0, 100.0]]]).expand(17, 1, 2).clone()
    disp = torch.zeros(17, 4, 1, 2)
    disp[4, :, 0, 0] = torch.tensor([2.0, 4.0, 6.0, 8.0])
    conf = torch.zeros(17, 1)
    conf[4, 0] = 0.9
    rad = torch.full((17, 1), 1.5)
    m = history.KinematicTracks(centres.long(), centres, torch.zeros(17, 1, 2, 2),
                                torch.full((17, 1, 2), 0.9), disp, rad)
    offsets, vacated = tracks.footprint_advection_fields(m, 1, 17, 4, h, w)
    assert offsets.shape == (1, 4, 17, h, w, 2)
    assert vacated.shape == (1, 4, 17, h, w)
    assert torch.isfinite(offsets).all() and torch.isfinite(vacated).all()
    # Non-active classes stay identically zero
    assert offsets[:, :, 0].abs().max() == 0.0
    assert vacated[:, :, 4].max() > 0.5
