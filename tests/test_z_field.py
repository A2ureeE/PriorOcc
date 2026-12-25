"""Unit tests for Track B: Z-Field sparse 3D visibility and decoupled residual head."""
import importlib
from pathlib import Path
import sys
import types

import torch


ROOT = Path(__file__).resolve().parents[1]
pkg = types.ModuleType('_zf_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
zf = importlib.import_module('_zf_test.z_field')
rc = importlib.import_module('_zf_test.ray_coupling')


def test_sparse_voxel_visibility_exact_free_hit_shadow():
    b, n, d, h, w = 1, 1, 12, 1, 1
    # Single ray along +y at x=0, z=1.5m with a sharp hit at bin d=5 (y=5.5m)
    pts = torch.zeros(b, n, d, h, w, 3)
    pts[0, 0, :, 0, 0, 1] = torch.arange(d, dtype=torch.float32) + 0.5
    pts[0, 0, :, 0, 0, 2] = 1.5
    depth = torch.zeros(b, n, d, h, w)
    depth[0, 0, 5, 0, 0] = 1.0
    sem = torch.zeros(1, 17, h, w)
    sem[0, 4, 0, 0] = 1.0  # car
    grid = dict(x=[-1., 1., 1.], y=[0., 12., 1.], z=[0., 4., 4.])
    nz = 4  # z bin 1 covers [1.0, 2.0)

    v_geo, v_sem = zf.sparse_voxel_visibility(pts, depth, sem, None, grid, nz, max_bins=d)
    assert v_geo.shape == (b, 2, 12, nz, 3)
    assert v_sem.shape == (b, 2, 12, nz, 17)
    # At hit voxel (x=1, y=5, z=1): high hit, zero front/shadow, class 4 dominates
    assert v_geo[0, 1, 5, 1, 0] > 1.0
    assert v_geo[0, 1, 5, 1, 1] == 0.0 and v_geo[0, 1, 5, 1, 2] == 0.0
    assert v_sem[0, 1, 5, 1, 4] > 0.9
    # In front of surface (y=3): positive front-of-surface (free space proof), zero hit/shadow
    assert v_geo[0, 1, 3, 1, 1] > 0.3
    assert v_geo[0, 1, 3, 1, 0] == 0.0 and v_geo[0, 1, 3, 1, 2] == 0.0
    # Behind surface (y=7): positive shadow, zero hit/front
    assert v_geo[0, 1, 7, 1, 2] > 0.3
    assert v_geo[0, 1, 7, 1, 0] == 0.0 and v_geo[0, 1, 7, 1, 1] == 0.0


def test_z_field_residual_head_zero_init_and_grads():
    torch.manual_seed(0)
    head = zf.ZFieldResidualHead(num_classes=18, sem_classes=17, hidden=16, use_sem=True)
    logits = torch.randn(2, 4, 5, 8, 18, requires_grad=True)
    v_geo = torch.rand(2, 4, 5, 8, 3, requires_grad=True)
    v_sem = torch.rand(2, 4, 5, 8, 17, requires_grad=True)
    # Zero initialization must preserve base logits bitwise at step 0
    out0 = head.forward_volume(logits, v_geo, v_sem)
    torch.testing.assert_close(out0, logits, atol=0.0, rtol=0.0)
    out0.square().mean().backward()
    assert head.out_proj.weight.grad is not None and head.out_proj.weight.grad.abs().sum() > 0
    assert torch.isfinite(logits.grad).all() and torch.isfinite(v_geo.grad).all()
