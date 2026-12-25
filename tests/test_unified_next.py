"""Integration tests for Pillar 4: unified optional PriorOcc4DNext configs & hooks."""
import importlib
from pathlib import Path
import runpy
import subprocess
import sys
import types

import pytest
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'projects/configs/priorocc'
pkg = types.ModuleType('_unified_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
sf = importlib.import_module('_unified_test.semantic_footprint')
rc = importlib.import_module('_unified_test.ray_coupling')
history = importlib.import_module('_unified_test.semantic_history')
er = importlib.import_module('_unified_test.ego_residual')


def test_new_configs_and_default_unchanged():
    base = runpy.run_path(str(CONFIGS / 'priorocc-4d-next.py'))
    assert base['model']['type'] == 'PriorOcc4DNext'
    assert 'kinematic_transport' not in base['model']
    assert 'vertical_basis' not in base['model']

    nuc = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-footprint-nucleus.py'))
    assert nuc['_base_'] == ['./priorocc-4d-next-footprint.py']
    assert nuc['model']['img_view_transformer']['footprint'] == 'nucleus'

    kin = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-kinematic.py'))
    assert kin['_base_'] == ['./priorocc-4d-next-footprint.py']
    assert kin['model']['kinematic_transport'] is True
    assert kin['model']['full_res_advect'] is True

    uni = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-unified.py'))
    assert uni['_base_'] == ['./priorocc-4d-next-footprint-bregman.py']
    assert uni['model']['img_view_transformer']['footprint'] == 'nucleus'
    assert uni['model']['img_view_transformer']['vertical_basis'] is True
    assert uni['model']['vertical_basis'] is True
    assert uni['model']['ovvr_head'] is True
    assert uni['model']['kinematic_transport'] is True
    assert uni['model']['full_res_advect'] is True

    ovvr = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-ovvr.py'))
    assert ovvr['_base_'] == ['./priorocc-4d-next-footprint-bregman.py']
    assert ovvr['model']['ovvr_head'] is True
    assert ovvr['model']['vertical_basis'] is True


@pytest.mark.parametrize('variant', ('footprint-nucleus', 'kinematic', 'ovvr', 'unified'))
def test_run_4d_next_accepts_new_variants(variant):
    proc = subprocess.run(
        ['bash', 'tools/run_4d_next.sh', 'help'],
        cwd=str(ROOT),
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'NEXT_VARIANT': variant},
        capture_output=True, text=True, check=True,
    )
    assert f'priorocc-4d-next-{variant}.py' in proc.stdout


@pytest.mark.parametrize('policy,batch', [('nucleus', 1), ('nucleus', 2), ('conditional', 1), ('conditional', 2)])
def test_pool_footprint_return_vertical_shapes_and_grads(policy, batch):
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(21)
    n, d, h, w = 2, 18, 4, 5
    pts = torch.rand(batch, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])
    depth = torch.randn(batch, n, d, h, w).softmax(2)
    q = torch.rand(batch * n, 17, h, w).softmax(1)
    vis = torch.randn(batch, n, 6, h, w)
    feat = torch.cat((vis, q.view(batch, n, 17, h, w)), dim=2).requires_grad_()
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    bev_out, vert = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', policy, pool, return_vertical=True)
    assert bev_out.shape == (batch, 6 + 17 + 17, 20, 20)
    assert vert.shape == (batch, 47, 20, 20)
    assert torch.isfinite(bev_out).all() and torch.isfinite(vert).all()
    (bev_out.sum() + vert.sum()).backward()
    assert torch.isfinite(feat.grad).all() and feat.grad.abs().sum() > 0


def test_ego_residual_full_res_advect_with_kinematic_tracks():
    torch.manual_seed(31)
    b, h, w = 1, 24, 32
    y, x = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                          torch.arange(w, dtype=torch.float32), indexing='ij')
    priors = []
    for cx in (14.0, 12.0, 10.0):
        p = torch.zeros(b, 17, h, w)
        p[0, 4] = torch.exp(-0.5 * ((x - cx).square() + (y - 12.0).square()) / 1.2)
        priors.append(p)
    feats = [p.sum(1, keepdim=True).expand(-1, 8, -1, -1) for p in priors]
    transport = history.KinematicTransport((0.5, 1.0, 1.5, 2.0), 0.4)
    matches = transport(feats, priors)
    feats_f, state = transport.fuse(feats, priors, matches)
    head = er.EgoResidualPredictor(
        channels=4, output_channels=18, hidden=16, rank=4, steps=4,
        step_seconds=0.5, track_gain=1.0, semantic_context=True, full_res_advect=True)
    context = F.avg_pool2d(torch.cat((feats_f[0], feats_f[0]), dim=1)[:, :8], 2, ceil_mode=True)
    logits = torch.zeros(b, w, h, 1, 18, requires_grad=True)
    pose = torch.eye(4).repeat(b, 1, 1)
    outs = list(head(feats_f[0][:, :4], logits, priors, pose, pose, pose[:, :3, :3],
                     return_grid=True, matches=matches, temporal=(context, state)))
    assert len(outs) == 4
    for score, grid in outs:
        assert score.shape == (b, w, h, 1, 18)
        assert grid.shape == (b, 17, h, w, 2)
        assert torch.isfinite(score).all()
    sum(s.square().mean() for s, _ in outs).backward()
    assert torch.isfinite(logits.grad).all()
    assert head.trunk[-1].weight.grad is not None and torch.isfinite(head.trunk[-1].weight.grad).all()
