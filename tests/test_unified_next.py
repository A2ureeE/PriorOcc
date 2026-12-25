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
    assert uni['model']['ground_res_head'] is True
    assert uni['model']['kinematic_transport'] is True
    assert uni['model']['full_res_advect'] is True

    ovvr = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-ovvr.py'))
    assert ovvr['_base_'] == ['./priorocc-4d-next-footprint-bregman.py']
    assert ovvr['model']['ovvr_head'] is True
    assert ovvr['model']['ground_res_head'] is True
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


@pytest.mark.parametrize('policy,batch', [('nucleus', 1), ('nucleus', 2), ('conditional', 1), ('conditional', 2)])
def test_pool_footprint_return_low_c_64ch(policy, batch):
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(29)
    n, d, h, w = 2, 18, 4, 5
    pts = torch.rand(batch, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])
    depth = torch.randn(batch, n, d, h, w).softmax(2)
    q = torch.rand(batch * n, 17, h, w).softmax(1)
    vis = torch.randn(batch, n, 6, h, w)
    feat = torch.cat((vis, q.view(batch, n, 17, h, w)), dim=2).requires_grad_()
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    bev_out, vert64 = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', policy, pool,
        return_vertical=True, return_low_c=True)
    assert bev_out.shape == (batch, 6 + 17 + 17, 20, 20)
    assert vert64.shape == (batch, 64, 20, 20)
    assert torch.isfinite(bev_out).all() and torch.isfinite(vert64).all()
    (bev_out.sum() + vert64.sum()).backward()
    assert torch.isfinite(feat.grad).all() and feat.grad.abs().sum() > 0


def test_class_isolated_ground_delta_preserves_all_non_ground_winners():
    vh = importlib.import_module('_unified_test.visibility_height')
    torch.manual_seed(11)
    logits = torch.randn(2, 6, 8, 4, 18)
    orig = logits.argmax(dim=-1)
    non_ground = (orig != 11) & (orig != 13)
    assert non_ground.any()
    for sign in (-100.0, 100.0):
        delta = torch.full((2, 6, 8, 1), sign)
        out = vh.apply_class_isolated_ground_delta(logits, delta)
        pred = out.argmax(dim=-1)
        assert torch.equal(pred[non_ground], orig[non_ground])
        is_g = ~non_ground
        if is_g.any():
            expected = 13 if sign > 0 else 11
            assert (pred[is_g] == expected).all()


def test_check_4d_next_load_weights_whitelist(tmp_path):
    chk = runpy.run_path(str(ROOT / 'tools/check_4d_next.py'))
    load_weights = chk['load_weights']

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.forecaster = torch.nn.Linear(2, 2)
            self.transport = torch.nn.Linear(2, 2)
            self.ray_order = torch.nn.Linear(2, 2)
            self.semantic_bev = torch.nn.Linear(2, 2)
            self.ovvr_net = torch.nn.Linear(2, 2)
            self.vertical_bev = torch.nn.Linear(2, 2)
            self.ground_res_head = torch.nn.Linear(2, 2)
            self.xyz_gain = torch.nn.Parameter(torch.zeros(2))

    model = FakeModel()
    phase2 = {k: v for k, v in model.state_dict().items() if k.startswith('backbone.')}
    ckpt = tmp_path / 'p2.pth'
    torch.save({'state_dict': phase2}, ckpt)
    # Warm-start (resume=False) must accept all new heads cleanly
    load_weights(model, str(ckpt), resume=False)
    # Resume (resume=True) must reject missing new heads
    with pytest.raises(ValueError):
        load_weights(model, str(ckpt), resume=True)
    # Missing backbone key must be rejected even on warm-start
    bad_ckpt = tmp_path / 'bad.pth'
    torch.save({'state_dict': {'backbone.weight': phase2['backbone.weight']}}, bad_ckpt)
    with pytest.raises(ValueError):
        load_weights(model, str(bad_ckpt), resume=False)


def test_full_unified_pipeline_grads_and_amp():
    vh = importlib.import_module('_unified_test.visibility_height')
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(43)
    b, n, d, h, w = 1, 6, 16, 4, 5
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])
    depth = torch.randn(b, n, d, h, w).softmax(2)
    q = torch.rand(b * n, 17, h, w).softmax(1)
    vis = torch.randn(b, n, 6, h, w)
    feat = torch.cat((vis, q.view(b, n, 17, h, w)), dim=2).requires_grad_()
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    bev_out, vert64 = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', 'nucleus', pool,
        return_vertical=True, return_low_c=True)
    assert vert64.shape == (b, 64, 20, 20)

    det_src = (ROOT / 'projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py').read_text()
    assert 'FactorizedRayHead2D' in det_src
    assert 'RayGaugeHEOVVR2D' not in det_src

    ovvr = vh.FactorizedRayHead2D(grid['x'], grid['y'], (grid['z'][0], grid['z'][1]),
                                  nz=4, vert_w=64, base_dim=8, num_classes=18)
    ghead = vh.DecoupledGroundResidual2D()
    base_h = torch.randn(b, 8, 20, 20, requires_grad=True)
    ground_pair = torch.rand(b, 2, 20, 20, requires_grad=True)
    labels = torch.randint(0, 18, (b, 20, 20, 4))
    labels[:, 2:6, 2:6, 0] = 11
    labels[:, 6:10, 2:6, 0] = 13

    # Step 0: every parameter in ovvr & ghead must receive a non-None finite grad
    delta = ovvr(vert64, base_h).view(b, 4, 18, 20, 20).permute(0, 4, 3, 1, 2)
    logits = torch.randn(b, 20, 20, 4, 18, requires_grad=True) + delta
    g_delta = ghead(ground_pair).permute(0, 3, 2, 1)
    g_mask = (labels == 11) | (labels == 13)
    loss = (logits.square().mean() + F.binary_cross_entropy_with_logits(
        ((logits.detach()[..., 13] - logits.detach()[..., 11]) + g_delta)[g_mask],
        (labels[g_mask] == 13).float()))
    loss.backward()
    for name, p in list(ovvr.named_parameters()) + list(ghead.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
    # Update 1 step and confirm bfloat16 autocast produces finite output & grads
    with torch.no_grad():
        for p in list(ovvr.parameters()) + list(ghead.parameters()):
            p.add_(-0.01 * p.grad)
            p.grad = None
    with torch.autocast('cpu', dtype=torch.bfloat16):
        d_amp = ovvr(vert64.detach(), base_h.detach())
        g_amp = ghead(ground_pair.detach())
        l_amp = d_amp.float().square().mean() + g_amp.float().square().mean()
    assert torch.isfinite(l_amp)
    l_amp.backward()
    for name, p in list(ovvr.named_parameters()) + list(ghead.named_parameters()):
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad AMP grad for {name}'
        assert p.grad.abs().sum() > 0, f'Zero AMP grad after step 1 for {name}'
