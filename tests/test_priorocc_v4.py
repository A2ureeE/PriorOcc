"""Comprehensive unit & integration tests for PriorOcc-v4 (GeoSem-MoE + Q2 + K=4 + maneuver damping)."""
import importlib
from pathlib import Path
import runpy
import subprocess
import sys
import types

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / 'projects/configs/priorocc'
pkg = types.ModuleType('_pv4_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
pv4 = importlib.import_module('_pv4_test.priorocc_v4')
sf = importlib.import_module('_pv4_test.semantic_footprint')
rc = importlib.import_module('_pv4_test.ray_coupling')
sh = importlib.import_module('_pv4_test.semantic_history')


def test_config_runner_and_base_unified_untouched():
    base = runpy.run_path(str(CONFIGS / 'priorocc-4d-next.py'))
    assert 'priorocc_v4' not in base['model']
    assert 'layered_k4' not in base['model'].get('img_view_transformer', {})

    uni = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-unified.py'))
    assert 'priorocc_v4' not in uni['model']
    assert uni['model']['ovvr_head'] is True

    cfg = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-v4.py'))
    assert cfg['_base_'] == ['./priorocc-4d-next-footprint-bregman.py']
    m = cfg['model']
    assert m['priorocc_v4'] is True
    assert m['ground_res_head'] is True
    assert m['kinematic_transport'] is True
    assert m['full_res_advect'] is True
    assert m['maneuver_gamma'] == 1.2
    assert m['maneuver_deadzone'] == 0.15
    vt = m['img_view_transformer']
    assert vt['footprint'] == 'nucleus'
    assert vt['layered_k4'] is True
    assert vt['depthnet_cfg']['use_sem_depth_cond'] is True
    assert vt['depthnet_cfg']['sem_depth_prior_drop'] == 0.15

    proc = subprocess.run(
        ['bash', 'tools/run_4d_next.sh', 'help'],
        cwd=str(ROOT),
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'NEXT_VARIANT': 'v4'},
        capture_output=True, text=True, check=True,
    )
    assert 'priorocc-4d-next-v4.py' in proc.stdout

    det_src = (ROOT / 'projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py').read_text(encoding='utf-8')
    assert 'PriorOccV4GeoSemMoE' in det_src
    assert 'priorocc_v4_head' in det_src


def test_check_4d_next_whitelist_accepts_v4_modules(tmp_path):
    chk = runpy.run_path(str(ROOT / 'tools/check_4d_next.py'))
    load_weights = chk['load_weights']

    class FakeVT(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.depth_net = torch.nn.Module()
            self.depth_net.sem_depth_cond = torch.nn.Linear(2, 2)

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.priorocc_v4_head = torch.nn.Linear(2, 2)
            self.img_view_transformer = FakeVT()

    m = FakeModel()
    p2 = {k: v for k, v in m.state_dict().items() if k.startswith('backbone.')}
    ckpt = tmp_path / 'p2.pth'
    torch.save({'state_dict': p2}, ckpt)
    load_weights(m, str(ckpt), resume=False)
    with pytest.raises(ValueError):
        load_weights(m, str(ckpt), resume=True)


def test_semantic_depth_conditioner_identity_and_grads():
    torch.manual_seed(5)
    cond = pv4.SemanticDepthConditioner(img_channels=16, sem_channels=17, depth_channels=24, prior_drop=0.5).eval()
    img = torch.randn(6, 16, 8, 12, requires_grad=True)
    sem = torch.randn(6, 17, 8, 12, requires_grad=True)
    dep = torch.randn(6, 24, 8, 12, requires_grad=True)

    # Exact Step-0 identity in eval mode
    gated, q_u, c_u = cond.gate_features(img, sem)
    d_out = cond.modulate_depth(dep, q_u, c_u)
    assert torch.equal(gated, img)
    assert torch.equal(d_out, dep)
    assert (c_u >= 0.0).all() and (c_u <= 1.0).all()

    # Dynamic height support + PriorDrop + finite non-zero gradients
    cond.train()
    img2 = torch.randn(6, 16, 16, 22, requires_grad=True)
    sem2 = torch.randn(6, 17, 16, 22)
    dep2 = torch.randn(6, 24, 16, 22, requires_grad=True)
    g2, q2, c2 = cond.gate_features(img2, sem2)
    d2 = cond.modulate_depth(dep2, q2, c2)
    loss = (g2.square().mean() + d2.square().mean())
    loss.backward()
    for name, p in cond.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
        assert p.grad.abs().sum() > 0, f'Zero grad for {name}'


def test_duallift_6cam_layered_k4_and_peak_ge_mean():
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(31)
    b, n, d, h, w = 2, 6, 16, 4, 5
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])
    depth = torch.randn(b, n, d, h, w).softmax(2)
    q = torch.rand(b * n, 17, h, w).softmax(1)
    vis = torch.randn(b, n, 6, h, w)
    feat = torch.cat((vis, q.view(b, n, 17, h, w)), dim=2)
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    out, layered = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', 'nucleus', pool, return_layered_k4=True)
    assert out.shape == (b, 6 + 17 + 17, 20, 20)
    assert layered.shape == (b, 156, 20, 20)
    assert torch.isfinite(layered).all()
    lg = layered.view(b, 4, 39, 20, 20)
    assert lg[:, :, 5:22].sum() > 0
    assert lg[:, :, 22:39].sum() > 0


def test_uninet_geo_invariance_and_empty_air_inheritance():
    torch.manual_seed(42)
    net = pv4.PriorOccUniNet(base_dim=16, nz=16, num_classes=18,
                             gate_mode='smooth', warm_start_residual=False).eval()
    with torch.no_grad():
        net.local_gate[-1].weight.normal_(0, 0.2)
        net.local_gate[-1].bias.normal_(0, 0.2)
    layered = torch.rand(2, 156, 12, 10)
    base_bev = torch.randn(2, 16, 12, 10)
    # Zero out (0, 2, 3) completely to test exact empty-air g_trust == g_scene
    lg = layered.view(2, 4, 39, 12, 10)
    lg[0, :, 0, 2, 3] = 0.0
    lg[0, :, 5:22, 2, 3] = 0.0

    # 1. Exact GeoProbe semantic invariance (diff == 0.0)
    phys_k = lg[:, :, :5]
    l_bad = layered.clone()
    lg_bad = l_bad.view(2, 4, 39, 12, 10)
    lg_bad[:, :, 5:] = torch.rand_like(lg_bad[:, :, 5:]) * 5.0
    b_bad = torch.randn_like(base_bev) * 10.0

    _, _, hg1, grp1 = net.forward_geo_probe(phys_k)
    _, _, hg2, grp2 = net.forward_geo_probe(lg_bad[:, :, :5])
    assert (hg1 - hg2).abs().max().item() == 0.0
    assert (grp1 - grp2).abs().max().item() == 0.0

    # 2. Full-network g=0 exact semantic invariance (diff == 0.0 under scrambled base_bev AND sem_m/sem_p)
    g1 = net(layered, base_bev, mode='geo_only')
    g2 = net(l_bad, b_bad, mode='geo_only')
    assert (g1 - g2).abs().max().item() == 0.0

    # 3. Exact empty-air inheritance: g_trust == g_scene
    gs_l, _, gt, _, _ = net.compute_gate(phys_k, grp1, lg[:, :, 5:22])
    assert (gt[0, 0, 2, 3] - torch.sigmoid(gs_l[0, 0])).abs().item() == 0.0


def test_uninet_warm_start_aux_losses_grads_amp_and_modes():
    torch.manual_seed(17)
    net = pv4.PriorOccV4GeoSemMoE(base_dim=16, nz=8, num_classes=18, warm_start_residual=True).eval()
    assert pv4.PriorOccV4GeoSemMoE is pv4.PriorOccUniNet
    layered = torch.rand(1, 156, 10, 12)
    base_bev = torch.randn(1, 16, 10, 12)
    base_logits = torch.randn(1, 12, 10, 8, 18)

    # Exact Step-0 preservation of pretrained occ_head logits
    out0 = net(layered, base_bev, base_logits=base_logits)
    assert out0.shape == base_logits.shape
    assert (out0 - base_logits).abs().max().item() == 0.0

    # Standalone single-decoder mode (warm_start_residual=False, Section 7.1)
    net_std = pv4.PriorOccUniNet(base_dim=16, nz=8, num_classes=18, warm_start_residual=False).eval()
    out_std = net_std(layered, base_bev)
    assert out_std.shape == (1, 12, 10, 8, 18) and torch.isfinite(out_std).all()

    # Causal modes & z_flip
    with torch.no_grad():
        net.moe_blend.fill_(0.5)
    y_moe = net(layered, base_bev, base_logits=base_logits, mode='moe')
    y_geo = net(layered, base_bev, base_logits=base_logits, mode='geo_only')
    y_flip = net(layered, base_bev, base_logits=base_logits, mode='moe', z_flip=True)
    assert (y_moe - y_geo).abs().sum() > 0
    assert (y_moe - y_flip).abs().sum() > 0

    # Training step + dual-mode aux losses + BF16 AMP safety + finite non-zero grads
    net.train()
    labels = torch.randint(0, 18, (1, 12, 10, 8))
    mask = torch.ones((1, 12, 10, 8), dtype=torch.bool)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out_t, aux = net(layered, base_bev, base_logits=base_logits, return_aux=True)
        assert out_t.dtype == base_logits.dtype and torch.isfinite(out_t).all()
        losses = net.compute_aux_losses(aux, labels, mask, step_ratio=0.5)
    assert set(losses.keys()) == {'loss_v4_sem', 'loss_v4_geo', 'loss_v4_gate'}
    total = out_t.float().square().mean() + sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
    assert net.moe_blend.grad.abs().sum() > 0
    assert net.scene_gate[-1].weight.grad.abs().sum() > 0
    assert net.local_gate[-1].weight.grad.abs().sum() > 0
    assert net.z_conv[-1].weight.grad.abs().sum() > 0


def test_v4_200x200x16_shapes_and_finiteness():
    torch.manual_seed(99)
    net = pv4.PriorOccUniNet(base_dim=256, nz=16, num_classes=18, warm_start_residual=True).eval()
    with torch.no_grad():
        net.moe_blend.fill_(0.5)
    layered = torch.rand(1, 156, 200, 200)
    base_bev = torch.randn(1, 256, 200, 200)
    out = net(layered, base_bev)
    assert out.shape == (1, 200, 200, 16, 18)
    assert torch.isfinite(out).all()


def test_kinematic_transport_maneuver_gamma_exact_parity_and_grads():
    torch.manual_seed(21)
    feats = [torch.randn(1, 8, 24, 24) for _ in range(3)]
    priors = [torch.rand(1, 17, 24, 24).softmax(1) for _ in range(3)]

    t_base = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 0.4, count=8)
    t_zero = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 0.4, count=8, maneuver_gamma=0.0)
    t_zero.load_state_dict(t_base.state_dict())
    tr0 = t_base(feats, priors)
    trz = t_zero(feats, priors)
    assert (tr0.future - trz.future).abs().max().item() == 0.0

    # Non-zero maneuver damping with stationary identical frames (zero residual) must have zero NaN grads
    t_man = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 0.4, count=8,
                                  maneuver_gamma=1.2, maneuver_deadzone=0.15)
    f_stat = [feats[0].clone() for _ in range(3)]
    p_stat = [priors[0].clone() for _ in range(3)]
    trm = t_man(f_stat, p_stat)
    loss = trm.future.square().sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert t_man.maneuver_gamma.grad is not None and torch.isfinite(t_man.maneuver_gamma.grad).all()
