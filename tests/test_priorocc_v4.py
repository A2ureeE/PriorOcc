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
    assert m['v4_warm_start'] is False
    assert m['v4_gate_warmup_steps'] == 500
    assert m['ground_res_head'] is False
    assert m['use_height_contrast'] is False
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


def test_uninet_geo_invariance_and_taylor_parity():
    torch.manual_seed(42)
    net = pv4.PriorOccUniNet(base_dim=16, nz=16, num_classes=18, warm_start_residual=False).eval()
    with torch.no_grad():
        net.k_mlp[-1].weight.normal_(0, 0.05)
        net.k_mlp[-1].bias.normal_(0, 0.05)
    layered = torch.rand(2, 156, 12, 10)
    base_bev = torch.randn(2, 16, 12, 10)
    phys_k = layered.view(2, 4, 39, 12, 10)[:, :, :5]

    # 1. Exact 1/2x GeoProbe semantic invariance (diff == 0.0)
    l_bad = layered.clone()
    lg_bad = l_bad.view(2, 4, 39, 12, 10)
    lg_bad[:, :, 5:] = torch.rand_like(lg_bad[:, :, 5:]) * 5.0
    b_bad = torch.randn_like(base_bev) * 10.0

    grp1, _ = net.forward_geo_probe(phys_k)
    grp2, _ = net.forward_geo_probe(lg_bad[:, :, :5])
    assert (grp1 - grp2).abs().max().item() == 0.0

    # 2. Full-network g=0 exact semantic invariance (diff == 0.0 under scrambled base_bev AND sem_m/sem_p)
    g1 = net(layered, base_bev, mode='geo_only')
    g2 = net(l_bad, b_bad, mode='geo_only')
    assert (g1 - g2).abs().max().item() == 0.0

    # 3. Exact O(K) algebraic continuous-Z Taylor parity (< 1e-5)
    with torch.no_grad():
        phys = phys_k.float().reshape(2, 20, 12, 10)
        polar = pv4._polar_ray_coords(12, 10, phys.device, dtype=phys.dtype).expand(2, -1, -1, -1)
        s0 = torch.nn.functional.silu(net.stem_geo_n(net.stem_geo_c(torch.cat((phys, polar), dim=1)), 0.0, 'geo'))
        p1 = net.b1(s0, 0.0, 'geo')
        p2 = net.b2(torch.nn.functional.avg_pool2d(p1, 2, ceil_mode=True), 0.0, 'geo')
        p3 = net.b3(torch.nn.functional.avg_pool2d(p2, 2, ceil_mode=True), 0.0, 'geo')
        u2 = p2 + (1.0 + torch.tanh(net.vg2(torch.nn.functional.avg_pool2d(phys, 2, ceil_mode=True)))) * torch.nn.functional.interpolate(p3, size=p2.shape[-2:], mode='bilinear', align_corners=False)
        u1 = p1 + (1.0 + torch.tanh(net.vg1(phys))) * torch.nn.functional.interpolate(u2, size=(12, 10), mode='bilinear', align_corners=False)
        hb = torch.nn.functional.silu(net.fuse_n(net.fuse_c(u1), 0.0, 'geo')).permute(0, 2, 3, 1)
        pp = phys_k.float().permute(0, 3, 4, 1, 2)
        kf = net.k_proj(hb).view(2, 12, 10, 4, 8)
        k0, k1 = net.k_mlp(torch.cat((kf, pp), dim=-1)).chunk(2, dim=-1)
        zm = pp[..., 1].clamp(0.0, 1.0)
        diff_z = net.z_hat.view(1, 1, 1, 16, 1) - zm[:, :, :, None, :]
        ref = (
            net.head(hb).view(2, 12, 10, 16, 18)
            + torch.einsum('zk,byxkc->byxzc', net.phi, k0)
            + torch.einsum('byxzk,byxkc->byxzc', net.phi.view(1, 1, 1, 16, 4) * diff_z, k1)
        ).permute(0, 2, 1, 3, 4)
        assert (g1 - ref).abs().max().item() < 1e-5


def test_uninet_warm_start_aux_losses_grads_amp_and_modes():
    torch.manual_seed(17)
    net = pv4.PriorOccV4GeoSemMoE(base_dim=16, nz=8, num_classes=18, warm_start_residual=True).eval()
    assert pv4.PriorOccV4GeoSemMoE is pv4.PriorOccUniNet
    layered = torch.rand(2, 156, 10, 12)
    base_bev = torch.randn(2, 16, 10, 12)
    base_logits = torch.randn(2, 12, 10, 8, 18)

    # Exact Step-0 preservation of pretrained occ_head logits
    out0 = net(layered, base_bev, base_logits=base_logits)
    assert out0.shape == base_logits.shape
    assert (out0 - base_logits).abs().max().item() == 0.0

    # Standalone single-decoder mode (warm_start_residual=False, Section 7.1)
    net_std = pv4.PriorOccUniNet(base_dim=16, nz=8, num_classes=18, warm_start_residual=False).eval()
    out_std = net_std(layered, base_bev)
    assert out_std.shape == (2, 12, 10, 8, 18) and torch.isfinite(out_std).all()

    # Causal modes & z_flip
    with torch.no_grad():
        net.moe_blend.fill_(0.5)
    y_moe = net(layered, base_bev, base_logits=base_logits, mode='moe')
    y_geo = net(layered, base_bev, base_logits=base_logits, mode='geo_only')
    y_flip = net(layered, base_bev, base_logits=base_logits, mode='moe', z_flip=True)
    assert (y_moe - y_geo).abs().sum() > 0
    assert (y_moe - y_flip).abs().sum() > 0

    # Training step + DualBN2d + online self-distillation aux losses + BF16 AMP safety
    net.train()
    labels = torch.randint(0, 18, (2, 12, 10, 8))
    mask = torch.ones((2, 12, 10, 8), dtype=torch.bool)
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
    assert net.k_mlp[-1].weight.grad.abs().sum() > 0


def test_end_to_end_q2a_q2b_q3_4d_pipeline():
    """Full differentiable Section 7.1 pipeline: Q2a -> Q2b -> Q3 -> 4D KinematicTransport."""
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(7)
    b, n, d, h, w = 2, 6, 16, 4, 5
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])

    # Q1: Front-end 2D semantic prior + image features
    img_feat = torch.randn(b * n, 16, h, w, requires_grad=True)
    sem_logits = torch.randn(b * n, 17, h, w, requires_grad=True)
    depth_logits = torch.randn(b * n, d, h, w, requires_grad=True)

    # Q2a: SemanticDepthConditioner
    cond = pv4.SemanticDepthConditioner(img_channels=16, sem_channels=17, depth_channels=d, prior_drop=0.0).train()
    gated_img, q_sem, c_sem = cond.gate_features(img_feat, sem_logits)
    depth = cond.modulate_depth(depth_logits, q_sem, c_sem).view(b, n, d, h, w).softmax(2)

    # Q2b: Joint semantic+depth K=4 layered lifting
    feat = torch.cat((gated_img.view(b, n, 16, h, w), q_sem.view(b, n, 17, h, w)), dim=2)
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q_sem)
    bev_out, layered_k4 = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', 'nucleus', pool, return_layered_k4=True)
    assert bev_out.shape == (b, 16 + 17 + 17, 20, 20)
    assert layered_k4.shape == (b, 156, 20, 20)

    # Q3: Single Unified 3D Occ Network
    uninet = pv4.PriorOccUniNet(base_dim=50, nz=16, num_classes=18, warm_start_residual=False).train()
    occ_3d = uninet(layered_k4, bev_out)
    assert occ_3d.shape == (b, 20, 20, 16, 18)

    # 4D: Shared spatial features -> KinematicTransport with maneuver damping
    kt = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 1.0, count=17, maneuver_gamma=1.2, maneuver_deadzone=0.15)
    priors = [bev_out[:, 16:33].clamp_min(0.0).softmax(1) for _ in range(3)]
    feats_4d = [bev_out[:, :17] for _ in range(3)]
    tr = kt(feats_4d, priors)
    assert tr.future.shape[0] == b * 17 and tr.future.shape[1] == 4 and tr.future.shape[-1] == 2

    loss = occ_3d.square().mean() + tr.future.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert img_feat.grad is not None and torch.isfinite(img_feat.grad).all()
    assert sem_logits.grad is not None and torch.isfinite(sem_logits.grad).all()
    assert depth_logits.grad is not None and torch.isfinite(depth_logits.grad).all()
    assert uninet.head.weight.grad.abs().sum() > 0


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


def _load_depthnet_module():
    """Load `model_utils.depthnet` with minimal stubs for mmdet/mmcv when running in pure PyTorch."""
    name = '_pv4_test.depthnet'
    if name in sys.modules:
        return sys.modules[name]
    created_stubs = {}
    for mod_name in ('mmdet', 'mmdet.models', 'mmdet.models.backbones',
                     'mmdet.models.backbones.resnet', 'mmcv', 'mmcv.cnn'):
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            sys.modules[mod_name] = stub
            created_stubs[mod_name] = stub
    if 'mmdet.models.backbones.resnet' in created_stubs:
        class _BasicBlock(torch.nn.Module):
            def __init__(self, inplanes, planes, stride=1, downsample=None):
                super().__init__()
                self.conv1 = torch.nn.Conv2d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
                self.bn1 = torch.nn.BatchNorm2d(planes)
                self.conv2 = torch.nn.Conv2d(planes, planes, 3, padding=1, bias=False)
                self.bn2 = torch.nn.BatchNorm2d(planes)
                self.downsample = downsample

            def forward(self, x):
                identity = x if self.downsample is None else self.downsample(x)
                out = torch.nn.functional.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                return torch.nn.functional.relu(out + identity)

        created_stubs['mmdet.models.backbones.resnet'].BasicBlock = _BasicBlock
    if 'mmcv.cnn' in created_stubs:
        created_stubs['mmcv.cnn'].build_conv_layer = lambda *a, **kw: torch.nn.Identity()
    return importlib.import_module(name)


def test_depthnet_sem_cond_called_strictly_once():
    """Verify DepthNet invokes `sem_depth_cond.gate_features` strictly ONCE per forward (no duplicate PriorDrop)."""
    dn_mod = _load_depthnet_module()
    torch.manual_seed(11)
    dn = dn_mod.DepthNet(
        in_channels=16, mid_channels=16, context_channels=8, depth_channels=12,
        use_sem_depth_cond=True, sem_depth_prior_drop=0.5,
    ).eval()

    calls = {'gate': 0, 'mod': 0, 'q_ids': [], 'c_ids': []}
    orig_gate = dn.sem_depth_cond.gate_features
    orig_mod = dn.sem_depth_cond.modulate_depth

    def wrapped_gate(img_feat, sem_logits):
        calls['gate'] += 1
        g, q, c = orig_gate(img_feat, sem_logits)
        calls['q_ids'].append(id(q))
        calls['c_ids'].append(id(c))
        return g, q, c

    def wrapped_mod(depth_logits, q_used, c_sem):
        calls['mod'] += 1
        assert id(q_used) == calls['q_ids'][-1]
        assert id(c_sem) == calls['c_ids'][-1]
        return orig_mod(depth_logits, q_used, c_sem)

    dn.sem_depth_cond.gate_features = wrapped_gate
    dn.sem_depth_cond.modulate_depth = wrapped_mod

    x = torch.randn(2, 16, 4, 6)
    mlp = torch.randn(2, 27)
    sem = torch.randn(2, 17, 4, 6)

    # Eval mode: exact single invocation + Step-0 identity vs disabled conditioner
    out_on, _ = dn(x, mlp, sem_logits=sem)
    assert calls['gate'] == 1 and calls['mod'] == 1
    dn.use_sem_depth_cond = False
    out_off, _ = dn(x, mlp, sem_logits=sem)
    assert torch.equal(out_on, out_off)

    # Train mode (with active PriorDrop): still strictly single invocation and reused (q, c)
    dn.use_sem_depth_cond = True
    dn.train()
    calls['gate'] = calls['mod'] = 0
    out_tr, _ = dn(x, mlp, sem_logits=sem)
    assert calls['gate'] == 1 and calls['mod'] == 1
    assert out_tr.shape == (2, 12 + 8, 4, 6) and torch.isfinite(out_tr).all()


def test_uninet_two_pass_training_dualbn_clean_stats_and_gate_ramp():
    """Verify exact 2-pass training, clean DualBN num_batches_tracked (+1 each), and auto gate ramp."""
    torch.manual_seed(23)
    net = pv4.PriorOccUniNet(
        base_dim=16, nz=8, num_classes=18,
        warm_start_residual=False, gate_warmup_steps=10,
    ).train()

    calls = {'enc_dec': 0}
    orig_ed = net._encode_decode_mode

    def wrapped_ed(*args, **kwargs):
        calls['enc_dec'] += 1
        return orig_ed(*args, **kwargs)

    net._encode_decode_mode = wrapped_ed

    layered = torch.rand(2, 156, 10, 12)
    base_bev = torch.randn(2, 16, 10, 12)
    labels = torch.randint(0, 18, (2, 12, 10, 8))
    mask = torch.ones((2, 12, 10, 8), dtype=torch.bool)

    def _bn_counts():
        full_c = [m.bn_full.num_batches_tracked.item() for m in net.modules() if isinstance(m, pv4.DualBN2dFast)]
        geo_c = [m.bn_geo.num_batches_tracked.item() for m in net.modules() if isinstance(m, pv4.DualBN2dFast)]
        return full_c, geo_c

    f0, g0 = _bn_counts()
    out, aux = net(layered, base_bev, return_aux=True)
    f1, g1 = _bn_counts()
    assert calls['enc_dec'] == 2, f'Expected 2 passes in train+aux, got {calls["enc_dec"]}'
    assert all(b - a == 1 for a, b in zip(f0, f1)), f'bn_full drifted: {f0} -> {f1}'
    assert all(b - a == 1 for a, b in zip(g0, g1)), f'bn_geo drifted: {g0} -> {g1}'

    # Standalone single-decoder mode: occ loss already covers CE(l_sem), so loss_v4_sem == 0
    losses1 = net.compute_aux_losses(aux, labels, mask)
    assert losses1['loss_v4_sem'].item() == 0.0
    assert int(net._train_step.item()) == 1
    assert losses1['loss_v4_gate'].item() >= 0.0

    # Direct non-zero Step-0 gradient from main CE loss into standalone head
    main_ce = torch.nn.functional.cross_entropy(out.reshape(-1, 18), labels.reshape(-1))
    main_ce.backward()
    assert net.head.weight.grad is not None and net.head.weight.grad.abs().sum() > 0

    # Eval mode: strictly 1 pass, DualBN counts unchanged
    net.eval()
    calls['enc_dec'] = 0
    with torch.no_grad():
        _ = net(layered, base_bev, mode='moe')
    f2, g2 = _bn_counts()
    assert calls['enc_dec'] == 1, f'Expected 1 pass in eval, got {calls["enc_dec"]}'
    assert f2 == f1 and g2 == g1

    # Verify auto gate warmup ramp increases monotonically (step 1 vs step 10)
    net.train()
    torch.manual_seed(77)
    _, aux_a = net(layered, base_bev, return_aux=True)
    net._train_step.zero_()
    l_s1 = net.compute_aux_losses(aux_a, labels, mask)
    net._train_step.fill_(9)
    l_s10 = net.compute_aux_losses(aux_a, labels, mask)
    assert l_s1['loss_v4_gate'].item() < l_s10['loss_v4_gate'].item() or l_s10['loss_v4_gate'].item() == 0.0
    assert int(net._train_step.item()) == 10


def test_lift_layered_k4_joint_rank_tilt_reduces_ghost_mass():
    """Verify passing assignment `(rank_live, tilt_flat)` suppresses fg@bg ghost mass in K=4 lift."""
    # Single pixel containing mixed near pedestrian (class 7, rank=-1, z=1.5 -> k=2)
    # and far wall (class 15, rank=+1, z=3.2 -> k=3)
    pts = torch.tensor([[0.0, 5.0, 0.7], [0.0, 18.0, 3.2]])
    hits = torch.tensor([0.5, 0.5])
    bev = torch.tensor([0, 1])  # near cell 0, far cell 1
    pix = torch.tensor([0, 0])
    prior = torch.zeros(1, 17)
    prior[0, 7] = 0.5   # ped
    prior[0, 15] = 0.5  # wall

    # Independent outer product: ped mass leaks equally into far cell 1
    out_ind = pv4.lift_layered_k4(pts, hits, bev, 1, 2, prior, pix).view(4, 39, 1, 2)
    ped_at_far_ind = float(out_ind[:, 5 + 7, 0, 1].sum().item())
    wall_at_near_ind = float(out_ind[:, 5 + 15, 0, 0].sum().item())

    # Coupled rank/tilt: ped prefers near (tilt=-0.9), wall prefers far (tilt=+0.9)
    rank = torch.tensor([-1.0, 1.0])
    tilt = torch.zeros(1, 17)
    tilt[0, 7] = -0.9
    tilt[0, 15] = 0.9
    out_jnt = pv4.lift_layered_k4(
        pts, hits, bev, 1, 2, prior, pix, rank_live=rank, tilt_flat=tilt
    ).view(4, 39, 1, 2)
    ped_at_far_jnt = float(out_jnt[:, 5 + 7, 0, 1].sum().item())
    wall_at_near_jnt = float(out_jnt[:, 5 + 15, 0, 0].sum().item())

    assert ped_at_far_jnt < ped_at_far_ind * 0.25
    assert wall_at_near_jnt < wall_at_near_ind * 0.25
    assert float(out_jnt[:, 5 + 7, 0, 0].sum().item()) > float(out_ind[:, 5 + 7, 0, 0].sum().item())


def test_factored_joint_lifter_identity_live_q_and_grads():
    """Verify PriorOcc-v5 FactoredJointLifter Step-0 identity, live-bin q(c|d), and finite grads."""
    torch.manual_seed(61)
    b_n, c_img, c_sem, d_bins, h, w = 2, 16, 17, 12, 4, 6
    lifter = pv4.FactoredJointLifter(
        img_channels=c_img, sem_channels=c_sem, depth_channels=d_bins, rank=2, prior_drop=0.0
    ).train()
    feat = torch.randn(b_n, c_img, h, w, requires_grad=True)
    sem = torch.randn(b_n, c_sem, h, w, requires_grad=True)
    dep = torch.randn(b_n, d_bins, h, w, requires_grad=True)

    g_f, q_u, c_u = lifter.gate_features(feat, sem)
    d_out = lifter.modulate_depth(dep, q_u, c_u)
    assert torch.equal(g_f, feat)
    assert torch.equal(d_out, dep)

    u_flat, v_flat = lifter.predict_factors(g_f, q_u)
    q_flat = q_u.permute(0, 2, 3, 1).reshape(-1, c_sem)
    cam_id = torch.tensor([0, 0, 1, 1])
    d_id = torch.tensor([1, 8, 2, 10])
    hw = h * w
    hw_id = torch.tensor([3, 3, 9, 9])
    pix_id = cam_id * hw + hw_id

    q_live = lifter.compute_live_joint_q(q_flat, u_flat, v_flat, cam_id, d_id, pix_id, hw_id, d_bins, hw)
    assert q_live.shape == (4, c_sem)
    # Exact Step-0 identity: q(c | d) == q(c) because v_net is zero-init
    assert (q_live - q_flat.index_select(0, pix_id)).abs().max().item() < 1e-6
    assert (q_live.sum(dim=1) - 1.0).abs().max().item() < 1e-5

    # Step-0 grad flows directly into v_net (and nonzero u_net after v_net moves)
    (q_live[:, 7].sum() - q_live[:, 15].sum()).backward()
    assert lifter.v_net.weight.grad is not None and lifter.v_net.weight.grad.abs().sum() > 0


def test_ray_project_3d_to_2d_geo_corr_loss():
    """Verify training-only `I -.-> C` 3D->2D geometric correction loss and gradient flow."""
    torch.manual_seed(62)
    n, d, h, w = 2, 8, 4, 5
    grid = dict(x=(-10.0, 10.0, 1.0), y=(-10.0, 10.0, 1.0), z=(-1.0, 5.4, 0.4))
    pts = torch.rand(n, d, h, w, 3) * torch.tensor([12.0, 12.0, 4.0]) + torch.tensor([-6.0, -6.0, 0.0])
    depth_prob = torch.randn(n, d, h, w).softmax(dim=1)
    occ_3d = torch.randn(1, 20, 20, 16, 18)
    sem_2d = torch.randn(n, 17, h, w, requires_grad=True)

    loss = pv4.ray_project_3d_to_2d_geo_corr_loss(sem_2d, occ_3d, depth_prob, pts, grid, weight=0.15)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert sem_2d.grad is not None and torch.isfinite(sem_2d.grad).all()
    assert sem_2d.grad.abs().sum() > 0.0


def test_v5_hi_detail_sparse_taylor_temp_rev_and_e2e_loop():
    """Verify PriorOcc-v5 complexity-gated VRU detail, sparse Taylor parity, temp rev, and g=0 invariance."""
    torch.manual_seed(63)
    net = pv4.PriorOccUniNet(
        base_dim=16, nz=16, num_classes=18, warm_start_residual=False,
        use_hi_detail=True, use_sparse_taylor=True, use_temp_rev=True, active_thresh=0.01,
    ).eval()
    with torch.no_grad():
        net.k_mlp[-1].weight.normal_(0, 0.05)
        net.k_mlp[-1].bias.normal_(0, 0.05)
    layered = torch.rand(2, 156, 12, 10)
    layered[:, :5, :6, :] = 0.0  # empty-air region
    hist = torch.rand(2, 156, 12, 10)
    base_bev = torch.randn(2, 16, 12, 10)

    l_bad = layered.clone()
    l_bad.view(2, 4, 39, 12, 10)[:, :, 5:] = 9.0
    h_bad = hist.clone()
    h_bad.view(2, 4, 39, 12, 10)[:, :, 5:] = 9.0

    # Exact g=0 invariance even with hi_detail + sparse_taylor + temporal belief revision enabled!
    y1 = net(layered, base_bev, mode='geo_only', hist_layered=hist)
    y2 = net(l_bad, torch.randn_like(base_bev) * 10.0, mode='geo_only', hist_layered=h_bad)
    assert (y1 - y2).abs().max().item() == 0.0

    # Active-pillar parity: sparse Taylor matches dense Taylor < 1e-5
    net.use_sparse_taylor = False
    y_dense = net(layered, base_bev, mode='geo_only', hist_layered=hist)
    net.use_sparse_taylor = True
    phys_f = layered.view(2, 4, 39, 12, 10)[:, :, :5].permute(0, 4, 3, 1, 2)  # [B, X, Y, K, 5]
    act_mask = (phys_f[..., 0].sum(dim=-1) > 0.01) | (phys_f[..., 2].sum(dim=-1) > 0.05)
    assert (y1[act_mask] - y_dense[act_mask]).abs().max().item() < 1e-5

    # Training pass: exact 2-pass DualBN + finite grads through hi_detail & temp_rev
    net.train()
    out_t, aux = net(layered, base_bev, return_aux=True, hist_layered=hist)
    labels = torch.randint(0, 18, (2, 10, 12, 16))
    mask = torch.ones((2, 10, 12, 16), dtype=torch.bool)
    losses = net.compute_aux_losses(aux, labels, mask)
    total = torch.nn.functional.cross_entropy(out_t.reshape(-1, 18), labels.reshape(-1)) + sum(losses.values())
    total.backward()
    assert net.hi_gate.weight.grad is not None and torch.isfinite(net.hi_gate.weight.grad).all()
    assert net.temp_rev[-1].bias.grad is not None and torch.isfinite(net.temp_rev[-1].bias.grad).all()
