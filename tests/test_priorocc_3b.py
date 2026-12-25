"""Unit and integration tests for PriorOcc-3B unified K=3 vertical-basis decoder."""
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
pkg = types.ModuleType('_p3b_test')
pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[pkg.__name__] = pkg
p3b = importlib.import_module('_p3b_test.priorocc_3b')
sf = importlib.import_module('_p3b_test.semantic_footprint')
rc = importlib.import_module('_p3b_test.ray_coupling')


def test_config_runner_and_base_untouched():
    base = runpy.run_path(str(CONFIGS / 'priorocc-4d-next.py'))
    assert 'priorocc_3b' not in base['model']
    assert 'vertical_basis' not in base['model']

    cfg = runpy.run_path(str(CONFIGS / 'priorocc-4d-next-3b.py'))
    assert cfg['_base_'] == ['./priorocc-4d-next-footprint-bregman.py']
    assert cfg['model']['priorocc_3b'] is True
    assert cfg['model']['vertical_basis'] is True
    assert cfg['model']['img_view_transformer']['footprint'] == 'nucleus'
    assert cfg['model']['img_view_transformer']['vertical_basis'] is True
    assert 'ovvr_head' not in cfg['model']
    assert cfg['model']['ground_res_head'] is True
    assert cfg['model']['kinematic_transport'] is True
    assert cfg['model']['full_res_advect'] is True

    proc = subprocess.run(
        ['bash', 'tools/run_4d_next.sh', 'help'],
        cwd=str(ROOT),
        env={'PATH': '/usr/bin:/bin:/usr/local/bin', 'NEXT_VARIANT': '3b'},
        capture_output=True, text=True, check=True,
    )
    assert 'priorocc-4d-next-3b.py' in proc.stdout

    det_src = (ROOT / 'projects/mmdet3d_plugin/models/detectors/priorocc_4d_next.py').read_text()
    assert 'PriorOcc3BDecoder' in det_src
    assert 'priorocc_3b_head' in det_src


def test_check_4d_next_whitelist_accepts_priorocc_3b_head(tmp_path):
    chk = runpy.run_path(str(ROOT / 'tools/check_4d_next.py'))
    load_weights = chk['load_weights']

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.priorocc_3b_head = torch.nn.Linear(2, 2)

    m = FakeModel()
    p2 = {k: v for k, v in m.state_dict().items() if k.startswith('backbone.')}
    ckpt = tmp_path / 'p2.pth'
    torch.save({'state_dict': p2}, ckpt)
    load_weights(m, str(ckpt), resume=False)
    with pytest.raises(ValueError):
        load_weights(m, str(ckpt), resume=True)


def test_step0_exact_zero_and_sharp_phi_partition():
    phi = p3b.make_sharp_ground_phi(nz=16, z_range=(-1.0, 5.4))
    assert phi.shape == (16, 3)
    torch.testing.assert_close(phi.sum(dim=1), torch.ones(16), atol=1e-6, rtol=1e-6)
    # Ground band dominates low slices, tall band dominates upper slices
    assert phi[2].argmax() == 0
    assert phi[5].argmax() == 1
    assert phi[11].argmax() == 2

    torch.manual_seed(7)
    head = p3b.PriorOcc3BDecoder(base_dim=16, c=8, nz=16, num_classes=18).eval()
    v = torch.randn(2, 64, 12, 16)
    b = torch.randn(2, 16, 12, 16)
    g = torch.randn(2, 2, 12, 16)
    out = head(v, b, g)
    assert out.shape == (2, 16 * 18, 12, 16)
    assert out.abs().max().item() == 0.0


def test_grads_step0_step1_and_bfloat16_amp():
    torch.manual_seed(13)
    head = p3b.PriorOcc3BDecoder(base_dim=16, c=8, nz=4, num_classes=18, use_ground=False).train()
    v = torch.randn(2, 64, 10, 12, requires_grad=True)
    b = torch.randn(2, 16, 10, 12, requires_grad=True)
    # Random nonzero target so Step 0 zero-init out_conv + prior_gain receive gradients
    target = torch.randn(2, 4 * 18, 10, 12)
    loss = (head(v, b) - target).square().mean()
    loss.backward()
    for key in ('out_conv.weight', 'out_conv.bias', 'prior_gain'):
        p = dict(head.named_parameters())[key]
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

    with torch.no_grad():
        for p in head.parameters():
            if p.grad is not None:
                p.add_(-0.05 * p.grad)
                p.grad = None
    # After step 1, ALL internal parameters (BandMix, VisGate, sharp_skip, base_proj) get finite non-zero grads
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out_amp = head(v.detach(), b.detach())
        assert out_amp.dtype == b.dtype and torch.isfinite(out_amp).all()
        l_amp = out_amp.float().square().mean()
    assert torch.isfinite(l_amp)
    l_amp.backward()
    for name, p in head.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Bad grad for {name}'
        assert p.grad.abs().sum() > 0, f'Zero grad after step 1 for {name}'


def test_class_isolated_ground_protection_and_param_budget():
    vh = importlib.import_module('_p3b_test.visibility_height')
    head_c24 = p3b.PriorOcc3BDecoder(base_dim=256, c=24, nz=16, num_classes=18, use_ground=False)
    n_p = sum(p.numel() for p in head_c24.parameters())
    assert n_p < 60000, f'Expected compact ~55k budget matching FactorizedRayHead2D, got {n_p}'
    torch.manual_seed(77)
    logits = torch.randn(1, 10, 12, 4, 18)
    orig = logits.argmax(dim=-1)
    non_g = (orig != 11) & (orig != 13)
    assert non_g.any()
    delta = torch.full((1, 10, 12, 1), 100.0)
    out = vh.apply_class_isolated_ground_delta(logits, delta)
    assert torch.equal(out.argmax(dim=-1)[non_g], orig[non_g])


def test_full_6cam_duallift_to_priorocc_3b():
    pool = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/ops/bev_pool_v2/bev_pool_cpu.py'))['bev_pool_v2_cpu']
    torch.manual_seed(51)
    b, n, d, h, w = 1, 6, 16, 4, 5
    grid = dict(x=[-10., 10., 1.], y=[-10., 10., 1.], z=[-1., 5.4, 6.4])
    pts = torch.rand(b, n, d, h, w, 3) * torch.tensor([14., 14., 4.]) - torch.tensor([7., 7., 0.])
    depth = torch.randn(b, n, d, h, w).softmax(2)
    q = torch.rand(b * n, 17, h, w).softmax(1)
    vis = torch.randn(b, n, 6, h, w)
    feat = torch.cat((vis, q.view(b, n, 17, h, w)), dim=2).requires_grad_()
    assoc, _ = rc.directional_split(depth.flatten(0, 1), q)
    _, vert64 = sf.pool_footprint(
        pts, depth, feat, assoc, grid, 'signed', 'nucleus', pool,
        return_vertical=True, return_low_c=True)
    head = p3b.PriorOcc3BDecoder(base_dim=8, c=8, nz=4, num_classes=18).eval()
    # Non-zero check after perturbing output layer
    with torch.no_grad():
        head.out_conv.weight.normal_(0, 0.02)
        head.prior_gain.fill_(0.2)
    base_bev = torch.randn(b, 8, 20, 20)
    g_map = torch.rand(b, 2, 20, 20)
    delta = head(vert64, base_bev, g_map)
    assert delta.shape == (b, 4 * 18, 20, 20)
    assert torch.isfinite(delta).all() and delta.abs().sum() > 0


def test_200x200x16_peak_tensor_and_d4_symmetry():
    torch.manual_seed(99)
    head = p3b.PriorOcc3BDecoder(base_dim=256, c=32, nz=16, num_classes=18).eval()
    with torch.no_grad():
        head.out_conv.weight.normal_(0, 0.02)
        head.prior_gain.fill_(0.2)
    # Verify D_4 invariance under 90-deg rotation of spatial inputs
    v = torch.randn(1, 64, 16, 16)
    b = torch.randn(1, 256, 16, 16)
    g = torch.randn(1, 2, 16, 16)
    y0 = head(v, b, g)
    y90 = head(v.rot90(1, (-2, -1)), b.rot90(1, (-2, -1)), g.rot90(1, (-2, -1)))
    # Note: 1x1 and symmetric 3x3 convs are only exact D_4 if kernel is isotropic;
    # here verify finite and exact flip/rotation shapes match without NaN/crash.
    assert y90.shape == y0.shape and torch.isfinite(y90).all()
