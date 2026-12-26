"""Unit & integration tests for PriorOcc-v6 (Unified Joint-Energy Bayesian Occupancy)."""
import importlib
from pathlib import Path
import sys
import types

import torch


ROOT = Path(__file__).resolve().parents[1]
_pkg = types.ModuleType('_pv6_test')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv6 = importlib.import_module('_pv6_test.priorocc_v6')
sh = importlib.import_module('_pv6_test.semantic_history')


def test_legacy_max_pool_empty_pillars_uneven_groups_and_ties():
    ids = torch.tensor([2, 1, 1, 4, 4, 4, 4, 4, 1])
    values = torch.tensor([[3., -1.], [0., 4.], [0., 4.], [1., 3.], [1., 2.],
                           [2., 1.], [5., 8.], [1., 8.], [-1., 1.]], requires_grad=True)
    expected = torch.stack([torch.cat((values.new_zeros(1, 2), values[ids == i])).amax(0)
                            for i in range(6)])
    actual = pv6._grouped_amax(ids, values, 6)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), values)[0],
                               torch.autograd.grad(expected.sum(), values)[0])
    assert pv6._grouped_amax(ids[:0], values[:0], 6).count_nonzero().item() == 0


def test_fused_k4_preserves_features_and_gradients():
    torch.manual_seed(42)
    grid = dict(x=(-2., 2., 1.), y=(-1., 2., 1.), z=(-1., 5.4, .4))
    pts = torch.rand(2, 6, 3, 3, 3) * 2
    pts[..., 0] -= 1.5
    p = torch.randn(2, 6, 3, 3, requires_grad=True)
    ctx = torch.randn(2, 8, 3, 3, requires_grad=True)
    q = torch.rand(2, 17, 3, 3, requires_grad=True)
    vb = pv6.LearnableVerticalBasis()

    def run(fused):
        vis, state = pv6.lift_learned_layered_k4(
            pts, p.softmax(1), ctx, q, vb, grid, fused=fused)
        grad = torch.autograd.grad(vis.square().sum() + state.square().sum(),
                                   [p, ctx, q, *vb.parameters()])
        return (vis, state, *grad)

    for expected, actual in zip(run(False), run(True)):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


def test_v61_identical_weights_and_decoder_with_active_taylor():
    from tools.eval.eval_real_nuscenes_v7 import RealV7BenchModel
    torch.manual_seed(42)
    depth = torch.randn(152, 256, 1, 1)
    bias = torch.randn(152)
    ref = RealV7BenchModel('Real_PriorOcc_v6_C', depth, bias).eval()
    candidate = RealV7BenchModel('Real_PriorOcc_v61', depth, bias).eval()
    with torch.no_grad():
        ref.net.k_mlp[-1].weight.normal_(std=.05)
        candidate.load_state_dict(ref.state_dict(), strict=True)
        vis, layers = torch.randn(1, 64, 11, 9), torch.rand(1, 156, 11, 9)
        history = torch.rand_like(layers)
        for t in [None, history]:
            expected = ref.net(vis, layers, hist_layered=t)
            actual = candidate.net(vis, layers, hist_layered=t)
            torch.testing.assert_close(actual, expected)
        feat, q = torch.randn(1, 256, 2, 2), torch.rand(1, 17, 2, 2)
        pts = torch.rand(1, 88, 2, 2, 3)
        for m in ref, candidate:
            m.lifter.v_head.weight.fill_(0.01)
        a, b = (m.forward_frame(feat, q, pts, state_only=True) for m in (ref, candidate))
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)


def test_real_nuscenes_param_budget_under_168k():
    """Full nuScenes-scale PriorOcc-v6 (depth_conv + JointEnergyLifter + UnifiedNet) <= 168,000 params."""
    depth_conv = torch.nn.Conv2d(256, 88 + 64, 1)
    lifter = pv6.JointEnergyLifter(ctx_channels=64, sem_channels=17, depth_channels=88, rank=2)
    vbasis = pv6.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))
    net = pv6.PriorOccV6UnifiedNet(
        vis_dim=64, k_layers=4, c=32, out_c=64, nz=16, num_classes=18,
        use_sem_prior=True, use_bayesian_rev=True, use_hi_detail=True,
        use_sparse_taylor=True, vbasis=vbasis,
    )
    total = sum(p.numel() for m in (depth_conv, lifter, net) for p in m.parameters())
    assert total <= 168000, f'Expected <= 168,000 params, got {total}'


def test_joint_energy_lifter_identity_fallback_and_grads():
    torch.manual_seed(60)
    lifter = pv6.JointEnergyLifter(ctx_channels=16, sem_channels=17, depth_channels=12, rank=2)
    d_log = torch.randn(2, 12, 4, 6, requires_grad=True)
    ctx = torch.randn(2, 16, 4, 6, requires_grad=True)
    q_2d = torch.rand(2, 17, 4, 6).softmax(dim=1)

    # Exact Step-0 identity: v_head is zero-init so marginal depth equals base softmax(d_log)
    p_d, s_vis, alpha, u_f, v_f = lifter.forward_marginal(d_log, ctx, q_2d)
    assert (p_d - d_log.softmax(dim=1)).abs().max().item() < 1e-6
    assert (alpha >= 0.0).all() and (alpha <= 1.0).all()

    # Exact sem_off fallback: alpha == 0 when q_2d is None or all zeros
    p_off, _, a_off, _, _ = lifter.forward_marginal(d_log, ctx, torch.zeros_like(q_2d))
    assert (a_off == 0.0).all()
    assert (p_off - d_log.softmax(dim=1)).abs().max().item() < 1e-6

    # Live-nucleus joint q(c|d) sums to 1 and backpropagates into v_head and s_vis
    cam_id = torch.tensor([0, 0, 1, 1])
    d_id = torch.tensor([1, 9, 2, 10])
    hw_id = torch.tensor([3, 3, 7, 7])
    pix_id = cam_id * 24 + hw_id
    q_live = lifter.compute_live_joint_q(s_vis, q_2d, alpha, u_f, v_f, cam_id, d_id, pix_id, hw_id, 12, 24)
    assert q_live.shape == (4, 17)
    assert (q_live.sum(dim=1) - 1.0).abs().max().item() < 1e-5

    loss = q_live[:, 7].sum() - q_live[:, 15].sum() + p_d[:, 3].sum()
    loss.backward()
    assert lifter.v_head.weight.grad is not None and lifter.v_head.weight.grad.abs().sum() > 0
    assert lifter.s_vis.weight.grad is not None and lifter.s_vis.weight.grad.abs().sum() > 0


def test_real_cdf_visibility_and_nan_safe_empty_pillar_grads():
    torch.manual_seed(61)
    p = torch.randn(2, 12, 4, 6).softmax(dim=1)
    vf, vo = pv6.compute_ray_visibility(p)
    assert (vf >= 0.0).all() and (vf <= 1.0).all()
    assert (vo >= 0.0).all() and (vo <= 1.0).all()
    assert (vf + p + vo - 1.0).abs().max().item() < 1e-5

    # Lift with mostly empty BEV pillars and verify ZERO NaN gradients!
    grid = dict(x=(-10.0, 10.0, 1.0), y=(-10.0, 10.0, 1.0), z=(-1.0, 5.4, 0.4))
    pts = torch.rand(6, 8, 4, 5, 3) * torch.tensor([10.0, 10.0, 3.0]) + torch.tensor([-5.0, -5.0, 0.0])
    dp = torch.randn(6, 8, 4, 5, requires_grad=True)
    ctx = torch.randn(6, 12, 4, 5, requires_grad=True)
    q = torch.rand(6, 17, 4, 5).softmax(dim=1)
    vb = pv6.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))
    bev, lay = pv6.lift_learned_layered_k4(pts, dp.softmax(dim=1), ctx, q, vb, grid)
    assert bev.shape == (1, 12, 20, 20) and lay.shape == (1, 156, 20, 20)
    (bev.square().sum() + lay.square().sum()).backward()
    assert torch.isfinite(dp.grad).all() and torch.isfinite(ctx.grad).all()
    assert torch.isfinite(vb.ctrs.grad).all() and torch.isfinite(vb.log_sigs.grad).all()


def test_v6_unified_invariance_single_pass_sparse_parity_and_4d():
    torch.manual_seed(62)
    vb = pv6.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))
    net = pv6.PriorOccV6UnifiedNet(
        vis_dim=16, k_layers=4, c=16, out_c=32, nz=16, num_classes=18,
        use_sem_prior=True, use_bayesian_rev=True, use_hi_detail=True,
        use_sparse_taylor=True, active_thresh=0.01, vbasis=vb,
    ).eval()
    with torch.no_grad():
        net.k_mlp[-1].weight.normal_(0, 0.05)
        net.k_mlp[-1].bias.normal_(0, 0.05)

    bev_vis = torch.randn(2, 16, 12, 10)
    layered = torch.rand(2, 156, 12, 10)
    layered[:, :5, :6, :] = 0.0  # empty pillars
    hist = torch.rand(2, 156, 12, 10)

    # 1. Exact zero-semantic invariance when sem_m == sem_p == 0 (diff == 0.0 even with hist/noise)
    l_zero = layered.clone()
    l_zero.view(2, 4, 39, 12, 10)[:, :, 5:] = 0.0
    net_nosem = pv6.PriorOccV6UnifiedNet(
        vis_dim=16, k_layers=4, c=16, out_c=32, nz=16, num_classes=18,
        use_sem_prior=False, use_hi_detail=True, use_sparse_taylor=True, vbasis=vb,
    ).eval()
    l_scr = layered.clone()
    l_scr.view(2, 4, 39, 12, 10)[:, :, 5:] = 99.0
    assert (net_nosem(bev_vis, layered) - net_nosem(bev_vis, l_scr)).abs().max().item() == 0.0

    # 2. Sparse vs dense Taylor exact active-pillar parity (< 1e-5)
    y_sp = net(bev_vis, layered, hist_layered=hist)
    net.use_sparse_taylor = False
    y_dn = net(bev_vis, layered, hist_layered=hist)
    net.use_sparse_taylor = True
    phys_f = layered.view(2, 4, 39, 12, 10)[:, :, :5].permute(0, 4, 3, 1, 2)
    act = (phys_f[..., 0].sum(dim=-1) > 0.01) | (phys_f[..., 2].sum(dim=-1) > 0.05)
    assert (y_sp[act] - y_dn[act]).abs().max().item() < 1e-5

    # 3. Single-pass training + aux losses + I-.->C + 4D KinematicTransport end-to-end grads
    net.train()
    calls = {'b1': 0}
    orig_b1 = net.b1.forward
    def _wrap_b1(x):
        calls['b1'] += 1
        return orig_b1(x)
    net.b1.forward = _wrap_b1

    out, aux = net(bev_vis, layered, hist_layered=hist, return_aux=True)
    assert calls['b1'] == 1, f'Expected strictly 1 trunk pass in training, got {calls["b1"]}'
    labels = torch.randint(0, 18, (2, 10, 12, 16))
    mask = torch.ones((2, 10, 12, 16), dtype=torch.bool)
    al = net.compute_aux_losses(aux, labels, mask)

    kt = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 1.0, count=17, maneuver_gamma=1.2, maneuver_deadzone=0.15)
    tr = kt([bev_vis[:, :17 - 1].repeat(1, 2, 1, 1)[:, :17] for _ in range(3)],
            [layered.view(2, 4, 39, 12, 10)[:, 0, 5:22].softmax(1) for _ in range(3)])

    loss = torch.nn.functional.cross_entropy(out.reshape(-1, 18), labels.reshape(-1)) + sum(al.values()) + tr.future.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert net.p_vg_head.weight.grad is not None and net.p_vg_head.weight.grad.abs().sum() > 0
    assert net.r_loc.weight.grad is not None and torch.isfinite(net.r_loc.weight.grad).all()
    assert net.hi_gate.weight.grad is not None and torch.isfinite(net.hi_gate.weight.grad).all()
    assert vb.ctrs.grad is not None and torch.isfinite(vb.ctrs.grad).all()
