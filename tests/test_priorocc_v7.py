"""Unit & integration tests for PriorOcc-v7 (Decoupled Geometry-Semantic Unified Occupancy)."""
import importlib
from pathlib import Path
import sys
import types

import torch


ROOT = Path(__file__).resolve().parents[1]
_pkg = types.ModuleType('_pv7_test')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv7 = importlib.import_module('_pv7_test.priorocc_v7')
sh = importlib.import_module('_pv7_test.semantic_history')


def test_quantile_partition_preserves_both_marginals_and_splits_one_bin():
    # 50% pedestrian, 50% building, with the partition inside bin 1.
    p = torch.tensor([[.5, .5]])
    alloc = torch.tensor([[1., 0.]])
    dp = torch.tensor([.3, .4, .3])
    q = pv7.split_quantile(p, alloc, dp, dp.cumsum(0) - dp, torch.zeros(3, dtype=torch.long))
    torch.testing.assert_close(q, torch.tensor([[1., 0.], [.5, .5], [0., 1.]]))
    torch.testing.assert_close((dp[:, None] * q).sum(0), p[0])
    for side in [0., 1.]:
        q = pv7.split_quantile(p, torch.full_like(p, side), dp, dp.cumsum(0) - dp,
                               torch.zeros(3, dtype=torch.long))
        torch.testing.assert_close(q, p.expand_as(q))


def test_quantile_sparse_queries_and_ablation_match_same_dense_marginals():
    torch.manual_seed(718)
    lifter = pv7.QuantileLifterV7(6, 17, 7, rank=2)
    torch.nn.init.normal_(lifter.v_head.weight)
    logits = torch.randn(2, 7, 2, 3, requires_grad=True)
    ctx = torch.randn(2, 6, 2, 3, requires_grad=True)
    prior = torch.rand(2, 17, 2, 3)
    prior[1].zero_()
    dp, sv, alpha, plan, v = lifter.forward_marginal(logits, ctx, prior)
    torch.testing.assert_close(lifter.forward_marginal(logits, ctx, None)[0], dp)
    cam, depth, y, x = torch.ones_like(dp).nonzero(as_tuple=True)
    cell = y * 3 + x
    pixel = cam * 6 + cell
    def query(index):
        return lifter.compute_live_joint_q(sv, prior, alpha, plan, v, cam[index],
                                           depth[index], pixel[index], cell[index], 7, 6)
    qs = []
    for mode in ('ordered', 'reverse', 'independent'):
        lifter.assignment = mode
        q = query(slice(None))
        assert q.min() >= 0
        torch.testing.assert_close(q.sum(1), torch.ones(q.shape[0]))
        torch.testing.assert_close(query(slice(1, None, 3)), q[1::3])
        qs.append(q)
    for q in qs[:2]:
        assert not torch.allclose(q, qs[2])
        err = (dp[..., None] * (q - qs[2]).view(*dp.shape, 17)).sum(1)
        torch.testing.assert_close(err, torch.zeros_like(err), atol=5e-7, rtol=0)
    (qs[0][:, 7] * dp.flatten() * depth).sum().backward()
    for g in (logits.grad, ctx.grad, lifter.v_head.weight.grad, lifter.j_scale.grad):
        assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_free_probability_not_only_raw_free_logit():
    torch.manual_seed(710)
    net = pv7.PriorOccV7DecoupledNet(vis_dim=8, c=8, nz=4).eval()
    vis = torch.randn(1, 8, 8, 10)
    state = torch.rand(1, 71, 8, 10)
    other = state.clone()
    other[:, 20:] *= 20
    a = net(vis, state)
    b = net(vis, other)
    torch.testing.assert_close(a[..., -1], b[..., -1])
    assert not torch.allclose(a[..., :-1], b[..., :-1])
    torch.testing.assert_close(a.softmax(-1)[..., -1], b.softmax(-1)[..., -1], atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(a.softmax(-1)[..., -1], a[..., -1].sigmoid())


@torch.no_grad()
def test_label_only_decoder_skips_strictly_free_pillars_without_breaking_ties():
    torch.manual_seed(719)
    net = pv7.PriorOccV7DecoupledNet(vis_dim=8, c=8, nz=4).eval()
    vis = torch.randn(2, 8, 8, 10)
    state = torch.rand(2, 71, 8, 10)
    hist = torch.rand_like(state)
    state[:, :20, :2] = 0.
    net.k_mlp_s[-1].weight.normal_(0., .03)
    net.k_mlp_g[-1].weight.normal_(0., .03)
    for sparse in (True, False):
        net.use_sparse_taylor = sparse
        expected = net(vis, state, hist_compact=hist).argmax(-1)
        actual = net.predict_labels(vis, state, hist_compact=hist)
        assert actual.dtype == torch.uint8 and torch.equal(actual.long(), expected)
    for p in net.parameters():
        p.zero_()
    calls = []
    handle = net.head_sem.register_forward_hook(lambda *args: calls.append(1))
    net.head_free.bias.fill_(1.)
    assert (net.predict_labels(vis, state) == 17).all() and not calls
    net.head_sem.bias.view(4, 17)[:, 7] = 100.
    net.head_free.bias.fill_(0.)
    assert (net.predict_labels(vis, state) == 7).all() and len(calls) == 1
    handle.remove()


def test_joint_support_groups_depth_by_pixel_and_class():
    from tools.eval.eval_real_nuscenes_v7 import joint_support_loss
    grid = dict(x=(0., 4., 1.), y=(0., 1., 1.), z=(0., 1., 1.))
    labels = torch.tensor([7, 7, 15, 17]).reshape(1, 4, 1, 1)
    mask = torch.ones_like(labels, dtype=torch.bool)
    pts = torch.zeros(1, 4, 1, 1, 3)
    pts[0, :, 0, 0, 0] = torch.arange(4)
    clean = torch.zeros(1, 17, 1, 1)
    clean[:, [7, 15]] = .5
    dp = torch.tensor([.1, .2, .4, .3]).view(1, 4, 1, 1).requires_grad_()
    sv = torch.zeros_like(clean, requires_grad=True)
    lifter = pv7.JointEnergyLifterV7(8, 17, 4)
    pack = (sv, torch.zeros_like(dp[:, :1]), torch.zeros(4, 2), torch.zeros(1, 2, 17), lifter)
    loss = joint_support_loss(dp, pts, pack, clean, clean, labels, mask, torch.ones(18), grid)
    torch.testing.assert_close(loss, -(torch.tensor([.3, .4]) / 17).log().mean())
    loss.backward()
    assert torch.isfinite(sv.grad).all() and dp.grad[0, 0].item() < 0
    assert dp.grad[0, 3].item() == 0
    empty = joint_support_loss(dp, pts, pack, clean, clean, labels, ~mask, torch.ones(18), grid)
    torch.testing.assert_close(empty, torch.zeros_like(loss))


def test_class_weights_ignore_validation_and_invisible_labels():
    from tools.eval.eval_real_nuscenes_v7 import occupied_weights
    gt = [torch.tensor([7, 11, 11, 17, 4]), torch.tensor([11, 11, 11, 11, 11])]
    valid = [torch.tensor([1, 1, 1, 1, 0]).bool(), torch.ones(5).bool()]
    weights = occupied_weights(gt, valid, [0])
    gt[1].fill_(7)
    gt[0][-1] = 11
    torch.testing.assert_close(weights, occupied_weights(gt, valid, [0]))
    torch.testing.assert_close(weights[17], torch.tensor(1.))
    torch.testing.assert_close(weights[7] + 2 * weights[11], torch.tensor(3.))


def test_paired_ablation_changes_only_conditional_loss_or_assignment():
    from tools.eval import eval_real_nuscenes_v7 as b
    def build(name):
        torch.manual_seed(40)
        return b.RealV7BenchModel(name, torch.zeros(152, 256, 1, 1), torch.zeros(152))
    for name, reference in [('Real_v74_loss_only', 'Real_PriorOcc_v7_Unified'),
                            ('Real_v74_independent', 'Real_v73_conditional')]:
        assert name in b.CONDITIONAL_VARIANTS
        assert (name in b.WEIGHTED_VARIANTS) == (reference in b.WEIGHTED_VARIANTS)
        assert (name in b.JOINT_VARIANTS) == (reference in b.JOINT_VARIANTS)
        variant = build(name)
        old = build(reference)
        torch.testing.assert_close(variant.state_dict(), old.state_dict())
        if name == 'Real_v74_independent':
            assert variant.lifter.assignment == 'independent'
            assert not variant.lifter.j_scale.requires_grad
            assert old.lifter.assignment == 'ordered'
        else:
            assert type(variant.lifter) is type(old.lifter)


def test_scene_rotation_covers_every_frame_once_and_rejects_split_mismatch(tmp_path):
    import json
    import pytest
    from tools.eval import eval_real_nuscenes_v7 as b
    names = [f'scene-{num}' for num, n in zip(
        ('0061', '0103', '0553', '0655', '0757', '0796', '0916', '1077', '1094', '1100'),
        (39, 40, 41, 41, 41, 40, 41, 41, 40, 40)) for _ in range(n)]
    seen = []
    for fold in range(5):
        train, valid = b.scene_split(names, fold)
        assert len(train) + len(valid) == 404
        assert not {names[i] for i in train} & {names[i] for i in valid}
        seen.extend(valid)
    assert sorted(seen) == list(range(404))
    tr, va = b.scene_split(names, 5)
    assert (len(tr), len(va)) == (242, 162)
    assert {names[i] for i in va} == {'scene-0103', 'scene-0553', 'scene-0796', 'scene-0916'}
    path = tmp_path / 'weights.pth'
    with pytest.raises(ValueError):
        b.verify_fold(path, 1)
    (tmp_path/'run.json').write_text(json.dumps(dict(args=dict(fold=1))))
    b.verify_fold(path, 1)
    with pytest.raises(ValueError):
        b.verify_fold(path, 0)


def test_rgb_audit_scopes_max_error_to_the_correct_scene():
    import numpy as np
    from tools.eval.audit_priorocc_v7 import make_rows
    artifact = dict(ids=list(range(6)), elapsed=np.ones(6), peak=np.ones(6),
                    cm=np.tile(np.eye(18, dtype=np.int64), (6, 2, 1, 1)),
                    delta=np.zeros(6), feature_errors=np.array([.01, 0, 0, 0, 0, .002]))
    pack = dict(scenes=['a']*3 + ['b']*3)
    rows = list(make_rows(artifact, pack, 'test', 0, 'clean', 'digest'))
    assert [(r['scene'], r['max_feature_relative_l2']) for r in rows if r['readout']=='joint'] == [
        ('all', .01), ('a', .01), ('b', .002)]
    artifact['feature_errors'] = []
    assert all('max_feature_relative_l2' not in r for r in make_rows(artifact, pack, 'test', 0, 'clean', 'digest'))


def test_pool_reports_rejects_duplicate_or_incomplete_pairs(tmp_path):
    import csv
    import gzip
    import pytest
    from tools.eval.report_priorocc_v7 import pooled_counts, bench
    full = [s for s, n in bench.MINI_SIZES.items() for _ in range(n)]
    valid = bench.scene_split(full, 1)[1]
    def archive(ids):
        with gzip.open(tmp_path / 'counts.csv.gz', 'wt') as f:
            rows = csv.writer(f)
            rows.writerow([''] * 9 + [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
            for i in ids:
                rows.writerow(['M', 0, 'clean', 'joint', i, full[i], 0, 0, 0, 1] + [0] * 323)
    archive(valid)
    totals, folds, count = pooled_counts([tmp_path], ['M'])
    assert folds == [1] and count == totals['M', 0, 'clean'][0, 0] == 80
    with pytest.raises(ValueError, match='Duplicate'):
        pooled_counts([tmp_path, tmp_path], ['M'])
    with pytest.raises(ValueError, match='Missing'):
        pooled_counts([tmp_path], ['M', 'other'])
    archive(valid[:-1])
    with pytest.raises(ValueError, match='Incomplete'):
        pooled_counts([tmp_path], ['M'])
    archive(bench.scene_split(full, 5)[1])
    with pytest.raises(ValueError, match='separate protocol'):
        pooled_counts([tmp_path], ['M'])


def test_class_utility_is_iou_derivative_and_never_rewards_unseen_class():
    import numpy as np
    from tools.eval.probe_priorocc_iou import utility_coefficients, readouts
    cm = np.zeros((18, 18))
    cm[0, 0], cm[0, 17], cm[17, 0] = 5, 2, 3
    slope, bias = utility_coefficients(cm)
    eps, p = 1e-6, .4
    assert np.isclose(p * slope[0] + bias[0], ((5 + eps*p) / (10 + eps*(1-p)) - .5) / eps)
    assert np.isneginf(bias[1:]).all()
    logits = torch.randn(5, 18)
    preds = readouts(logits, torch.ones(18), torch.tensor(slope), torch.tensor(bias))
    assert torch.equal(preds['fixed_geometry'] == 17, preds['joint'] == 17)
    assert torch.equal(preds['inverse_weight'], preds['joint'])


def test_conditional_log_iou_is_geometry_independent_and_only_counts_present_classes():
    from tools.eval.eval_real_nuscenes_v7 import conditional_log_iou
    q = torch.tensor([[.6, .3, .1], [.1, .7, .2], [.2, .7, .1]])
    z = torch.cat((q.log(), torch.randn(3, 1)), 1).requires_grad_()
    y = torch.tensor([0, 1, 3])
    actual = conditional_log_iou(z, y)
    expected = -torch.tensor([.6 / 1.1, .7 / 1.3]).log().mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(z.grad).all() and z.grad[:, -1].count_nonzero() == 0
    assert z.grad[-1].count_nonzero() == 0
    empty = conditional_log_iou(z, torch.full_like(y, 3))
    assert empty.item() == 0 and torch.isfinite(torch.autograd.grad(empty, z)[0]).all()


def test_lift_bounds_do_not_alias_negative_cells_to_zero():
    grid = dict(x=(0., 2., 1.), y=(0., 2., 1.), z=(-1., 5.4, .4))
    pts = torch.tensor([[-.1, 0., 0.], [0., -.1, 0.]]).view(1, 1, 1, 2, 3)
    p = torch.ones(1, 1, 1, 2)
    bev, state = pv7.lift_compact_v7(pts, p, p, None, pv7.LearnableVerticalBasis(), grid)
    assert bev.count_nonzero().item() == state.count_nonzero().item() == 0


def test_identity_warp_keeps_grid_centres():
    from tools.eval.eval_real_nuscenes_v7 import warp_bev_se3
    image = torch.zeros(1, 1, 200, 200)
    image[0, 0, 0, 0] = image[0, 0, 175, 15] = 1
    torch.testing.assert_close(warp_bev_se3(image, torch.eye(4)), image, atol=3e-5, rtol=0)


def test_prior_before_lift_after_nonzero_joint_training():
    torch.manual_seed(712)
    vb = pv7.LearnableVerticalBasis()
    lifter = pv7.JointEnergyLifterV7(8, 17, 5)
    with torch.no_grad():
        lifter.v_head.weight.normal_()
    ctx = torch.randn(2, 8, 3, 4)
    logits = torch.randn(2, 5, 3, 4)
    q = torch.rand(2, 17, 3, 4).pow(4)
    grid = dict(x=(-2., 2., 1.), y=(-3., 3., 1.), z=(-1., 5.4, .4))
    pts = torch.rand(2, 5, 3, 4, 3) * 3 - 1

    def lift(prior):
        dp, sv, alpha, u, v = lifter.forward_marginal(logits, ctx, prior)
        return pv7.lift_compact_v7(pts, dp, ctx, prior, vb, grid,
                                   lifter_pack=(sv, alpha, u, v, lifter))

    vis, state = lift(q)
    other_vis, other = lift(q.roll(5, dims=1))
    assert not torch.allclose(state[:, 20:], other[:, 20:])
    torch.testing.assert_close(vis, other_vis)
    torch.testing.assert_close(state[:, :20], other[:, :20])
    net = pv7.PriorOccV7DecoupledNet(vis_dim=8, c=8, vbasis=vb).eval()
    a = net(vis, state, hist_compact=state)
    b = net(other_vis, other, hist_compact=other)
    torch.testing.assert_close(a.softmax(-1)[..., -1], b.softmax(-1)[..., -1])
    off = lifter.forward_marginal(logits, ctx, None)[0]
    torch.testing.assert_close(off, lifter.forward_marginal(logits, ctx, q)[0])
    torch.testing.assert_close(off, lifter.forward_marginal(logits, ctx, q * 0)[0])


def test_audit_distinguishes_joint_and_binary_readout():
    import numpy as np
    from tools.eval.audit_priorocc_v7 import confusion, decisions, summary

    # Two equally plausible classes, together more likely than free.
    logits = torch.tensor([[.3, .3] + [0.] * 15 + [.4]]).log()
    joint, binary, pfree = decisions(logits)
    torch.testing.assert_close(joint, logits.argmax(-1))
    assert joint.item() == 17 and binary.item() == 0
    torch.testing.assert_close(pfree, torch.tensor([.4]))
    cm = confusion(np.array([0, 0, 7, 17]), np.array([0, 7, 17, 17]))
    stats = summary(cm)
    np.testing.assert_allclose([stats['miou'], stats['geo'], stats['precision'], stats['recall']],
                               [25., 200/3, 100., 200/3])
    extra = cm.copy()
    extra[17, 17] -= 1
    extra[17, 13] += 1
    # A false positive in a GT-absent class changes the union denominator.
    np.testing.assert_allclose([summary(extra)['miou'], summary(extra)['miou17'],
                                summary(extra)['miou_present']], [50/3, 50/17, 25.])


def test_history_only_does_not_update_spatial_batchnorm():
    from tools.eval.eval_real_nuscenes_v7 import RealV7BenchModel
    for name in ('Real_v7_coupled', 'Real_PriorOcc_v7_Unified', 'Real_PriorOcc_v6_C'):
        model = RealV7BenchModel(name, torch.zeros(152, 256, 1, 1), torch.zeros(152))
        state = model.forward_frame(torch.randn(1, 256, 1, 2), torch.rand(1, 17, 1, 2),
                                    torch.zeros(1, 88, 1, 2, 3), state_only=True)
        assert not state.requires_grad
        assert model.net.stem_vg[1].num_batches_tracked.item() == 0


def test_reliability_target_respects_visibility_and_xy_order():
    from tools.eval.eval_real_nuscenes_v7 import reliability_targets
    labels = torch.full((1, 5, 3, 2), 17)
    labels[0, 4, 1, 0] = 7
    labels[0, 2, 2, 1] = 6
    mask = torch.ones_like(labels, dtype=torch.bool)
    mask[0, 2, 2, 1] = False
    for half, h, w, y, x in [(False, 3, 5, 1, 4), (True, 2, 3, 0, 2)]:
        rl = torch.zeros(1, 1, h, w)
        expected = torch.full_like(rl, 0.95)
        expected[0, 0, y, x] = 0
        actual = reliability_targets(rl, labels, mask, 'local_vru', half=half)
        torch.testing.assert_close(actual, expected)


def test_v7_nuscenes_param_budget_under_165k():
    depth_conv = torch.nn.Conv2d(256, 88 + 64, 1)
    lifter = pv7.JointEnergyLifterV7(ctx_channels=64, sem_channels=17, depth_channels=88, rank=2)
    vbasis = pv7.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))
    net = pv7.PriorOccV7DecoupledNet(
        vis_dim=64, k_layers=4, c=32, out_c_geo=24, out_c_sem=40,
        nz=16, num_classes=18, vbasis=vbasis,
    )
    total = sum(p.numel() for m in (depth_conv, lifter, net) for p in m.parameters())
    assert total <= 165000, f'Expected <= 165,000 params, got {total}'


def test_lift_compact_v7_shapes_cdf_and_nan_safe_grads():
    torch.manual_seed(70)
    grid = dict(x=(-10.0, 10.0, 1.0), y=(-10.0, 10.0, 1.0), z=(-1.0, 5.4, 0.4))
    pts = torch.rand(6, 8, 4, 5, 3) * torch.tensor([10.0, 10.0, 3.0]) + torch.tensor([-5.0, -5.0, 0.0])
    d_log = torch.randn(6, 8, 4, 5, requires_grad=True)
    ctx = torch.randn(6, 16, 4, 5, requires_grad=True)
    q = torch.rand(6, 17, 4, 5).softmax(dim=1)
    lifter = pv7.JointEnergyLifterV7(ctx_channels=16, sem_channels=17, depth_channels=8, rank=2)
    vb = pv7.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))

    dp, s_vis, alpha, u_f, v_f = lifter.forward_marginal(d_log, ctx, q)
    bev, cmp71 = pv7.lift_compact_v7(
        pts, dp, ctx, q, vb, grid, lifter_pack=(s_vis, alpha, u_f, v_f, lifter),
    )
    assert bev.shape == (1, 16, 20, 20)
    assert cmp71.shape == (1, 71, 20, 20)
    loss = bev.square().sum() + cmp71.square().sum() + lifter.vis_2d_ce_loss(s_vis, q)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(d_log.grad).all() and torch.isfinite(ctx.grad).all()
    assert torch.isfinite(vb.ctrs.grad).all() and lifter.s_vis.weight.grad.abs().sum() > 0


def test_v7_exact_geometry_immunity_sparse_parity_single_pass_and_4d():
    torch.manual_seed(71)
    vb = pv7.LearnableVerticalBasis(k_layers=4, nz=16, z_range=(-1.0, 5.4))
    net = pv7.PriorOccV7DecoupledNet(
        vis_dim=16, k_layers=4, c=16, out_c_geo=12, out_c_sem=20,
        nz=16, num_classes=18, use_sem_prior=True, use_bayesian_rev=True,
        use_hi_detail=True, use_sparse_taylor=True, active_thresh=0.01, vbasis=vb,
    ).eval()
    with torch.no_grad():
        net.k_mlp_g[-1].weight.normal_(0, 0.05)
        net.k_mlp_s[-1].weight.normal_(0, 0.05)

    bev_vis = torch.randn(2, 16, 12, 10)
    cmp71 = torch.rand(2, 71, 12, 10)
    cmp71[:, :20, :6, :] = 0.0  # empty-air region
    hist71 = torch.rand(2, 71, 12, 10)

    # 1. EXACT mathematical immunity of z_free (class 17) under arbitrary 2D/temporal semantic corruption!
    cmp_bad = cmp71.clone(); cmp_bad[:, 20:] = torch.randn_like(cmp_bad[:, 20:]) * 50.0
    hist_bad = hist71.clone(); hist_bad[:, 20:] = torch.randn_like(hist_bad[:, 20:]) * 50.0
    y_clean = net(bev_vis, cmp71, hist_compact=hist71)
    y_bad = net(bev_vis, cmp_bad, hist_compact=hist_bad)
    assert (y_clean[..., 17] - y_bad[..., 17]).abs().max().item() == 0.0
    assert (y_clean[..., :17] - y_bad[..., :17]).abs().sum().item() > 0.0

    # 2. Sparse vs dense Taylor exact active-pillar parity (< 1e-5)
    net.use_sparse_taylor = False
    y_dn = net(bev_vis, cmp71, hist_compact=hist71)
    net.use_sparse_taylor = True
    phys_f = cmp71[:, :20].view(2, 4, 5, 12, 10).permute(0, 4, 3, 1, 2)
    act = (phys_f[..., 0].sum(dim=-1) > 0.01) | (phys_f[..., 2].sum(dim=-1) > 0.05)
    assert (y_clean[act] - y_dn[act]).abs().max().item() < 1e-5

    # 3. Single-pass training + p_vg + 4D KinematicTransport end-to-end grads
    net.train()
    calls = {'b1': 0}
    orig_b1 = net.b1.forward
    def _wrap_b1(x):
        calls['b1'] += 1
        return orig_b1(x)
    net.b1.forward = _wrap_b1

    out, aux = net(bev_vis, cmp71, hist_compact=hist71, return_aux=True)
    assert calls['b1'] == 1, f'Expected 1 FPN pass in train, got {calls["b1"]}'
    labels = torch.randint(0, 18, (2, 10, 12, 16))
    mask = torch.ones((2, 10, 12, 16), dtype=torch.bool)
    l_pvg = net.compute_pvg_loss(aux['p_vg_log'], labels, mask)
    kt = sh.KinematicTransport([0.5, 1.0, 1.5, 2.0], 1.0, count=17, maneuver_gamma=1.2, maneuver_deadzone=0.15)
    tr = kt([torch.cat((bev_vis, bev_vis[:, :1]), dim=1) for _ in range(3)],
            [cmp71[:, 20:37].softmax(1) for _ in range(3)])
    loss = torch.nn.functional.cross_entropy(out.reshape(-1, 18), labels.reshape(-1)) + l_pvg + tr.future.square().mean()
    loss.backward()
    for p_t in (net.head_free.weight, net.head_sem.weight, net.p_vg_head.weight,
                net.r_loc.weight, net.r_scene.weight, net.r_temp.weight,
                net.hi_gate_g.weight, net.hi_gate_s.weight, vb.ctrs):
        assert p_t.grad is not None and torch.isfinite(p_t.grad).all()
