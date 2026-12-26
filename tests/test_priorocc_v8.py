import torch
import pytest
import torch.nn.functional as F
from tools.eval import eval_real_nuscenes_v7 as b


def test_subcell_pairs_keep_different_surface_labels_and_assign_no_loss_on_empty():
    from tools.eval.priorocc_surface_pairs import surface_pairs, pair_loss
    grid = dict(x=(0., 2., 1.), y=(0., 2., 1.), z=(0., 1., 1.))
    pts = torch.zeros(1, 2, 2, 2, 3)
    pts[..., 0] = torch.tensor([1., 3.])
    pts[:, 1, :, :, 1] = 1.
    gt = torch.tensor([7, 17, 17, 15]).view(2, 2, 1)
    visible = torch.ones_like(gt, dtype=torch.bool)
    pairs = surface_pairs(pts, gt, visible, grid)
    assert sorted(pairs.tolist()) == [[0, 0, 1, 7, 15]] * 4 + [[2, 0, 1, 7, 15]] * 4
    empty = surface_pairs(pts, gt, ~visible, grid)
    assert empty.shape == (0, 5)
    u = torch.randn(8, 2, requires_grad=True)
    v = torch.randn(4, 2, 17, requires_grad=True)
    m = b.pv7.JointEnergyLifterV7(6,17,2)
    loss = pair_loss((None, None, u, v, m), empty, 2, 4)
    assert loss.item() == 0
    loss.backward()
    assert u.grad.count_nonzero() == v.grad.count_nonzero() == 0


def test_first_hits_exclude_an_invisible_foreground_not_replace_it_by_background():
    from tools.eval.priorocc_surface_pairs import first_hit
    xyz = torch.zeros(1, 3, 1, 2, 3)
    xyz[0, :, 0, :, 0] = torch.arange(3)[:, None]
    xyz[0, 0, 0, 1, 0] = -.01
    gt = torch.tensor([7, 17, 15]).view(3, 1, 1)
    valid = torch.tensor([False, True, True]).view_as(gt)
    grid = dict(x=(0., 3., 1.), y=(0., 1., 1.), z=(0., 1., 1.))
    depth, label = first_hit(xyz, gt, valid, grid)
    assert label.flatten().tolist() == [-1, 15]
    assert depth.flatten().tolist() == [0, 2]
    gt.fill_(17)
    assert (first_hit(xyz, gt, valid, grid)[1] == -1).all()


def test_crossed_log_odds_cancel_class_depth_biases_with_multiple_views():
    from tools.eval.priorocc_surface_pairs import assignment_margin
    torch.manual_seed(88)
    u = torch.randn(2, 4, 6, 2, requires_grad=True)
    v = torch.randn(2, 6, 2, 17, requires_grad=True)
    gain = torch.tensor(1.5, requires_grad=True)
    pairs = torch.tensor([[0, 1, 2, 7, 15], [9, 0, 3, 10, 11], [11, 3, 1, 4, 15]])
    margin = assignment_margin(u.reshape(-1, 2), v.reshape(-1, 2, 17), gain, pairs, 4, 6)
    e = gain * torch.einsum('ndhr,nhrc->nhdc', u, v)
    e = e + torch.randn(2, 6, 4, 1) + torch.randn(2, 6, 1, 17)
    p = F.log_softmax(e.flatten(2), -1).reshape(-1, 4, 17)
    i, a, z, c, k = pairs.T
    torch.testing.assert_close(margin, p[i, a, c]+p[i, z, k]-p[i, a, k]-p[i, z, c])
    flipped = pairs[:, [0, 1, 2, 4, 3]]
    opposite = assignment_margin(u.reshape(-1, 2), v.reshape(-1, 2, 17), gain, flipped, 4, 6)
    torch.testing.assert_close(opposite, -margin)
    F.softplus(-margin).mean().backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0 for p in (u, v, gain))


def test_single_frame_student_has_no_prior_gate_or_history_and_uses_current_semantics(monkeypatch):
    monkeypatch.setattr(b, 'GRID_CFG', dict(x=(-4.,4.,1.), y=(-4.,4.,1.), z=(-1.,5.4,.4)))
    torch.manual_seed(8)
    m = b.RealV7BenchModel('Real_v8_pair', torch.randn(152,256,1,1)*.02, torch.zeros(152))
    assert not hasattr(m.net, 'r_scene') and not hasattr(m.lifter, 'beta_p')
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*2
    m.eval()
    with torch.no_grad():
        pred, _, _, history = m.forward_frame(x, None, xyz)
        assert history is None
        with pytest.raises(ValueError, match='Single-frame'):
            m.forward_frame(x, torch.rand(2,17,3,4), xyz)
        torch.testing.assert_close(pred, m(x, xyz))
        before = pred.clone()
        m.lifter.s_vis.bias[7].add_(5.)
        assert not torch.allclose(before, m(x, xyz))
    m.train()
    y, d, aux, state = m.forward_frame(x, None, xyz, return_aux=True)
    assert state is None
    assert y.shape == (1,8,8,16,18)
    (y.square().mean() + aux['p_vg_log'].square().mean() + d.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_live_pairs_need_both_bins_inside_the_volume_and_above_threshold():
    from tools.eval.diagnose_priorocc_v8 import both_live
    p = torch.tensor([.45,.45,.1]).view(1,3,1,1)
    xyz = torch.zeros(1,3,1,1,3)
    pairs = torch.tensor([[0,0,1,7,15], [0,0,2,7,4]])
    assert both_live(p, xyz, pairs, b.GRID_CFG).tolist() == [True, False]
    xyz[0,1,0,0,0] = 40.
    assert not both_live(p, xyz, pairs, b.GRID_CFG).any()


def test_deployment_manifest_needs_only_calibration_and_rgb(tmp_path):
    import json
    from PIL import Image
    from tools.eval.predict_priorocc_v8 import camera_inputs
    path = tmp_path / 'views.json'
    Image.new('RGB', (352, 128)).save(tmp_path / 'view.png')
    camera = dict(img_path='view.png', K=torch.eye(3).tolist(), s2e=torch.eye(4).tolist())
    path.write_text(json.dumps(dict(cams=[camera] * 6)))
    record, pose, k = camera_inputs(path)
    assert len(record['cams']) == 6 and pose.shape == (6, 4, 4)
    assert k[0,0,0] == k[0,1,1] == 2
    path.write_text(json.dumps(dict(cams=[camera] * 5)))
    with pytest.raises(ValueError):
        camera_inputs(path)


def test_quantile_order_margin_is_exact_pool_log_odds_even_for_reverse_pairs():
    from tools.eval.priorocc_surface_pairs import order_margin
    torch.manual_seed(19)
    v = torch.randn(5, 2, 17, requires_grad=True)
    gain = torch.tensor(1.7, requires_grad=True)
    pairs = torch.tensor([[0,3,8,2,4],[2,8,1,7,4],[4,1,2,11,15]])
    margin = order_margin(v, gain, pairs)
    p = torch.randn(5,17).softmax(-1)
    a = (gain*(v[:,0]-v[:,1])).sigmoid()
    pn, pf = [F.normalize(x,p=1,dim=1).log() for x in (p*a,p*(1-a))]
    i, da, db, ca, cb = pairs.T
    expected = (pn[i,ca]-pf[i,ca]-pn[i,cb]+pf[i,cb])*(db-da).sign()
    torch.testing.assert_close(margin, expected)
    torch.testing.assert_close(order_margin(v,gain,pairs[:,[0,2,1,4,3]]),margin)
    F.softplus(-margin).mean().backward()
    assert gain.grad.abs() > 0 and v.grad.abs().sum() > 0


def test_v82_reuses_v73_inference_and_history():
    args = torch.randn(152,256,1,1),torch.zeros(152)
    torch.manual_seed(20)
    ref = b.RealV7BenchModel('Real_v73_conditional', *args)
    torch.manual_seed(20)
    new = b.RealV7BenchModel('Real_v82_order', *args)
    assert not new.student and new.net.use_bayesian_rev
    assert type(ref.lifter) == type(new.lifter)
    torch.testing.assert_close(ref.state_dict(),new.state_dict())
