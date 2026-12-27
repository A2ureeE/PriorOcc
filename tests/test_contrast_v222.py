"""Teacher-control identities and finite differences before accessing train data."""
from types import SimpleNamespace
from unittest.mock import patch
import torch

from tools.eval import contrast_v222 as op

a = op.a


def artificial():
    torch.manual_seed(222)
    pixel = torch.tensor([0, 2, 2, 0, 0, 1, 2])
    mass = torch.rand(len(pixel))+.1
    q = torch.randn(len(pixel), 17).softmax(-1)
    teacher = torch.randn(len(pixel), 18).softmax(-1)
    return a.Points(q, mass, pixel, 3, pixel, torch.zeros(len(pixel), 3)), teacher


def test_identical_classes_under_different_gates_have_zero_contrast():
    points, t = artificial()
    g = torch.rand(len(t), 1)
    t[:, :17] = g*torch.randn(3, 17).softmax(-1)[points.pixel]
    t[:, 17:] = 1.-g
    modes, info = op.targets(points, t)
    torch.testing.assert_close(modes['paired'], modes['flat'])
    for key in ('contrast', 'reverse'):
        torch.testing.assert_close(modes[key], points.q)
        assert info[key]['changed'] < 1.e-6
    assert info['paired']['changed'] > 1.e-3


def test_orthogonal_ratio_control_and_balanced_singleton():
    points, t = artificial()
    q, pixel = points.q, points.pixel
    modes, details = op.targets(points, t)
    w = a.weights(points)
    pair = a.mix(q, t[:, :17], w, pixel, 3, False)
    flat = a.mix(q, t[:, :17], w, pixel, 3, True)
    for key, positive, negative in (('contrast', pair, flat), ('reverse', flat, pair)):
        torch.testing.assert_close(modes[key][pixel == 1], q[pixel == 1])
        torch.testing.assert_close(a.summed(w*modes[key], pixel, 3), a.summed(w*q, pixel, 3))
        assert details[key]['changed'] > 0.
        raw = q*positive/negative
        def odds(x):
            return x[1, 4].log()+x[2, 3].log()-x[1, 3].log()-x[2, 4].log()
        torch.testing.assert_close(odds(raw)-odds(q), odds(positive)-odds(negative))


def test_direction_matches_shared_tanh_heads_including_depth():
    torch.manual_seed(221)
    with patch.object(a, 'D', 4), patch.object(a, 'HW', 2):
        layer = SimpleNamespace(rank=2, visual_marginal=True,
                                u_head=torch.nn.Conv2d(3, 8, 1), v_head=torch.nn.Conv2d(3, 34, 1),
                                j_scale=torch.tensor(.9, requires_grad=True), scale_d=torch.tensor(1.4))
        params = op.parameters(layer)
        raw = torch.randn(6, 7, 1, 2)
        x = raw[:, 4:]
        sv = torch.randn(6, 17, 1, 2)
        u = layer.u_head(x).tanh().view(6, 2, 4, 2).permute(0, 2, 3, 1)
        v = layer.v_head(x).tanh().view(6, 2, 17, 2).permute(0, 3, 1, 2)
        weights = sv.softmax(1).permute(0, 2, 3, 1).reshape(6, 2, 1, 17)
        expectation = (v*weights).sum(-1)
        dp = (raw[:, :4]+layer.scale_d*(u*expectation[:, None]).sum(-1)[:, :, None]).softmax(1)
        uf, vf = u.reshape(-1, 2), v.reshape(-1, 2, 17)
        pix = torch.arange(12).repeat_interleave(4)
        depth = torch.arange(4).repeat(12)
        pos = (pix//2*4+depth)*2+pix%2
        q = (sv.movedim(1, -1).reshape(12, 17)[pix]+layer.j_scale*torch.bmm(
            uf[pos, None], vf[pix]).squeeze(1)).softmax(-1)
        p = a.Points(q, dp.detach().flatten()[pos], pix, 12, depth, torch.zeros(len(pix), 3))
        pack = (sv, None, uf, vf, layer)
        table, _ = op.targets(p, torch.randn(len(q), 18).softmax(-1))
        grad, score = op.project_gradient(pack, p, table['contrast'], params)
        gt = torch.arange(len(pix)), depth, torch.arange(len(q))%17, 1, 2, 3, 4
        true_grad = op.gradient(-q[gt[0], gt[2]].log().mean(), params)
        response = op.marginal_response(pack, p, dp, raw, grad, gt)
        assert response['depth_tv'] > 0 and response['marginal_total'] > 0 and score > 0
        assert abs(response['surface_log']-float(grad@true_grad/grad.norm())) < 1.e-5
