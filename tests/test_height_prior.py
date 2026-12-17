"""Static cross-camera tests with no training files or framework import."""
import runpy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
height = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/models/model_utils/height_prior.py'))
posterior = height['height_posterior']


def fixture():
    # Three views. The last two see road near z=0 and facade near z=3.
    z = torch.zeros(1, 3, 2, 1, 100)
    z[:, :, 1] = 3.
    d = torch.full((3, 2, 1, 100), .5)
    d[1:, :, :, :50] = torch.tensor([1., 0.])[None, :, None, None]
    d[1:, :, :, 50:] = torch.tensor([0., 1.])[None, :, None, None]
    s = torch.zeros(3, 17, 1, 100)
    s[:, 11, :, :50] = 1.
    s[:, 15, :, 50:] = 1.
    return d, s, z


def test_other_cameras_resolve_tied_depth_by_semantic_class():
    d, s, z = fixture()
    q = posterior(d, s, z, (-1, 5.4), .8)
    assert q[0, 0, 0, 0] > .6 and q[0, 0, 0, 80] < .4
    torch.testing.assert_close(q.sum(1), torch.ones_like(d[:, 0]))
    assert torch.isfinite(q).all()
    assert (q[d == 0] == 0).all()
    pooled = posterior(d, s, z, (-1, 5.4), .8, anonymous=True)
    torch.testing.assert_close(pooled[0], d[0])


def test_no_self_vote_no_reference_and_no_batch_leak():
    d, s, z = fixture()
    # Other cameras see unrelated classes. The query cannot confirm itself.
    s[1:] = 0
    s[1:, 4] = 1.
    torch.testing.assert_close(posterior(d, s, z, (-1, 5.4), .8), d)
    torch.testing.assert_close(posterior(d[:1], s[:1], z[:, :1], (-1, 5.4), .8), d[:1])
    d2, s2, z2 = fixture()
    q = posterior(torch.cat([d, d2]), torch.cat([s, s2]), torch.cat([z, z2]), (-1, 5.4), .8)
    torch.testing.assert_close(q[:3], d)
    assert q[3, 0, 0, 0] > .6
    torch.testing.assert_close(posterior(d, s2, z + 20., (-1, 5.4), .8), d)


def test_query_gradients_without_cross_camera_feedback():
    d, s, z = fixture()
    d.requires_grad_()
    logits = (4 * s).requires_grad_()
    q = posterior(d, logits.softmax(1), z, (-1, 5.4), .8)
    q[0, 0, 0, 0].backward()
    for grad in (logits.grad, d.grad):
        assert grad[0].abs().sum() > 0 and torch.isfinite(grad).all()
        assert grad[1:].count_nonzero() == 0


def test_static_gate_detects_static_regression_even_when_overall_improves():
    study = runpy.run_path(str(ROOT / 'tools/eval/check_4d.py'))['static_study']
    base = dict(anchors='a', samples=4818, forecast_history=True, params=17,
                scores=[[5.] * 17] * 4)
    improved = dict(base, scores=[[6.] * 17] * 4)
    bad = dict(base, scores=[[9.] * 11 + [4.] * 6] * 4)
    assert study(dict(ep10=base, v2=base, height=improved))
    assert not study(dict(ep10=base, v2=base, height=bad))


def test_same_nearest_return_carries_label_and_xyz():
    module = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/datasets/pipelines/surface_targets.py'))
    grid = dict(x=[-1, 1, 1], y=[-1, 1, 1], z=[0, 2, 2])
    labels = torch.full((2, 2, 2), 17)
    labels[1, 0, 0], labels[1, 0, 1] = 11, 15
    points = torch.tensor([[.5, -.5, .5], [.5, -.5, 1.5]])
    classes, idx = module['point_classes'](points, torch.eye(4), torch.eye(3), labels,
                                           torch.ones_like(labels), grid, return_index=True)
    uvd = torch.tensor([[1., 0., 10.], [2., 3., 9.]])
    surface, voxel = module['nearest_surface'](uvd, classes, (16, 32), 16, [1, 45], idx)
    assert surface.tolist() == [[15, 255]]
    assert voxel.tolist() == [[5, -1]]


def test_static_loss_trains_only_hit_height_and_favors_weaker_view():
    loss = runpy.run_path(str(ROOT / 'projects/mmdet3d_plugin/models/model_utils/prior_supervision.py'))['static_surface_loss']
    seg = torch.zeros(1, 17, 1, 2)
    seg[:, 11] = 5
    seg.requires_grad_()
    logits = torch.zeros(1, 1, 1, 2, 18, requires_grad=True)
    labels = torch.tensor([[[[11, 4]]]])
    idx = torch.tensor([[[[1, 0]]]])
    v = loss(seg, logits, labels, idx)
    v.backward()
    assert logits.grad[0, 0, 0, 1, 11] < seg.grad[0, 11, 0, 0] < 0.
    assert not logits.grad[..., 0, :].count_nonzero()
    assert not seg.grad[..., 1].count_nonzero()
    assert loss(seg, logits, labels, idx.fill_(-1)) == 0
