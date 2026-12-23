"""Sparse pixel supervision uses measured foreground and visible XYZ only."""
from pathlib import Path
import runpy
from types import SimpleNamespace as NS

import torch

PLUGIN = Path(__file__).resolve().parents[1] / 'projects/mmdet3d_plugin'
prior = NS(**runpy.run_path(str(PLUGIN / 'models/model_utils/prior_supervision.py')))
ray = NS(**runpy.run_path(str(PLUGIN / 'models/model_utils/ray_coupling.py')))
surf = NS(**runpy.run_path(str(PLUGIN / 'datasets/pipelines/surface_targets.py')))


def test_links_follow_raw_pixel_visibility_even_with_an_unknown_patch_winner():
    points = torch.tensor([[0., 0., 1.5], [0., 0., 2.5], [1., 0., 4.],
                           [0., 1., 3.], [0., 1., 3.5], [1., 1., 6.]])
    labels = torch.tensor([255, 15, 7, 4, 15, 6])
    ids = torch.arange(len(points))
    args = ((2, 2), 2, [1., 6., .5])
    _, winner = surf.nearest_surface(points, labels, *args, ids)
    links = torch.full((2, 2), -1, dtype=torch.int32)
    pairs = surf.surface_pairs(points, labels, ids, winner, *args, pixel_links=links)
    assert (pairs == -1).all()
    assert links.tolist() == [[-1, 26], [34, -1]]


def test_depth_specific_weight_invariant_to_permutation_and_class_id():
    cell = torch.arange(2).repeat_interleave(8)
    depth = torch.ones_like(cell)
    depth[0] = 0
    label = torch.tensor([7] + [15]*7).repeat(2)
    w = prior.correspondence_weights(cell, depth, label, 2, 2)
    torch.testing.assert_close(w, torch.tensor([.5]+[.5/7]*7+[1/8]*8))
    order = torch.arange(15, -1, -1)
    v = prior.correspondence_weights(cell[order], 1-depth[order], 16-label[order], 2, 2)
    torch.testing.assert_close(w[order], v)


def test_actual_voxel_and_paired_depth_receive_gradients():
    seg = torch.zeros(2, 17, 1, 1, requires_grad=True)
    # Break exact symmetry so the two correct hits do not cancel depth gradients.
    depth = torch.tensor([[.3, -.1], [0., 0.]]).view(2, 2, 1, 1).requires_grad_()
    order = torch.zeros_like(seg)
    order[:, 7], order[:, 15] = -1., 1.
    order.requires_grad_()
    ab = ray.ordered_split(depth.softmax(1), seg.softmax(1), order)
    labels = torch.tensor([[7, 15, 4], [7, 17, 255]]).view(2, 3, 1, 1)
    visible = torch.ones_like(labels)
    visible[0, 2] = 0
    vol = torch.zeros(*labels.shape, 18, requires_grad=True)
    links = torch.tensor([[0, 3, 4], [-1, 3, 4]], dtype=torch.int32).view(2, 1, 1, 3)
    def score(links):
        return prior.linked_surfaces(seg, ab, vol, labels, visible, links)
    (im, mask), loss = score(links)
    (uniform, _), joint = prior.linked_surfaces(seg, ab, vol, labels, visible, links, uniform=True)
    torch.testing.assert_close(uniform, im)
    torch.testing.assert_close(joint, loss)
    (bad, _), wrong = score(torch.where(links >= 0, links ^ 1, links))
    assert mask.flatten().tolist() == [True, False]
    assert im.sum() < bad.sum() and loss < wrong
    (loss + im.sum()).backward()
    for x in (seg, depth, order, vol):
        assert torch.isfinite(x.grad).all() and x.grad[0].abs().sum() > 0
        assert not x.grad[1].any()
    assert vol.grad[0, 0, 0, 0, 7] < 0 and vol.grad[0, 1, 0, 0, 15] < 0
    assert not vol.grad[0, 2].any()
    (values, active), empty = score(torch.full_like(links, -1))
    assert empty == 0 and not active.any() and not values.any()
    teacher = torch.full_like(mask, 11, dtype=torch.long)
    unknown = torch.full_like(teacher, 255)
    weak = prior.surface_ce(seg, unknown, teacher)
    torch.testing.assert_close(prior.surface_ce(seg, unknown, teacher, linked=(values, active)), weak)
    torch.testing.assert_close(prior.surface_ce(seg, unknown, teacher, linked=(im, mask)),
                               (im.sum() + weak)/2)
