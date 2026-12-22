"""Height contrast preserves hard occupancy and exposes its own controls."""
import runpy
from pathlib import Path

import torch

ops = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                         'projects/mmdet3d_plugin/models/model_utils/voxel_contrast.py'))
adjust = ops['reclassify']
project = ops['height_contrast']
overlap = ops['semantic_overlap']


def scene():
    # Two cameras observe the same XY but different heights. Batch 1
    # reverses the classes. Column and voxel storage use opposite XY order.
    points = torch.zeros(2, 2, 5, 1, 1, 3)
    points[..., 0] = 2.5
    points[..., 1] = 1.5
    points[:, 0, ..., 2] = -.5
    points[:, 1, ..., 2] = .5
    depth = torch.zeros(4, 5, 1, 1)
    depth[:, 0] = 1.
    sem = torch.zeros(4, 17, 1, 1)
    sem[[0, 3], 11] = 1.
    sem[[1, 2], 4] = 1.
    column = torch.zeros(2, 17, 2, 3)
    column[:, [4, 11], 1, 2] = 1.
    grid = dict(x=[0, 3, 1], y=[0, 2, 1], z=[-1, 1, 2])
    return points, depth, sem, column, grid, 2


def test_stacked_road_car_and_invariant_free_scores():
    evidence = project(*scene())
    logits = torch.zeros(2, 3, 2, 2, 18)
    logits[..., 4] = 1.
    logits[..., 11] = .9
    logits[1, 2, 1, 1, 17] = 1.01
    gains = torch.ones(17)
    assert torch.equal(adjust(logits, evidence, gains * 0), logits)
    out = adjust(logits, evidence, gains)
    assert out[0, 2, 1].argmax(-1).tolist() == [11, 4]
    assert out[1, 2, 1].argmax(-1).tolist() == [4, 17]
    assert torch.equal(out[..., 17], logits[..., 17])
    assert torch.equal(out[..., :-1].amax(-1), logits[..., :-1].amax(-1))
    assert torch.equal(out[:, :2], logits[:, :2])
    inv = ops['swap_heights'](evidence, 2)
    assert adjust(logits, inv, gains)[0, 2, 1].argmax(-1).tolist() == [4, 11]
    torch.testing.assert_close(ops['swap_heights'](inv, 2)[1], evidence[1])


def test_abstain_on_uniform_depth_same_column_and_outside():
    p, d, s, c, grid, z = scene()
    for points, depth, sem in ((p, d * 0 + .2, s), (p - 100, d, s),
                                (p, d, s.mean(0, keepdim=True).expand_as(s))):
        ids, delta = project(points, depth, sem, c, grid, z)
        assert torch.isfinite(delta).all() and not delta.any()


def test_semantic_calibration_learns_from_current_and_backpropagates():
    p, d, s, c, grid, z = scene()
    for value in (d, s, c):
        value.requires_grad_()
    evidence = project(p, d, s, c, grid, z)
    logits = torch.randn(2, 3, 2, 2, 18, requires_grad=True)
    gain = torch.full((17,), .2, requires_grad=True)
    out = adjust(logits, evidence, gain)
    out.square().sum().backward()
    for value in (d, s, c, gain, logits):
        assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0


def test_overlap_masks_unseen_and_includes_false_positives_on_free():
    target = torch.tensor([4, 17, 255, 4])
    visible = torch.tensor([1, 1, 1, 0])
    a = torch.zeros(4, 18, requires_grad=True)
    b = a.detach().clone()
    b[1, 4] = 10.
    loss = overlap(a, target, visible)
    assert overlap(b, target, visible) > loss
    loss.backward()
    assert not a.grad[2:].any()
    assert a.grad[0, 4] < 0 and a.grad[1, 4] > 0
    assert overlap(a, target, visible * 0) == 0
    assert overlap(a, torch.full_like(target, 17), visible) == 0


def test_one_pass_audit_matches_explicit_swap_and_masks():
    import numpy as np
    import pytest
    root = Path(__file__).resolve().parents[1]
    audit = runpy.run_path(str(root/'tools/eval/check_4d.py'))['VoxelAudit']()
    ev = ops['swap_heights'](project(*scene()), 2)
    scores = torch.randn(2, 3, 2, 2, 18)
    original = scores.argmax(-1).byte()
    sparse = adjust(scores, ev, torch.ones(17), labels_only=original)
    assert torch.equal(sparse, adjust(scores, ev, torch.ones(17)).argmax(-1).byte())
    target = np.array([[[4, 11], [17, 7], [7, 255]]])
    off = np.array([[[7, 11], [17, 7], [4, 4]]])
    full = np.array([[[4, 11], [17, 4], [4, 7]]])
    mask = np.ones_like(target)
    audit.update(target, mask, off, full, off)
    row = audit.report()
    assert (row['changed'], row['fixed'], row['hurt']) == (2, 1, 1)
    assert row['mixed_columns']['full']['miou'] == 100.
    assert row['all']['full']['vru'] < 100.
    with pytest.raises(ValueError):
        audit.update(target, mask, off, full * 0, off)
