"""CPU checks of TL/BL/TR/BR alignment and common first-hit scoring."""
import torch

from tools.eval import audit_predicted_landing as audit


def test_offsets_axes_and_tie_retention():
    # Four rays, each deterministically assigned to a different quadrant.
    logits = (torch.eye(4)*100).view(1, 4, 1, 1, 4).expand(1, 4, 2, 1, 4)
    dp = torch.full((1, 2, 1, 4), .5)
    shift, mean, kept = audit.offsets(logits, dp)
    expected = torch.tensor([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
    torch.testing.assert_close(shift[0, 0, 0], expected)
    torch.testing.assert_close(mean[0, 0], expected)
    assert kept[:, 0].all() and not kept[:, 1].any()
    assert not audit.offsets(torch.zeros_like(logits), dp)[0].any()


def scene():
    # The first camera cell is centred on (2,2). A quarter-stride shift
    # changes each axis by exactly one voxel. Other cells contain no GT.
    points = torch.zeros(1, 2, 2, 2, 3)
    points[..., 0] = torch.tensor([2., 6.])
    points[..., 1] = torch.tensor([[2.], [6.]])
    points[..., 2] = torch.tensor([.5, 1.5]).view(1, 2, 1, 1)
    grid = dict(x=(0.,8.,1.), y=(0.,8.,1.), z=(0.,2.,1.))
    labels = torch.full((8, 8, 2), 17)
    labels[1, 1, 0], labels[3, 3, 1] = 4, 7
    visible = torch.ones_like(labels, dtype=torch.bool)
    logits = torch.zeros(1, 4, 2, 2, 2)
    logits[:, 0, 0] = 100
    logits[:, 3, 1] = 100
    dp = torch.tensor([.75, .25]).view(1, 2, 1, 1).expand(1, 2, 2, 2)
    return points, labels, visible, grid, audit.offsets(logits, dp)


def test_true_depth_mean_and_shared_denominators():
    points, labels, visible, grid, prediction = scene()
    shift, mean, _ = prediction
    torch.testing.assert_close(mean, torch.full_like(mean, -.5))
    target = audit.targets(points, labels, visible, grid)
    result = dict(audit.counts(prediction, target, labels, visible, grid))
    table = result['all', 'all', 'all']
    assert table[:, 0].tolist() == [2, 2, 2, 2]
    assert table[:, 2].tolist() == table[:, 3].tolist() == [0, 2, 0, 1]
    assert (result['paired', 'all', 'all'] == table).all()
    assert result['mixed', 'retained', 'car'][1].tolist() == [1, 1, 1, 1]
    assert not result['mixed', 'retained', 'pedestrian'].any()
    # Switching the sign interchanges the two directional hypotheses.
    reverse = (-shift, mean, prediction[2])
    table2 = dict(audit.counts(reverse, target, labels, visible, grid))
    assert (table2['all', 'all', 'all'] == table[[0, 2, 1, 3]]).all()


def test_same_label_different_voxel_invisible_and_outside_misses():
    points, labels, visible, grid, prediction = scene()
    labels[2, 2, 0] = 4
    labels[2, 2, 1] = 7
    visible[2, 2, 1] = False
    target = audit.targets(points, labels, visible, grid)
    stats = dict(audit.counts(prediction, target, labels, visible, grid))
    assert stats['all', 'all', 'all'][0].tolist() == [2, 1, 1, 0]
    xyz = torch.tensor([[0.,0.,0.], [-.01,1.,1.], [8.,0.,0.], [1.,2.,2.]])
    assert audit.voxel(xyz, grid, labels.shape).tolist() == [0,-1,-1,-1]


def test_same_depth_two_classes_are_mixed_but_not_paired():
    points, labels, visible, grid, prediction = scene()
    labels[3, 3, 0] = 7
    target = audit.targets(points, labels, visible, grid)
    stats = dict(audit.counts(prediction, target, labels, visible, grid))
    assert stats['mixed', 'all', 'all'][0, 0] == 2
    assert not stats['paired', 'all', 'all'].any()
