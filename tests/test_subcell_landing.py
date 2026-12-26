import pytest
import torch

from tools.eval import audit_subcell_landing as audit


GRID = dict(x=(0., 3., 1.), y=(0., 3., 1.), z=(0., 4., 1.))


def example():
    # Only coarse cell (0,0) intersects the grid. Its four sub-rays sample
    # XY cells (0,0), (0,2), (2,0), (2,2). The central location is (1,1).
    pts = torch.zeros(1, 4, 2, 2, 3)
    pts[..., 0] = torch.tensor([1.5, 5.5])
    pts[..., 1] = torch.tensor([[1.5], [5.5]])
    pts[..., 2] = torch.arange(4).view(1, 4, 1, 1) + .5
    gt = torch.full((3, 3, 4), 17, dtype=torch.uint8)
    return pts, gt, torch.ones_like(gt, dtype=torch.bool)


def table(data):
    counts = {('all', key): value for key, value in audit.frame_counts(data)}
    return {(r['subset'], r['oracle_landing']): r for r in audit.report(counts, 'train')}


def test_depth_specific_locations_and_reverse_control():
    points, gt, mask = example()
    gt[0, 0, 0], gt[0, 2, 1], gt[2, 0, 2], gt[2, 2, 3] = 7, 4, 11, 15
    data = audit.landing(points.expand(2, -1, -1, -1, -1), gt, mask, GRID)
    # Camera identity is part of the key. The two identical images stay separate.
    assert data['n_groups'] == 8
    rows = table(data)
    assert rows['mixed', 'depth_mean']['hits'] == 8
    assert rows['dynamic8', 'depth_mean']['hits'] == 4
    for name in ('center', 'reverse_mean', 'visible_mean'):
        assert rows['all', name]['same_voxel_pct'] == rows['all', name]['visible_class_pct'] == 0.
    for name in ('depth_mean', 'best_quadrant'):
        assert rows['all', name]['same_voxel_pct'] == rows['all', name]['visible_class_pct'] == 100.


def test_same_depth_is_one_shared_location_even_with_several_classes():
    points, gt, mask = example()
    gt[0, 0, 0], gt[0, 2, 0], gt[2, 0, 0], gt[2, 2, 0] = 4, 7, 7, 7
    gt[1, 1, 0] = 7
    rows = table(audit.landing(points, gt, mask, GRID))
    assert rows['all', 'center']['groups'] == 1
    for k in ('center', 'reverse_mean', 'visible_mean', 'depth_mean'):
        assert rows['hits_4', k]['same_voxel_pct'] == rows['hits_4', k]['changed_voxel_pct'] == 0.
        assert rows['hits_4', k]['visible_class_pct'] == 75.
    assert rows['mixed', 'best_quadrant']['same_voxel_pct'] == 25.
    assert rows['mixed', 'best_quadrant']['visible_class_pct'] == 75.


def test_hit_vs_group_weighting_and_ignore_hidden_center():
    points, gt, mask = example()
    gt[0, 0, 0], gt[0, 2, 0], gt[2, 0, 1] = 7, 7, 4
    gt[1, 1, 0] = gt[0, 1, 0] = 7
    mask[1, 1, 0] = False
    rows = table(audit.landing(points, gt, mask, GRID))
    assert rows['all', 'center']['visible_class_pct'] == 0.
    avg = rows['all', 'depth_mean']
    assert (avg['groups'], avg['hits']) == (2, 3)
    assert avg['same_voxel_pct'] == pytest.approx(100. / 3)
    assert avg['group_same_voxel_pct'] == 50.
    assert avg['visible_class_pct'] == 100.
    assert rows['multi_hit', 'depth_mean']['visible_class_pct'] == 100.
    assert rows['multi_hit', 'depth_mean']['same_voxel_pct'] == 0.


def test_no_valid_first_hit_and_outside_grid_labels():
    points, gt, mask = example()
    gt[0, 0, 0] = 4
    mask[0, 0, 0] = False
    gt[0, 0, 1] = 7  # Occluded behind a hidden first hit.
    assert not table(audit.landing(points, gt, mask, GRID))
    cell, label = audit.lookup(torch.tensor([[-.1, .5, 1.5], [.5, .5, .5], [.5, .5, 1.5]]),
                               gt, mask, GRID)
    assert cell.tolist() == [-1, 0, 1] and label.tolist() == [-1, -1, 7]
