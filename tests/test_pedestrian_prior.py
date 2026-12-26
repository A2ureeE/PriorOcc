import numpy as np
import pytest
import torch

from tools.eval import audit_pedestrian_prior as audit


def test_nearest_xy_uses_visible_pedestrian_and_not_other_hit():
    grid = dict(x=(0., 4., 1.), y=(0., 4., 1.), z=(0., 1., 1.))
    points = torch.zeros(1, 2, 2, 2, 3)
    points[..., 0] = torch.tensor([1., 3.])
    points[:, :, 0, :, 1] = 1.
    points[:, :, 1, :, 1] = 3.
    gt = torch.full((4, 4, 1), 17)
    gt[0, 0] = 4
    gt[1, 0] = gt[1, 1] = gt[2, 2] = 7
    visible = torch.ones_like(gt, dtype=torch.bool)
    visible[2, 2] = False
    label, radius = audit.first_surfaces(points, gt, visible, grid)
    np.testing.assert_array_equal(label[0], [4, -1, 7, 7])
    assert radius[0] == pytest.approx(np.hypot(1.5, .5))
    assert np.isinf(radius[1:]).all()


def test_cell_recall_weighted_recall_and_product_decomposition():
    old, new = np.zeros((2, 17)), np.zeros((2, 17))
    old[:, [7, 4, 13]] = [[.6, .2, .2], [.3, .5, .2]]
    new[:, [7, 4, 13]] = [[.3, .1, .6], [.6, .2, .2]]
    labels = np.array([[7, 7, 7, 7], [7, 4, 4, 4]])
    row = audit.scores(old, new, np.array([1., .25]), labels)
    assert row['lost_from_plain'] == row['gained_from_plain'] == 1
    assert row['lost_to_sidewalk'] == row['gained_from_car'] == 1
    assert row['lost_to_other_visible'] == 0
    assert row['recall_pct'] == 50 and row['mass_recall_pct'] == 20
    assert row['delta_via_movable'] == pytest.approx(-.15)
    assert row['delta_via_share'] == pytest.approx(.15)
    assert row['delta_p_ped'] == pytest.approx(0.)


def test_grouping_omits_unknown_cells_and_counts_nonpedestrian_false_positives():
    labels = np.array([[7, -1, 7, -1], [7, 4, 4, -1], [-1]*4, [4]*4])
    radius = np.array([19.99, 20., np.inf, np.inf])
    p = np.eye(17)[[7, 4, 7, 7]]
    preds = {(name, seed): p for name in audit.MODELS for seed in audit.SEEDS}
    frame = audit.select(labels, radius, preds)
    rows = list(audit.summarize('all', [frame]))
    expanded = audit.MODELS + ('Real_v109_guard',)
    values = {(name,seed):p for name in expanded for seed in audit.SEEDS}
    extra = list(audit.summarize('all',[audit.select(labels,radius,values)],expanded))
    assert {r['model'] for r in extra}==set(expanded)
    first = rows[0]
    assert first['nonped_cells'] == first['nonped_as_ped'] == first['top1'] == 1
    assert first['cells'] == 2 and first['precision_any_ped_pct'] == 50
    assert first['mass_recall_pct'] == pytest.approx(75.)
    assert {(x['group'], x['range_xy_m']) for x in rows
            if x['group'] != 'all' and x['range_xy_m'] != 'all'} == {
                ('pure', '0-20'), ('mixed', '20-40')}
    assert all(x['nonped_as_ped'] is None for x in rows if x['group'] != 'all')
    with pytest.raises(ValueError, match='ranges'):
        audit.select(labels, np.zeros(4), preds)
