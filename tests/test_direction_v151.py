"""A frozen-support target can score a real swap and cannot see a pruned bin."""
import pytest
import torch

from tools.eval import direction_v151 as d


def test_order_direction_credits_true_depth_class_pairing_and_scales_by_quadrant():
    # Two supported classes at different depths of one pixel. The second
    # pixel's sole visible target is pruned and must receive zero score.
    p = torch.tensor([0, 0, 1])
    mass = torch.tensor([.25, .50, .50])
    bins = torch.tensor([1, 2, 0])
    q = torch.eye(17)[[3, 7, 4]]
    pred = dict(clean=q, rank=q, reverse=q[[1, 0, 2]], ray=(q+q[[1, 0, 2]])/2)
    hits = (torch.tensor([[1, 2], [2, 1], [1, 0], [0, 0]]),
            torch.tensor([[3, 4], [7, -1], [3, -1], [-1, -1]]))
    pairs = torch.tensor([[0, 1, 2, 3, 7]])
    row = d.credit(pred, p, mass, bins, hits, pairs, 3)
    assert row['single_cells'] == row['mixed_cells'] == row['live_pairs'] == 1
    assert row['mixed_rank'] == pytest.approx(1/3)
    assert row['mixed_reverse'] == row['single_rank'] == 0.
    assert row['rank_margin'] == pytest.approx(1.)
    assert row['reverse_margin'] == pytest.approx(-1.)
    assert row['ray_tie'] == 1
    assert row['single_admitted'] == 0.


def test_one_sided_pruning_removes_the_pair():
    q = torch.eye(17)[[3]]
    pred = {mode: q for mode in d.check.MODES}
    hits = torch.tensor([[1], [2]]), torch.tensor([[3], [7]])
    row = d.credit(pred, torch.tensor([0]), torch.tensor([.5]), torch.tensor([1]),
                   hits, torch.tensor([[0, 1, 2, 3, 7]]), 3)
    assert row['live_pairs'] == 0 and row['pairs'] == 1
    assert row['mixed_rank'] == pytest.approx(.25)
    assert d.pool([row])['rank_positive_rate'] is None
