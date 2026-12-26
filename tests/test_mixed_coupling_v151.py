"""Metric identities for mixed-support stratification of frozen v9.6 rays."""
import numpy as np
import pytest
import torch

from tools.eval import mixed_coupling_v151 as m


def test_matching_does_not_cross_camera_rows_or_depth_counts():
    mass = np.array([2., 1., 1., 1., 3., 4.])
    moved = mass*np.array([.5, .1, .8, .1, .3, .2])
    count = np.array([2, 2, 1, 2, 4, 5])
    labels = np.array([2, 1, 2, 1, 2, 1])
    result = m.matched(mass, moved, count, labels, 3)
    assert result['matched_mass'] == pytest.approx(1.)
    assert result['matched_mixed'] == pytest.approx(.5)
    assert result['matched_single'] == pytest.approx(.1)


def test_candidate_strata_partition_and_singletons():
    q = torch.zeros(5, 17)
    q[torch.arange(5), [0, 1, 0, 0, 1]] = 1.
    mass = torch.tensor([.1, .2, .3, .4, .2])
    ids = torch.tensor([0, 1, 2, 0, 1])
    labels = np.array([2, 1, 0, 0])
    pair = np.array([True, False, False, False])
    row = m.audit((q, mass, ids, 4, ids, 4), labels, pair, width=4)
    assert row['live'] == 5 and row['rays'] == 3
    assert row['mixed_mass'] == pytest.approx(.5)
    assert row['single_mass'] == pytest.approx(.4)
    assert row['absent_mass'] == pytest.approx(.3)
    assert row['paired_mass'] == pytest.approx(row['mixed_mass'])
    assert row['partition_error'] < 1.e-10
    assert row['max_class_error'] < 1.e-6
    assert row['midpoint_gap'] < 1.e-6


def test_summaries_use_exposure_mass_instead_of_averaging_frame_ratios():
    q = torch.zeros(4, 17)
    q[torch.arange(4), [0, 1, 1, 1]] = 1.
    ids = torch.tensor([0, 1, 0, 1])
    labels = np.array([2, 1])
    pair = np.array([False, False])
    row = m.audit((q, torch.tensor([.25, .25, .25, .25]), ids, 2, ids, 2), labels, pair, width=2)
    total = m.combine([row, row])
    assert total['all_mass'] == pytest.approx(2.)
    assert total['mixed_order_share'] == pytest.approx(1.)
    assert total['mixed_mass_share'] == pytest.approx(.5)
    assert total['matched_mixed_rate'] > total['matched_single_rate']
