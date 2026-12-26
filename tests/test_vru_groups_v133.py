"""Boundary cases for the final three-way diagnostic and its label-only ceiling."""
from itertools import product

import numpy as np
import pytest

from tools.eval import vru_groups_v133 as u


def test_reordering_keeps_outside_scores_and_every_heavy_and_car_winner():
    rng = np.random.default_rng(31)
    base = rng.dirichlet(np.ones(17), size=400).astype(np.float32)
    candidate = rng.dirichlet(np.ones(17), size=400).astype(np.float32)
    base[0] = 0
    base[0, [3, 7]] = .5
    out = u.reorder(base, candidate)
    np.testing.assert_array_equal(base[0], out[0])
    np.testing.assert_array_equal(out[:, u.v.OTHER], base[:, u.v.OTHER])
    np.testing.assert_array_equal(np.sort(out, axis=1), np.sort(base, axis=1))
    changed = out.argmax(1) != base.argmax(1)
    assert changed.any() and np.isin(base.argmax(1)[changed], u.v.VRU).all()
    assert np.isin(out.argmax(1)[changed], u.v.VRU).all()
    static = u.reorder(base, None)
    wins = np.isin(base.argmax(1), u.v.VRU)
    assert (static.argmax(1)[wins] == 7).all()


def test_ceiling_matches_exhaustive_search_and_counts_unreachable_cells():
    y = np.array([1., 0., .25, 1./3, .5, .75, 1., 1.], dtype=np.float64)
    prior = np.array([7, 7, 2, 6, 7, 6, 4, 3])
    expected = 0.
    for choices in product((False, True), repeat=6):
        selected = np.array(choices)
        tp = y[:6][selected].sum()
        expected = max(expected, tp/(y.sum()+selected.sum()-tp))
    outcome = u.opportunity(y, prior)
    assert outcome['upper_iou'] == pytest.approx(expected)
    assert outcome['unreachable'] == 2. and outcome['eligible'] == 6
    assert outcome['missed_in_group'] == pytest.approx(.25+1./3+.75)
    assert u.opportunity(y, np.full_like(prior, 4))['upper_iou'] == 0.
    assert u.opportunity(0.*y, prior)['upper_iou'] is None
