"""Spatial pairing audits must not confuse a constant label with recognition."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pytest
import torch


vis = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                           'tools/eval/audit_strip_visibility.py')))
pairs = vis.pairs


@pytest.mark.parametrize('case', pairs.CASES)
def test_strip_is_only_a_semantic_intervention(case):
    start = pairs.plan.test.start
    ids = range(start, start+2)
    reference = pairs.observed(ids, 'bend', 'directional', 'normal')
    edited = pairs.observed(ids, case, 'directional', 'normal')
    rows, group = pairs.targets(reference, edited, case, ids)
    independent = np.stack([vis.audit(n, case)[:, 0] for n in ids])
    np.testing.assert_array_equal(torch.bincount(group, minlength=4).reshape(2, 2), independent)
    assert len(rows) > 0
    for setting in ('semantic', 'depth', 'both'):
        other = pairs.observed(ids, case, 'directional', setting)
        assert torch.equal(other.col, edited.col) and torch.equal(other.target, edited.target)
        assert not torch.equal(other.features, edited.features)
        assert torch.equal(other.features[:, :2], edited.features[:, :2]) == (setting == 'semantic')
    with pytest.raises(ValueError):
        pairs.observed(ids, case, 'directional', 'invalid')


def test_correct_after_edit_can_be_a_constant_guess():
    class ConstantWalk:
        offsets = torch.arange(-4, 5)

        def __call__(self, data, pos):
            pred = torch.zeros(len(pos), 18)
            pred[:, 13] = 1.
            return pred
    inputs = SimpleNamespace(col=torch.tensor([5, 6]), features=torch.zeros(12, 2), counts=[2])
    pos = torch.arange(2)
    result = pairs.score(ConstantWalk(), inputs, inputs, pos, pos)
    counts = dict(zip(pairs.FIELDS, result.sum((0, 1))))
    assert counts['both'] == counts['patch_changed'] == 0
    assert counts['walk_after'] == counts['always_walk'] == counts['n'] == 2


def test_occlusion_follows_height_and_distance(monkeypatch):
    monkeypatch.setitem(vis.occluded.__globals__, 'sim', SimpleNamespace(
        objects=lambda _: [(1, 2., .9, 1., 7., 0.)]))
    # Ray to 10m hits low box, ray to 20m passes over it.
    hidden = vis.occluded(np.array([0., 0., 0., 4.]), np.array([10., 20., 5., 10.]), 0)
    assert hidden.tolist() == [True, False, False, False]
