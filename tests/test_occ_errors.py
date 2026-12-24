"""Check spatial and semantic error accounting on hand-labeled voxels."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


def load(name):
    path = Path(__file__).resolve().parents[1]/'tools'/'eval'/f'{name}.py'
    return SimpleNamespace(**runpy.run_path(str(path)))


errors = load('audit_occ_errors')
trace = load('trace_class_ownership')


def test_class_error_and_empty_error_are_separate_from_spatial_bins():
    # At center, a pedestrian is missing. A false pedestrian sits one cell
    # left. A road cell to the right is confused with sidewalk.
    col = torch.tensor([4*(errors.s.NY+2)+j for j in (3, 4, 5)])
    lvl = torch.zeros_like(col)
    truth, pred = torch.tensor([17, 7, 11]), torch.tensor([7, 17, 13])
    uncertain = torch.tensor([False, True, False])
    row = SimpleNamespace(position=torch.tensor([[1, 2]]))
    counts, fp = errors.count_scene(col, lvl, truth, pred, uncertain, row, truth == 11)
    np.testing.assert_array_equal(counts[:, 0], counts[:, 1:].sum(1))
    np.testing.assert_array_equal(counts[0, 0, :5], [2, 0, 1, 1, 1])
    np.testing.assert_array_equal(counts[0, 1, :4], [2, 0, 1, 1])
    np.testing.assert_array_equal(counts[3, 0, 6:10], [0, 1, 0, 1])
    np.testing.assert_array_equal(fp[0, :5], [2, 1, 1, 1, 0])
    np.testing.assert_array_equal(fp[3, :5], [1, 1, 0, 1, 0])
    assert counts[8, 0, 2] == counts[6, 0, 3] == counts[7, 0, 2] == 1


def test_edges_do_not_wrap_height_or_fill_unknown_with_empty():
    col = torch.tensor([3*(errors.s.NY+2)+4, 3*(errors.s.NY+2)+5])
    lvl = torch.tensor([errors.s.NZ-1, 0])
    truth = torch.tensor([7, 7])
    groups, _, vertical, _ = errors.maps(col, lvl, truth, truth)
    assert groups[:, -1].all()
    assert (vertical == -1).all()


def test_projection_support_masks_are_nested():
    probe = trace.probe
    seed = probe.TEST.start
    example = trace.audit.examples(seed, 'bend')
    data = probe.dataset([seed], 'bend', 'directional')
    all_rows, xy, other, xyz, patch, outside = trace.support(
        seed, example, data.col, data.target[:, 0]).T
    assert len(xy) > 0 and all_rows.all()
    assert torch.equal(xy, ~other) and torch.equal(patch, ~outside)
    assert not (xyz & ~xy).any() and not (xy & ~patch).any()
