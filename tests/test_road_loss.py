"""Ground visibility and fixed-weight road diagnostic controls."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch


road = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                           'tools/eval/probe_road_loss.py')))


def test_ground_visibility_uses_height_distance_and_lateral_overlap():
    # On a ray to (0,10,0) the sightline falls from .8 m to .64 m over this box.
    x, y = torch.tensor([0., 4., 0., 0.]), torch.tensor([10., 10., 4., 30.])
    box = (4, 1., .7, 1., 5., 0.)
    assert road.blocked(x, y, [box]).tolist() == [True, False, False, False]
    assert not road.blocked(x, y, [(4, 1., .5, 1., 5., 0.)]).any()
    assert road.blocked(-x, y, [(4, 1., 2., 1., 5., -2.)]).tolist() == [False, True, False, False]


def test_replay_reconstructs_original_readout_and_tail_does_not_remove_measured_bins():
    ids = range(222000, 222002)
    a, full = road.inputs(ids, 'dense')
    b, sparse = road.inputs(ids, 'bounded')
    assert torch.equal(a.target, b.target)
    for mode in ('dense', 'bounded'):
        reference = road.probe.dataset(ids, 'clean', mode, [])
        torch.testing.assert_close(road.combine(full, sparse, mode), reference.features, rtol=0, atol=0)
    control, counts = road.depth_control(ids, 'bounded', True)
    assert counts[:, 1].sum() > 0 and counts[:, 2].sum() == 0 and counts[:, 3].sum() > 0
    torch.testing.assert_close(control.features, reference.features, rtol=0, atol=0)
    no_tail, counts = road.depth_control(ids, 'bounded', False)
    assert counts[:, 2:4].sum() == 0 and torch.equal(no_tail.target, reference.target)
    assert torch.equal(no_tail.col, reference.col)
    assert len(road.ground(ids)) == int((a.target[:, 1] == road.ROAD).sum())
