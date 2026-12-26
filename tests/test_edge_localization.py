import numpy as np
import pytest
import torch

from tools.eval import audit_edge_localization as edges


def test_tv_matches_actual_v106_edge_objective():
    x = torch.randn(2, 17, 5, 8)
    soft = torch.rand(2, 19, 10, 16).softmax(1)
    hard = torch.zeros_like(soft, dtype=torch.uint8)
    hard[:, 0] = 64
    p = x.softmax(1)
    q, counts, *_ = edges.maps_by_method((hard, soft), [p, p])
    assert (counts[:, 0] == 1.).all()
    value = sum((edges.edge_tv(p, d)-edges.edge_tv(q, d)).square().mean() for d in (2, 3))*.5
    torch.testing.assert_close(value, edges.city.loss(x, (hard, soft), 'edge'), atol=0., rtol=0.)


@pytest.mark.parametrize('dim,near,far', [(3, 2, 0), (2, 1, 0)])
def test_interface_pairs_and_shift_direction_without_wrap(dim, near, far):
    plane = torch.tensor([0., .1, .4, 1.]).repeat(4, 1)
    if dim == 2:
        plane = plane.T
    q = torch.stack([plane, 1.-plane])[None]
    centre = torch.full((1, 1, 4, 4), 11)
    quads = torch.full((4, 1, 4, 4), 11)
    depth = torch.zeros_like(centre)
    depths = torch.zeros_like(quads)
    # A single pedestrian-vs-road centre edge and a car-vs-road seam edge.
    # Exclude a separate trial where the second required endpoint is invisible.
    centre.movedim(dim, -1)[0,0,1,1] = 7
    depth.movedim(dim, -1)[0,0,1,1] = 4
    quads.movedim(dim, -1)[near,0,1,1] = 4
    depths.movedim(dim, -1)[near,0,1,1] = 3
    quads.movedim(dim, -1)[far,0,3,2] = -1
    x, y, local = edges.trial([q]*4, (depth, centre), (depths, quads), dim)
    assert x.shape == (3, 12)
    np.testing.assert_allclose(x[:, :3], np.tile([.3,.1,.6], (3,1)), atol=1e-7)
    assert y[1, 0].tolist() == [True, True, True, False]
    assert y[1, 1].tolist() == [True, False, False, True]
    assert not y[[0,2]].any()
    # Centre sees the same object on both interfaces around its one-cell
    # extent, but the seam change occurs only on the right/bottom side.
    assert not local[1, 0].any()
    assert local[1, 1].tolist() == [True, False, False, True]


def test_tied_budget_and_absent_positives():
    rank, gate = edges.rank_top(np.array([0., 1., 1., 3.]), 2)
    np.testing.assert_allclose(rank, [1., 2.5, 2.5, 4.])
    np.testing.assert_allclose(gate, [0., .5, .5, 1.])
    row = edges.metric(rank, gate, np.array([2,3]), 2)
    assert row['auroc'] == .875
    assert row['precision'] == row['recall'] == .75
    empty = edges.metric(rank, gate, np.array([], dtype=int), 2)
    assert empty['auroc'] is None and empty['recall'] is None and empty['precision'] == 0.


def test_blend_uses_the_same_support_and_preserves_identity():
    scores = np.tile(np.arange(20)[:,None], (1, 12))
    truth = np.zeros((20, 2, 4), bool)
    truth[-2:, 0, 0] = True
    rows = list(edges.report('test', 'xy', scores, truth, truth))
    subset = [r for r in rows if r['target']=='semantic' and r['proxy']=='centre']
    assert len(subset) == 18 and all(r['interfaces'] == 20 for r in subset)
    assert all(r['precision'] == r['recall'] == r['auroc'] == 1. for r in subset)


def test_peak_rate_on_isolated_boundaries_splits_ties():
    assert edges.peak_rate(np.array([[1., 1., 1.]])) == pytest.approx((1/3, .5))
    assert edges.peak_rate(np.array([[1., 1., 0.]])) == pytest.approx((.5, .75))
    assert edges.peak_rate(np.array([[0., 1., 2.]])) == pytest.approx((0., 0.))
