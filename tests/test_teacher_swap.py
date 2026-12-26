"""Independent controls for the frozen v96 depth-swap audit."""
import numpy as np
import pytest
import torch

from tools.eval import audit_teacher_swap as audit


def test_actual_lift_matches_camera_depth_and_pixel_indices():
    g = dict(x=(0., 2., 1.), y=(0., 2., 1.), z=(-1., 5.4, .4))
    # Equality with 1/D is pruned unless selected by the single argmax.
    rows = torch.tensor([[.25, .25, .25, .25], [.1, .3, .2, .4],
                         [.25, .5, .125, .125], [.5, .125, .125, .25]]).repeat(2, 1)
    dp = rows.reshape(2, 2, 2, 4).permute(0, 3, 1, 2).contiguous()
    points = torch.zeros((*dp.shape, 3))
    points[0, 0, 0, 0] = torch.tensor([1.1, 0., -1.])
    points[1, 0, 0, 0, 2] = 5.4
    points[1, 3, 0, 1, 0] = 2.
    points[0, 0, 1, 1, 1] = -.01
    gt = torch.arange(64).view(2, 2, 16)
    mask = torch.ones_like(gt, dtype=torch.bool)
    mask[0, 0, 2] = False
    ids, labels = audit.centre_grid(points, gt, mask, g)
    assert labels[0, 0] == 32 and labels[4, 0] == -1
    assert ids[1, 1] == 2 and labels[1, 1] == -1
    assert torch.equal(audit.ray_rows(dp), rows)
    expected = audit.live_bins(rows) & (ids >= 0)
    assert expected[0].tolist() == [True, False, False, False]
    assert not expected[4].any()
    seen = torch.zeros_like(expected)

    class Capture:
        def compute_live_joint_q(self, sv, prior, alpha, u, v, cam, depth, pixel, offset, d, hw, **kwargs):
            assert torch.equal(pixel, cam*hw + offset)
            seen[pixel, depth] = True
            return torch.zeros(len(pixel), 17)

    basis = audit.bench.pv6.LearnableVerticalBasis(4, 16, (-1., 5.4))
    audit.bench.pv7.lift_compact_v7(points, dp, torch.ones(2, 1, 2, 2), None, basis, g,
                                    lifter_pack=(None, None, None, None, Capture()), batch_size=2)
    assert torch.equal(seen, expected)


def example(n=1):
    p = torch.tensor([[.26, .04, .13, .14, .15, .04, .13, .11]]).repeat(n, 1)
    labels = torch.tensor([[17, 4, 17, 17, 17, 7, -1, 17]]).repeat(n, 1)
    depth = torch.tensor([1, 1, 5, 5])[:, None].repeat(1, n)
    cls = torch.tensor([4, 4, 7, 7])[:, None].repeat(1, n)
    q = torch.zeros(n, 19, 2, 2)
    q[:, 12, :, 0] = 1
    q[:, 2, :, 1] = 1
    lidar = torch.full((n,), 2.25)
    return p, labels, (depth, cls), q, lidar


def test_teacher_uses_only_relative_quadrant_evidence():
    _, _, hits, q, _ = example()
    eligible, aligned, rotated = audit.evidence(hits, q)
    assert eligible.all() and aligned.item() == 1 and rotated.item() == 0
    assert all(torch.equal(a, b) for a, b in zip(audit.evidence(hits, q),
                                                 audit.evidence(hits, q.flip(1))))
    invalid = hits[1].clone()
    invalid[1::2] = -1
    # A lone cross-class pair cannot supply a within-class reference.
    keep, pos, rot = audit.evidence((hits[0], invalid), q)
    assert not keep.any() and not pos.any() and not rot.any()
    with pytest.raises(ValueError):
        audit.evidence(hits, torch.zeros_like(q))


def test_swap_excludes_lidar_peak_occluded_and_other_hits():
    p, labels, hits, q, lidar = example()
    eligible, _, _ = audit.evidence(hits, q)
    live, pair, stats = audit.candidates(p, labels, hits, eligible, lidar)
    assert stats['hits'].tolist() == [4, 7]  # two repeated quadrants at each surface
    assert [a.tolist() for a in pair] == [[0], [1], [3]]
    before, after = audit.exchange(p, live, torch.arange(8)[None], labels, pair)
    assert before.sum() == after.sum()
    assert (before ^ after).nonzero().tolist() == [[0, 1], [0, 3]]
    # Remove the other free donor and annotate d=3 on a quadrant whose
    # centre projection hits free. No false negative can be sampled there.
    labels[0, 4] = -1
    hits[0][3, 0] = 3
    _, blocked, _ = audit.candidates(p, labels, hits, eligible, lidar)
    assert len(blocked[0]) == 0


def test_voxel_gain_deduplicates_views_and_counts_earlier_coverage():
    p, labels, hits, q, lidar = example(2)
    voxels = torch.arange(8)[None].repeat(2, 1)
    result, totals = audit.measure(p, voxels, labels, hits, q, lidar, 4)
    assert totals['live_before'] == totals['live_after_geometry']
    assert totals['visible_free_before'] - totals['visible_free_after_geometry'] == 2
    assert result['aligned_swaps'][4] == 2
    assert result['aligned_new_voxels'][4] == 1
    assert result['rotated_swaps'].sum() == result['matched_aligned_swaps'].sum() == 0
    p[1, 1], p[1, 4] = .15, .04
    result, _ = audit.measure(p, voxels, labels, hits, q, lidar, 4)
    assert result['aligned_swaps'][4] == 1
    assert result['aligned_new_voxels'][4] == 0


def test_matched_selection_uses_shared_candidates_and_counts():
    cells = torch.tensor([1, 2, 4, 5])
    aligned = torch.tensor([1., .1, 0., .8, .8, .7])
    rotated = torch.tensor([1., .5, .2, 1., 0., 0.])
    _, a, r, random, matched_a, matched_r = audit.selections(cells, aligned, rotated, 123)
    assert len(a) == 3 and len(r) == 2
    assert len(random.unique()) == len(matched_a) == len(matched_r) == 2
    np.testing.assert_array_equal(cells[matched_a], [4, 5])
    np.testing.assert_array_equal(cells[matched_r], [1, 2])
