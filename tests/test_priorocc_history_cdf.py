from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import audit_history_cdf as cdf


def test_projection_roundtrip_with_pose_and_pil_cell_boundaries():
    s2e = torch.eye(4)[None]
    s2e[0, :3, :3] = torch.tensor([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    s2e[0, :3, 3] = torch.tensor([1., -2., .25])
    K = torch.tensor([[[510., 0., 354.1], [0., 498., 123.2], [0., 0., 1.]]])
    grid = cdf.bench.make_frustum_ego(s2e, K, 'cpu')
    points = grid[0, [0, 17, 87], [3, 8, 15], [0, 21, 43]].numpy()
    voxel, ray, depth = cdf.project(points, s2e.numpy(), K.numpy())
    assert voxel.tolist() == [0, 1, 2]
    assert ray.tolist() == [3 * 44, 8 * 44 + 21, 16 * 44 - 1]
    assert depth.tolist() == [0, 17, 87]
    # A pixel center u=15.5 belongs to column 1. Reject the exclusive
    # right edge, behind-camera points and depths outside [1,45).
    points = np.array([[31., 0., 2.], [-1., 0., 2.], [-1.01, 0., 2.],
                       [1407., 0., 2.], [0., 0., -1.], [0., 0., 45.]])
    i, r, d = cdf.project(points, np.eye(4)[None], np.eye(3)[None])
    assert i.tolist() == [0, 1] and r.tolist() == [1, 0] and d.tolist() == [2, 2]


def test_cdf_direction_pruning_and_joint_vs_its_true_independent_marginal():
    # Swapping the two equal depth masses preserves both marginals.
    p = torch.tensor([[.5, .5], [.5, .5], [1., 0.], [0., 1.]])
    a = torch.tensor([[.8, .1], [.1, .8]])
    q = torch.stack([a, a.flip(0), a, a])
    scores, live = cdf.ray_terms(p, q, torch.tensor([0, 0, 1, 0]),
                                  torch.tensor([True, False, True, True]))
    assert live.tolist() == [True, False, False, False]  # argmax at exact threshold
    def column(name):
        return scores[:, 0, cdf.METHODS.index(name)]
    torch.testing.assert_close(column('free'), torch.tensor([.5, .5, 0., 1.]))
    torch.testing.assert_close(column('kept_free'), torch.tensor([.5, 0., 0., 0.]))
    torch.testing.assert_close(column('independent')[:2], torch.tensor([.275, .275]))
    torch.testing.assert_close(column('joint')[:2], torch.tensor([.1, .45]))
    assert scores[0, 1, cdf.METHODS.index('joint')] > scores[0, 0, cdf.METHODS.index('joint')]


def test_query_averages_all_valid_views_without_dropping_pruned_bins():
    shape = (2, 88, 16, 44)
    p = torch.zeros(shape)
    p[0, 2], p[0, 4], p[1, 4] = .2, .8, 1.

    def conditional(sv, prior, alpha, u, v, cam, d, cells, spatial, bins, hw):
        assert prior is None and hw == 704 and bins == 88
        assert cam.unique().tolist() == [0, 1] and spatial.count_nonzero() == 0
        assert len(cells) == 2 * 88  # unique rays, even for repeated voxels
        q = torch.zeros((len(cells), 17))
        q[:, 4] = 1.
        return q
    model = SimpleNamespace(depth_conv=lambda x: x,
                            lifter=SimpleNamespace(forward_marginal=lambda *args: (p, None, None, None, None),
                                                   compute_live_joint_q=conditional))
    K = torch.tensor([[100., 0., 7.5], [0., 100., 7.5], [0., 0., 1.]])
    pack = dict(s2e=[torch.eye(4).repeat(2, 1, 1)], K=[K.repeat(2, 1, 1)], feats=[p])
    pts = np.array([[0., 0., 2.25], [0., 0., 2.35], [0., 0., -1.]])
    s, valid, live = cdf.query(model, pack, 0, pts, 'cpu')
    assert valid.tolist() == live.tolist() == [True, True, False]
    np.testing.assert_allclose(s[:, 0, cdf.METHODS.index('kept_free')], [.4, .4, 0.])
    np.testing.assert_allclose(s[:, 0, cdf.METHODS.index('free')], [.9, .9, 0.])
    np.testing.assert_allclose(s[:, 0, cdf.METHODS.index('joint')], [.8, .8, 0.])
    np.testing.assert_allclose(s[:, 1, cdf.METHODS.index('joint')], [.9, .9, 0.])


def test_world_static_queries_and_visible_track_vs_different_instance():
    poses = {0: np.eye(4), 1: np.eye(4)}
    poses[1][0, 3] = .8
    old_idx = np.array([[x, 108, 5] for x in [101, 101, 102, 103, 104, 105]])
    new_idx = np.unique(old_idx, axis=0) - [2, 0, 0]
    old = cdf.motion.world_centres(old_idx, poses[0])
    labels = torch.full(cdf.support.SHAPE, 17, dtype=torch.uint8)
    visible = torch.ones_like(labels, dtype=torch.bool)
    labels[tuple(new_idx[:2].T)] = 4
    labels[tuple(new_idx[-1])] = 7
    visible[tuple(new_idx[3])] = False
    ids = np.ravel_multi_index(new_idx.T, labels.shape)
    observations = {0: {'a': (None, old)}, 1: {'a': (ids[:1], None), 'b': (ids[1:2], None)}}
    box = dict(translation=old[0], size=[.5, .5, .5], rotation=[1., 0., 0., 0.],
               visibility_token='1', class_id=4, status='parked')
    strata = SimpleNamespace(pose=poses, labels={1: labels}, masks={1: visible},
                             box={0: {'a': dict(box, status='moving')}, 1: {'a': box}},
                             tracks=observations.get)
    [(meta, xyz, outcomes)] = list(cdf.targets(strata, 0, 1))
    assert meta['status'] == 'moving' and meta['low'] == 1 and meta['old_voxels'] == 6
    np.testing.assert_allclose(xyz[0], old[0] - [.8, 0., 0.])
    assert outcomes.tolist() == [cdf.TRACK, cdf.SAME, cdf.VACATED, cdf.MASKED, cdf.OTHER]
    view = np.ones(len(outcomes), dtype=bool)
    data = cdf.describe(outcomes, view, view, np.zeros((len(view),len(cdf.METHODS))))
    row = dict(**meta, **data)
    assert row['track_id']=='a' and row['track']==1


def test_auc_masks_visibility_support_ties_and_within_track_controls():
    assert cdf.auc(np.array([0., 1.]), np.array([0., 0.])) == .75
    assert cdf.auc([], [1]) is None
    y = np.array([cdf.TRACK, cdf.SAME, cdf.VACATED, cdf.MASKED, cdf.EMPTY, cdf.OUTSIDE])
    view = np.array([True, True, True, True, False, False])
    kept = np.array([True, False, False, True, False, False])
    s = np.broadcast_to(np.array([.1, .9, .8, 1., 0., 0.])[:, None], (6, len(cdf.METHODS)))
    [row] = list(cdf.report({(0, 'all', 4, 'moving'): [(y, view, kept, s)]}))
    assert row['outside_grid'] == row['no_view'] == row['masked'] == row['clear'] == 1
    assert row['same'] == 2 and row['same_kept'] == 1 and row['clear_kept'] == 0
    assert row['all_free_auc'] == .5 and row['common_free_auc'] is None
    assert row['tracked_free_auc'] == row['within_free_auc'] == 1.
