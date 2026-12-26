"""Synthetic CPU checks for the source-semantic diagnostic denominators."""
from collections import defaultdict
import csv
from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import audit_source_semantics as audit


def test_free_can_win_joint_map_with_correct_occupied_ranking_and_high_total_occupancy():
    probs = torch.zeros(4, 18)
    probs[0, [7, 4, 17]] = torch.tensor([.35, .25, .4])
    probs[1, [7, 4, 17]] = torch.tensor([.1, .2, .7])
    probs[2, 7] = 1.
    probs[3, 4] = 1.
    stats, joint, sem = audit.diagnostics(probs.log(), 7)
    assert joint.tolist() == [17, 17, 7, 4] and sem.tolist() == [7, 4, 7, 4]
    np.testing.assert_allclose(stats[0, :10], [0, 1, 1, 1, 0, 1, 0, .35, .6, .35/.6], atol=1e-6)
    assert stats[:, :7].sum(0).tolist() == [1, 2, 2, 1, 1, 1, 1]


def test_independent_box_alignment_uses_xyz_and_observes_unfiltered_gt_classes():
    pose = np.eye(4)
    pose[:2, :2] = [[0., -1.], [1., 0.]]
    pose[:3, 3] = [10., 20., 1.]
    c = np.array([110, 106, 3])
    centre = audit.motion.world_centres(c, pose)
    # Length is world X and thus anchor Y. A width/length swap misses both neighbours.
    box = dict(translation=centre.tolist(), size=[.39, 1.1, .39], rotation=[1., 0., 0., 0.], class_id=7)
    expected = np.ravel_multi_index(([110] * 3, [105, 106, 107], [3] * 3), audit.SHAPE)
    np.testing.assert_array_equal(audit.box_cells(box, pose), expected)
    strata = SimpleNamespace(pose={0: pose}, box={0: {'p': box}},
                             tracks=lambda _: {'p': (expected[:1], None)})
    gt = np.full(audit.SHAPE, 17, np.uint8)
    gt.ravel()[expected[:2]] = [7, 4]
    counts = audit.association(strata, 0, 7, gt, np.ones_like(gt, bool))
    assert counts[:8].tolist() == [1, 3, 3, 1, 1, 0, 3, 0]
    assert counts[8 + 7] == counts[8 + 4] == counts[8 + 17] == 1


def test_geometric_expansion_charges_other_classes_and_free_but_never_hidden_cells():
    gt = np.full((4, 4, 4), 17, dtype=np.uint8)
    gt[0, 0, :2] = 7
    gt[1, 0, 0] = 4
    valid = np.ones_like(gt, bool)
    valid[0, 1, 0] = False
    source = np.zeros_like(valid)
    source[0, 0, 0] = True
    p = audit.neighbourhoods(source)
    counts = dict(audit.costs(p, gt, valid, 7))
    assert counts['exact'].tolist() == [2, 1, 0, 0]
    assert counts['z3'].tolist() == [2, 2, 0, 0]
    assert counts['column'].tolist() == [2, 2, 2, 2]
    assert counts['xy3'].tolist() == [2, 1, 2, 1]
    assert counts['xy3_column'].tolist() == [2, 2, 13, 12]
    assert not p['xy3'][-1].any() and not p['xy3'][..., -1].any()


def test_actual_real_reach_links_tracks_and_excludes_missing_previous_box():
    def box(x):
        return dict(translation=[x, .2, .4], size=[.8, .8, 1.], rotation=[1., 0., 0., 0.],
                    class_id=7, status='moving')
    poses = {i: np.eye(4) for i in range(6)}
    poses[2][0, 3] = -.8
    boxes = {i: {} for i in range(6)}
    boxes[0] = {'a': box(-1.)}
    boxes[1] = {'a': box(.2), 'b': box(.2)}
    boxes[2] = {'a': box(1.4), 'b': box(1.4)}
    now, target = [np.ravel_multi_index((x, 100, 3), audit.SHAPE) for x in (100, 105)]
    frames = {1: {'a': (np.array([now]), None)},
              2: {'a': (np.array([target, target + 1]), np.array([[1.4, .2, .4], [1.4, .2, .8]])),
                  'b': (np.array([target + 2]), np.array([[1.4, .2, .4]]))}}
    strata = SimpleNamespace(pose=poses, box=boxes, tracks=lambda i: frames.get(i, {}))
    found = audit.matched_sources(strata, list(range(6)), 1)
    assert found[7, 1][0] == 2 and found[7, 1][1].tolist() == [now]


def test_counts_repeat_entry_sources_but_never_duplicate_unique_box_voxels(monkeypatch, tmp_path):
    shape = (4, 3, 2)
    monkeypatch.setattr(audit, 'SHAPE', shape)
    gt = torch.full(shape, 17, dtype=torch.long)
    gt[2, 0, :] = 7
    gt[1, 2, 0] = 7
    selected = np.ravel_multi_index(([2, 2], [0, 0], [0, 1]), shape)
    strata = SimpleNamespace(labels={0: gt}, masks={0: torch.ones_like(gt, dtype=torch.bool)},
                             box={0: {'a': dict(class_id=7, status='moving')}},
                             tracks=lambda _: {'a': (selected, None)})
    logits = torch.zeros((*shape, 18))
    logits[..., 17] = 3.
    logits[2, 0, 0, 7] = 5.
    totals = defaultdict(lambda: np.zeros(1 + len(audit.FIELDS) + 35))
    costs = defaultdict(lambda: np.zeros(4, np.int64))
    tracks = defaultdict(lambda: np.zeros(7, np.int64))
    matched = {(7, 1): (4, selected[[0, 0, 1]])}
    audit.probe_frame(logits, strata, 0, 'train', 0, matched, totals, costs, tracks)
    assert tracks[0, 'train', 7, 'moving', 'a'].tolist() == [1, 2, 1, 1, 1, 1, 1]
    audit.reports(tmp_path, totals, costs, tracks, {('train', 7): np.zeros(26, int)},
                  {('train', 7, 1): np.array([4, 3])})
    with (tmp_path / 'summary.csv').open() as f:
        overall = {r['subset']: r for r in csv.DictReader(f)
                   if r['scene'] == r['distance'] == r['height'] == r['status'] == 'all' and r['step'] == '0'}
    assert overall['all_visible']['voxels'] == '3'
    assert overall['unique_box']['voxels'] == '2'
    assert float(overall['unique_box']['top1_pct']) == 50.
    assert overall['paired_match']['voxels'] == '3'
    assert abs(float(overall['paired_match']['top1_pct']) - 200./3) < 1e-6
