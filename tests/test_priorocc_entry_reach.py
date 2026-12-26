"""CPU tests for post-prediction entry reach, with synthetic motion only."""
from collections import defaultdict
from types import SimpleNamespace

import numpy as np

from tools.eval import audit_entry_reach as reach


def flat(x, y, z=6):
    return np.ravel_multi_index((x, y, z), reach.SHAPE)


def test_actual_and_cv_backtrace_keep_actual_ego_error_separate_from_pose_oracle():
    # Previous -> anchor is +1 cell in X. Forecast -> target is +2 cells,
    # measured +4 cells. A moving track has travelled +3 cells in anchor Y.
    old = np.eye(4)
    old[0, 3] = .4
    future = np.repeat(np.eye(3)[None], 5, 0)
    future[2, 0, 2] = .8
    delta = reach.paths.ego_motion.Rollout(old, future)
    true = np.eye(3)
    true[0, 2] = 1.6
    voxels = np.array([flat(110, 120), flat(0, 0)])
    actual = np.tile([0., 1.2], (2, 1))
    q = reach.origins(voxels, delta, 2, true, actual, actual / 3)
    assert q['A'].tolist() == [flat(108, 120), -1]
    assert q['B'].tolist() == [reach.SIZE + flat(107, 120), -1]
    assert q['C'][0] == flat(110, 120) and q['D'][0] == reach.SIZE + flat(110, 120)
    assert q['A_real'][0] == flat(106, 120) and q['B_real'][0] == reach.SIZE + flat(105, 120)
    assert q['actual'][0] == flat(108, 117)
    assert q['actual_real'][0] == flat(106, 117)
    assert q['cv_real'][0] == flat(106, 119)
    assert q['actual_reverse'][0] == flat(108, 123)
    assert q['actual_rotate'][0] == flat(111, 120)


def test_neighbourhood_has_no_height_or_frame_wrap_and_no_resurrected_invalid():
    centres = np.array([[-1, flat(0, 0, 0), reach.SIZE + flat(199, 199, 15), flat(8, 8, 7)]])
    sites = reach.neighbours(centres)[0]
    assert (sites >= 0).sum(1).tolist() == [0, 4, 4, 9]
    np.testing.assert_array_equal(sites[:, 0], centres[0])
    for point, row in zip(centres[0, 1:], sites[1:]):
        valid = row[row >= 0]
        assert np.all(valid // reach.SIZE == point // reach.SIZE)
        assert np.all(valid % reach.NZ == point % reach.NZ)


def test_colocation_and_missing_observations_are_distinct_from_class_match():
    # Seed 0 has correct class at the wrong site and a different occupied
    # class on the true instance. Seed 1 sees the right class on the instance.
    sites = np.array([[[0, 1], [-1, -1]]])
    pred = np.zeros((2, 3, 2))
    pred[:, 0] = [[7, 4], [4, 17]]
    pred[:, 1] = [[.1, .9], [.8, .05]]
    result = reach.evidence(sites, np.array([2]), np.array([2, 1]), pred, 4)
    np.testing.assert_allclose(result[0, 0, 0], [1, 1, 1, 1, 0, 1, .8])
    np.testing.assert_allclose(result[0, 0, 1], [1, 1, 1, 1, 1, 1, .9])
    assert not result[0, 1].any()


def test_missing_old_and_invisible_track_are_retained_but_missing_anchor_is_not_entry():
    def box(x):
        return dict(translation=[x, 0., 0.], rotation=[1., 0., 0., 0.],
                    size=[1., 1., 1.], status='moving', class_id=7)
    boxes = {0: {'a': box(1.)}, 1: {'a': box(2.), 'b': box(1.)},
             2: {'a': box(5.), 'b': box(6.), 'c': box(7.)}}
    tracks = {0: {}, 1: {'a': None}, 2: {
        tr: (np.array([j]), np.array([b['translation']])) for j, (tr, b) in enumerate(boxes[2].items())}}
    strata = SimpleNamespace(box=boxes, tracks=tracks.__getitem__, pose={1: np.eye(4)})
    gates = {7: np.zeros(6, int)}
    row, = reach.entrants(strata, 0, 1, 2, 1., .4, dict(a=1, b=2, c=3), gates)
    category, voxels, ids, active, paired, true, cv = row
    assert category == 7 and voxels.tolist() == [0, 1] and ids.tolist() == [1, 2]
    assert active.tolist() == paired.tolist() == [True, False]
    np.testing.assert_allclose(true, [[3., 0.], [5., 0.]])
    np.testing.assert_allclose(cv, [[2.5, 0.], [0., 0.]])
    assert gates[7].tolist() == [3, 1, 2, 1, 1, 0]


def test_common_queries_omit_unpaired_and_out_of_range_and_report_equal_budgets():
    u = flat(2, 2)
    names = ('A', 'B', 'C', 'D', 'A_real', 'B_real', 'actual', 'cv', 'cv_reverse', 'cv_rotate')
    sites = {name: np.full(3, u) for name in names}
    sites['cv_rotate'][1] = -1
    totals = defaultdict(lambda: np.zeros((2, 1 + len(reach.METRICS))))
    owners = np.ones(flat(4, 4), int)
    pred = np.zeros((len(owners), 3, 2))
    pred[:, 0] = [4, 7]
    reach.accumulate(totals, ('scene', 4, 1), sites, np.ones(3), np.ones(3, bool),
                     np.array([True, True, False]), owners, pred)
    rows = {(r['subset'], r['method'], r['sites'], r['seed']): r for r in reach.summarize(totals)}
    assert rows['all', 'ABCD', 1, 0]['entered'] == 3
    assert ('all', 'cv', 1, 0) not in rows
    assert rows['paired', 'cv', 1, 0]['entered'] == 2
    for name in ('cv', 'cv_reverse', 'cv_rotate'):
        assert rows['common', name, 9, 0]['entered'] == 1
        assert rows['common', 'ABCD+' + name, 9, 0]['queries'] == 45
    assert rows['common', 'ABCD', 9, 1]['geometry_only_pct'] == 100
    assert rows['common', 'ABCD', 9, 0]['geometry_only_pct'] == 0
