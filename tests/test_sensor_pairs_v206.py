import itertools

import numpy as np
import pytest

from tools.eval import audit_pairs_v206 as audit
from tools.eval import sensor_pairs_v206 as s


def slots(cls, bins):
    y = np.array(cls, np.int16)[:, None]
    d = np.array(bins, np.int32)[:, None]
    return s.Observed(y, d, np.where(d < 0, 0., 1.25+.5*d), np.arange(4)[:, None])


def test_box_excludes_base_overlap_unknown_box_and_near_sensor():
    xyz = np.array([[0., 0., .3], [0., 0., .1], [2., 0., .1], [4., 0., .1], [8., 0., 0.]])
    pose = np.eye(4)
    pose[2, 3] = .5
    valid = s.geom.Box(7, pose, np.array([.5, .5, .5]))
    bad = s.geom.Box(-1, pose.copy(), valid.half)
    bad.pose[0, 3] = 2.
    radius = np.array([4., 4., 4., 4., 1.])
    cls, counts = s.proxies(xyz, radius, np.eye(4), [valid, bad])
    assert cls.tolist() == [7, -1, -1, s.GROUND, -1]
    assert counts.tolist() == [1, 1, 1, 0, 0]
    overlap, _ = s.proxies(xyz, radius, np.eye(4), [valid, valid, bad])
    assert overlap[0] == -1
    assert s.coarse(np.arange(17)).tolist() == list(range(11))+[s.GROUND]*4+[15, 16]


def test_native_elevation_order_is_verified(tmp_path):
    p = tmp_path/'test.bin'
    x = np.zeros((64, 5), '<f4')
    x[:, 0] = 4.
    x[:, 4] = np.arange(64) % 32
    x[:, 2] = x[:, 4]*.1
    r = dict(paths=[p], lidar_s2e=np.eye(4))
    x.tofile(p)
    points, _ = s.scan(r)
    assert np.array_equal(points, x[:, :3])
    x[:, 2] *= -1
    x.tofile(p)
    with pytest.raises(ValueError, match='elevation'):
        s.scan(r)
    x[0, 4] = .1
    x.tofile(p)
    with pytest.raises(ValueError, match='ring'):
        s.scan(r)


def test_nonuniform_projection_quadrant_and_range_edges():
    r = dict(s2e=np.eye(4)[None], K=np.eye(3)[None])
    edges = np.array([0., 30., 130., *np.linspace(155., 900., 14)])[None]
    xy = np.array([[5., 79.99], [5., 80.], [20., 79.99], [20., 80.],
                   [20., 899.], [1600., 12.], [5., 900.], [5., 75.]])-.5
    z = np.array([1., 2., 3., 4., 44.999, 5., 5., 45.])
    xyz = np.c_[xy*z[:, None], z]
    index, pid, values = s.projected(xyz, r, edges)
    assert index.tolist() == [44+q*s.CELLS for q in range(4)]+[15*44+3*s.CELLS]
    assert pid.tolist() == list(range(5))
    assert np.array_equal(values, z[:5])


def test_nearest_unknown_is_never_transparent_and_complementary_scans_are_disjoint():
    proj = np.zeros(3, np.int32), np.arange(3), np.array([1., 1.5, 2.])
    cls = np.array([-1, 7, 4])
    obs = s.nearest(proj, cls)
    assert obs.d[0, 0] == 0 and obs.cls[0, 0] == -1
    assert obs.nearest()[0] == 0 and (obs.nearest()[1:] == -1).all()
    split = np.arange(3) % 2 == 0
    a, b = (s.nearest(proj, cls, mask) for mask in (split, ~split))
    assert (a.pid[0, 0], b.pid[0, 0]) == (0, 1)
    assert b.cls[0, 0] == 7


def test_exact_sensor_ray_blocks_invisible_front_surface():
    gt = np.full(s.cov.SHAPE, 17, np.uint8)
    mask = np.ones_like(gt, bool)
    source = slots([7, -1, -1, -1], [2, -1, -1, -1])
    r = dict(s2e=np.eye(4)[None])
    points = np.array([[0., 0., 2.25]])
    front = tuple(np.floor((np.array([0., 0., 1.25])-s.cov.ORIGIN)/.4).astype(int))
    back = tuple(np.floor((points[0]-s.cov.ORIGIN)/.4).astype(int))
    gt[front], gt[back], mask[front] = 4, 7, False
    ray, blocked = s.real_rays(source, points, r, gt, mask)
    assert blocked[0, 0] and ray.cls[0, 0] == -1
    gt[front] = 17
    ray, blocked = s.real_rays(source, points, r, gt, mask)
    assert not blocked[0, 0] and ray.cls[0, 0] == 7 and ray.d[0, 0] == 2


def test_permutation_control_equals_exhaustive_derangements():
    for n in range(2, 5):
        y = [7, 4, 7, s.GROUND][:n]
        d = [4, 8, 4, 14][:n]
        src = slots(y+[-1]*(4-n), d+[-1]*(4-n))
        m = s.pair_mass(src, 7, 4, np.array([0]))
        perms = list(itertools.permutations(range(n)))
        score = lambda p: np.mean([y[i] == 7 and d[p[i]] == 4 for i in range(n)])
        deranged = [p for p in perms if all(i != j for i, j in enumerate(p))]
        assert m['paired'][0] == pytest.approx(score(range(n)))
        assert m['crossed'][0] == pytest.approx(np.mean([score(p) for p in deranged]))
        assert m['marginal'][0] == pytest.approx(np.mean([score(p) for p in perms]))


def test_score_controls_use_identical_query_denominator():
    src = slots([7, s.GROUND, -1, -1], [2, 9, -1, -1])
    obs = slots([7, s.GROUND, -1, 7], [2, 9, -1, 2])
    occ = slots([s.GROUND, 7, -1, -1], [2, 9, -1, -1])
    rows = audit.joint(src, obs, occ)
    assert rows['separated']['n'] == rows['gap_boundary']['n'] == 3
    assert rows['separated']['paired'] == 1.5
    assert rows['separated']['marginal'] == .75
    assert rows['separated']['crossed'] == rows['separated']['occ_paired'] == 0
    assert rows['separated']['occ_classes_single_depth'] == 1
    assert rows['separated']['any_joint'] == 3
    assert rows['pure']['n'] == 0


def test_strict_pair_selection_does_not_depend_on_test_outcome():
    src = slots([7, 7, s.GROUND, 4], [1, 3, 9, 2])
    for test, key in [(src, 'correct'), (slots([7, 7, s.GROUND, 4], [9, 8, 1, 2]), 'reversed'),
                      (slots([7, 7, s.GROUND, 4], [9, 1, 4, 2]), 'ambiguous')]:
        which, groups, vals = s.order(src, test)
        assert which.tolist() == [0]
        assert groups['ground_far'][0] and groups['pedestrian'][0]
        assert vals['both'][0] and vals[key][0]
    close = slots([7, s.GROUND, -1, -1], [1, 3, -1, -1])
    assert len(s.order(close, src)[0]) == 0


def test_missing_counterpart_and_unsupported_depth_do_not_become_hits():
    src = slots([7, 7, -1, -1], [0, 5, -1, -1])
    test = slots([7, 7, -1, -1], [0, 5, 7, -1])
    occ = slots([-1]*4, [-1]*4)
    m = audit.joint(src, test, occ)['pure']
    assert m['n'] == 2 and m['paired'] == m['marginal'] == m['crossed'] == 1.
    assert m['occ_paired'] == m['occ_classes_single_depth'] == 0.
    z = audit.depth_only(src, test)['all']
    assert z['n'] == 3 and z['closest'] == z['equal'] == 1 and z['own_or_closest'] == 2
