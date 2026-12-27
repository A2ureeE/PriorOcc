"""Synthetic CPU controls. Supervision must never select the feature vector."""
import numpy as np
import pytest
import torch

from tools.eval import capture_v184 as capture, features_v184 as f
from tools.eval import readout_v184 as fit, probe_v184 as report


def test_retained_modes_are_label_free():
    depth = torch.tensor([[.25, .10, .2, .25, .1, .1], [.25, .2, .2, .2, .05, .1]])
    accepted = torch.ones_like(depth, dtype=torch.bool)
    assert capture.choose(depth, accepted).tolist() == [[0, 4], [0, 5]]
    accepted[0, 0] = False
    accepted[1] = False
    assert capture.choose(depth, accepted).tolist() == [[3, -1], [-1, -1]]


def test_observed_voxel_and_absent_support():
    xyz = torch.zeros(2, 3, 1, 1, 3)
    xyz[0, 1, 0, 0] = torch.tensor([.25, 1.25, .25])
    xyz[1, 2, 0, 0] = torch.tensor([1.25, .25, .25])
    gt = torch.tensor([[[17], [2]], [[7], [3]]])
    mask = torch.ones_like(gt, dtype=torch.bool)
    grid = {a: (0., 2., 1.) for a in 'xyz'}
    chosen = torch.tensor([[1, -1], [2, 0]])
    assert capture.landing(xyz, gt, mask, chosen, grid).tolist() == [[2, -1], [7, 17]]
    mask[1, 0, 0] = False
    assert capture.landing(xyz, gt, mask, chosen, grid)[1].tolist() == [-1, 17]


def test_wrong_location_stays_inside_view():
    raw = np.zeros((6, 19, 32, 88), np.float32)
    raw[:, 0] = np.arange(6*32*88).reshape(6, 32, 88)
    tv = {mode: f.quadrants(raw, mode)[:, :, 0] for mode in f.SHIFTS}
    np.testing.assert_array_equal(tv['aligned'][0], [0, 88, 1, 89])
    np.testing.assert_array_equal(tv['h8'][0], [1, 89, 2, 90])
    np.testing.assert_array_equal(tv['v8'][0], [88, 176, 89, 177])
    np.testing.assert_array_equal(tv['neighbor'][0], tv['aligned'][1])
    np.testing.assert_array_equal(tv['neighbor'][43], tv['aligned'][42])
    np.testing.assert_array_equal(tv['half_row'][0], tv['aligned'][22])
    for x in tv.values():
        np.testing.assert_array_equal((x//2816).astype(int),
                                      np.broadcast_to(np.arange(4224)[:, None]//704, x.shape))


def example():
    p = np.eye(17, dtype=np.float32)[np.arange(4224) % 17]
    q = np.stack((p, p[:, ::-1]), 1)
    return dict(anchor=p, q=q, average=q.mean(1), mass=np.tile([.3, .2], (4224, 1)),
                candidate=np.tile([4, 8], (4224, 1)), band=np.tile([.4, .2], (4224, 1)),
                profile=np.ones((4224, 7), np.float32))


def test_teacher_does_not_change_student_or_other_camera():
    rng = np.random.default_rng(184)
    soft = rng.uniform(size=(6, 19, 32, 88)).astype(np.float32)
    soft /= soft.sum(1, keepdims=True)
    x = example()
    a, arms = f.design(x, soft)
    soft[0] = soft[0, ::-1].copy()
    b, labels = f.design(x, soft)
    np.testing.assert_array_equal(a[704:], b[704:])
    np.testing.assert_array_equal(a[:, arms['student']], b[:, arms['student']])
    assert not np.array_equal(a[:704, arms['aligned']], b[:704, arms['aligned']])
    for key in f.SHIFTS:
        assert len(arms[key]) == len(arms['aligned'])
        np.testing.assert_array_equal(arms[key], labels[key])
    for classes, mapping in ((17, f.NU), (19, f.CITY)):
        grouped = f.groups(np.eye(classes), mapping, True)
        np.testing.assert_array_equal(grouped.sum(1), 1)
    np.testing.assert_array_equal(f.groups(np.eye(19), f.CITY)[[10, 16]].sum(1), 0)


def test_candidate_competition_and_visibility():
    x = {k: v[:4] for k, v in example().items()}
    y = dict(hc=np.array([[7, 7, -1, -1], [8, 9, 9, -1], [1, -1, -1, -1], [-1, -1, -1, -1]]),
             hd=np.array([[4, 9, 0, 0], [3, 8, 8, 0], [6, 0, 0, 0], [0, 0, 0, 0]]),
             land=np.array([[17, 7], [1, 2], [17, -1], [3, 17]]),
             center_d=np.array([4, 5, 20, 20]), center_c=np.array([7, 8, -1, -1]))
    tasks, subsets = f.observations(x, y)
    np.testing.assert_array_equal(subsets['single'], [1, 0, 1, 0])
    np.testing.assert_array_equal(tasks['boundary'].take, [1, 1, 0, 0])
    np.testing.assert_array_equal(tasks['boundary'].target[:2], [[0, 1], [1, 1]])
    np.testing.assert_array_equal(tasks['contrast'].take, [1, 0, 0, 1])
    np.testing.assert_array_equal(tasks['contest'].take, [1, 1, 0, 0])
    np.testing.assert_allclose(tasks['contest'].target[:2, 0], [.5, 2./3])
    np.testing.assert_array_equal(tasks['landing'].target[:, 1], [0, 1, 0, 1])
    np.testing.assert_array_equal(tasks['center'].take, [1, 1, 0, 0])


def test_no_held_log_target_in_any_fitted_arm():
    scenes = ('a', 'b', 'c', 'd')
    logs = dict(a=1, b=2, c=2, d=3)
    plan = fit.splits(scenes, logs, 'b')
    assert plan == dict(scene=('a', 'c', 'd'), log=('a', 'd'))
    design = np.c_[np.ones(4), np.arange(4)]
    splits = {}
    for j, name in enumerate(scenes):
        splits[name] = {}
        task = dict(landing=f.Task(('occupied',), np.ones(4, bool), np.eye(4)[:, j:j+1]))
        fit.add_moments(splits[name], design, task, None)
    arms = dict(student=np.arange(2))
    def estimate(which):
        return fit.coefficients(splits, plan[which], arms)['student'][2].copy()
    same_log, held = estimate('scene'), estimate('log')
    splits['b']['landing'].rhs[:] = -100
    np.testing.assert_array_equal(estimate('scene'), same_log)
    np.testing.assert_array_equal(estimate('log'), held)
    splits['c']['landing'].rhs[:] = 100
    assert not np.allclose(estimate('scene'), same_log)
    np.testing.assert_array_equal(estimate('log'), held)


def test_expected_brier_and_out_of_scene_aggregation():
    y = np.array([[.5, .5], [1., 0.]])
    p = np.array([[.25, .75], [.75, .25]])
    value, hit, components = fit.multi(y, p)
    np.testing.assert_allclose(value, [.625, .125])
    np.testing.assert_allclose(value, components.sum(1))
    np.testing.assert_allclose(hit, [.5, 1.])
    binary, tied = fit.binary(y[:, 0], np.array([.25, .5]))
    np.testing.assert_allclose(binary, [.3125, .25])
    np.testing.assert_allclose(tied, [.5, .5])
    bank = fit.totals()
    for seed in (0, 1):
        for method, size in (('student', 1.), ('aligned', .5)):
            for scene, n in (('a', 1), ('b', 3)):
                bank['log', seed, scene, method, 'occupied', 'all'] += [n, size, .5*n, 0.]
    contrast, = report.differences(list(report.rows(bank)))
    assert contrast['lower'] == pytest.approx(.25)
    assert contrast['positive'] == contrast['scenes'] == 2


def test_half_cache_is_checked_in_float32_before_normalization():
    soft = np.full((6, 19, 32, 88), .004 / 18, dtype=np.float16)
    soft[:, 0] = .996
    assert (np.abs(soft.sum(1, dtype=np.float32) - 1.) < .002).all()
    half, _ = f.design(example(), soft)
    full, _ = f.design(example(), soft.astype(np.float32))
    np.testing.assert_array_equal(half, full)
    soft[:, 0] = .95
    with pytest.raises(ValueError, match="soft teacher"):
        f.design(example(), soft)


def test_sky_fields_keep_exact_subcells_and_truth_exposure():
    soft = torch.zeros((6, 19, 32, 88))
    soft[:, 0] = 1.
    soft[0, 0, :2, :2] = torch.tensor([[1., .5], [.25, 0.]])
    soft[:, 10] = 1.-soft[:, 0]
    sky = capture.sky_fields(((64*soft).byte(), soft.half()))
    torch.testing.assert_close(sky['sky4'][0], torch.tensor([0., .75, .5, 1.]))
    assert sky['sky'][0] == sky['sky_hard'][0] == .5625 and sky['sky'][704] == 0
    points = torch.zeros((2, 4, 1, 1, 3))
    points[:, :, 0, 0, 0] = torch.arange(4)+.125
    gt = torch.tensor([17, 7, 13, 4]).reshape(4, 1, 1)
    visible = torch.tensor([True, True, True, False]).reshape_as(gt)
    accepted = torch.tensor([[.1, .2, .3, .4], [.2, 0., .1, .5]])
    data = capture.exposure(points, gt, visible, accepted, {k: (0., 4., 1.) for k in 'xyz'})
    assert data['live_count'].tolist() == [4, 3]
    assert data['visible_count'].tolist() == [3, 2]
    assert data['occupied_count'].tolist() == [2, 1]
    assert data['dynamic_count'].tolist() == [1, 0]
    torch.testing.assert_close(data['occupied_mass'], torch.tensor([.5, .1]))
    torch.testing.assert_close(data['dynamic_mass'], torch.tensor([.2, .0]))


def test_same_vehicle_needs_distinct_voxels_and_a_unique_common_box():
    pts = np.array([[[100, 100, 1], [101, 100, 1], [101, 100, 1], [100, 100, 1]],
                    [[100, 100, 1]]*4,
                    [[100, 100, 1], [101, 100, 1], [104, 100, 1], [104, 100, 1]]])
    world = report.vehicle.boxes.geometry.world_centres(pts[0], np.eye(4))
    a = dict(translation=world.mean(0), rotation=[1., 0., 0., 0.], size=[1., 1., 1.])
    b = dict(a, translation=a['translation']+[1.4, 0., 0.])
    choose = report.vehicle.unique_track
    np.testing.assert_array_equal(choose(pts, np.eye(4), {'a': a, 'b': b}), [0, -1, -1])
    np.testing.assert_array_equal(choose(pts, np.eye(4), {'a': a, 'b': a}), [-1, -1, -1])
    np.testing.assert_array_equal(choose(pts, np.eye(4), {}), [-1, -1, -1])
