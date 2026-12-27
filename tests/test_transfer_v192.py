"""Tests of the fixed-GT training-only teacher controls."""
from types import SimpleNamespace

import numpy as np

from tools.eval import distill_v192 as driver, transfer_v192 as tr


def test_original_fpn_row_neither_includes_self_nor_crosses_cameras():
    net = np.zeros((1, 6, 256, 16, 44), np.float32)
    net[0, 1, 2, 0, 0] = 43.
    x = tr.image(net)
    assert x.shape == (4224, 512)
    np.testing.assert_array_equal(x[704, 2], 43.)
    np.testing.assert_array_equal(x[704, 256:], 0.)
    np.testing.assert_array_equal(x[705:748, 258], 1.)
    np.testing.assert_array_equal(x[:704], 0.)
    np.testing.assert_array_equal(x[748:], 0.)


def test_joint_right_hand_side_equals_one_student_per_signal():
    rng = np.random.default_rng(192)
    design = rng.standard_normal((155, 512))
    features = np.c_[design, np.ones(len(design))]
    p = np.full((155, 17), 1./17)
    y = np.eye(17)[rng.integers(17, size=len(design))]
    z = rng.normal(0., .02, size=(155, len(tr.TARGETS), 17))
    z -= z.mean(2, keepdims=True)
    z[:, 0] = 0.
    rhs = features.T @ np.column_stack((y-p, z.reshape(155, -1)))
    gram = features.T @ features
    results = {}
    for w in (256, 512):
        sol = tr.solve(gram, rhs, w)
        tx = rng.standard_normal((12, 512))
        pred, teacher = tr.transfer(tx, p[:12], sol)
        np.testing.assert_array_equal(pred['row'], pred['direct'])
        np.testing.assert_array_equal(teacher[:, 0], 0.)
        # Recompute using one augmented target and one (w+1) x 17 student.
        x = np.column_stack((design[:, :w], np.ones(len(p))))
        penalty = np.diag(np.r_[np.ones(w)*len(p)*sol.ridge, 0.])
        j = tr.TARGETS.index('aligned')
        weights = np.linalg.solve(x.T@x+penalty, x.T @ (y-p+z[:, j]))
        equivalent = tr.fit.project(p[:12]+np.c_[tx[:, :w], np.ones(len(tx))] @ weights)
        np.testing.assert_allclose(pred['aligned'], equivalent, rtol=0., atol=1.e-11)
        results[w] = sol.ridge
    np.testing.assert_allclose(results[256], results[512], atol=1.e-15)


def test_reconstruction_is_checked_against_zero_and_training_mean_separately():
    n, m = 3, len(tr.TARGETS)
    data = np.zeros((n, m, 17))
    data[1:, :, 2] = 1.
    data[1:, :, 3] = -1.
    signal = {role: data for role in tr.ROLES}
    groups = {s: np.ones(n, bool) for s in ('all', 'mixed', 'single', 'pedestrian',
                                           'dynamic', 'same_vehicle')}
    tasks = {r: (None, groups['all'], None) for r in tr.ROLES}
    models = {r: SimpleNamespace(training_mean=data.mean(0)) for r in tr.ROLES}
    output = {}
    tr.audit_reconstruction(output, signal, signal, models, tasks, groups)
    arr = output['labels', 'aligned', 'all']
    np.testing.assert_allclose(arr, [3., 4., 4./3., 0., 4.])
    items = list(driver.recovery({(256, 0, 'a', 'labels', 'aligned', 'all'): arr}))
    assert len(items) == 2 and all(r['vs_train_mean'] == r['vs_zero'] == 1. for r in items)


def test_absent_teacher_does_not_change_students():
    rng = np.random.default_rng(192)
    n = 6
    design = rng.normal(size=(n, 512))
    p = np.full((n, 17), 1/17.)
    x = dict(anchor=p, q=np.stack([p, p], 1))
    w = np.zeros((256, 17*(len(tr.TARGETS)+1)))
    intercept = np.zeros(w.shape[1])
    model = tr.Solution(w, intercept, np.zeros((len(tr.TARGETS), 17)), 12, .1)
    out, reconstructed = tr.deploy(design, x, dict.fromkeys(tr.ROLES, model))
    assert len(out) == len(tr.TARGETS)+1
    for key in tr.ROLES:
        np.testing.assert_array_equal(reconstructed[key], 0.)
        for preds in out.values():
            np.testing.assert_allclose(preds[key], p, atol=1.e-15)
