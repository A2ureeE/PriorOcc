"""Synthetic controls for equal-size context comparisons and log exclusion."""
import numpy as np
import pytest

from tools.eval import assignment_v192 as assign, capture_v192 as capture
from tools.eval import context_v192 as context


def sample(n=4224):
    one = np.eye(17, dtype=np.float32)
    anchor = one[np.arange(n) % 17]
    q = np.stack((anchor, anchor[:, ::-1]), 1)
    return dict(anchor=anchor, q=q, average=q.mean(1), mass=np.tile([.3, .2], (n, 1)),
                candidate=np.tile([4, 8], (n, 1)), band=np.tile([.4, .2], (n, 1)),
                profile=np.ones((n, 7), np.float32))


def test_whole_log_filter():
    logs = dict(a=1, b=2, c=3, d=4, e=4, f=4)
    folds = dict(A='ab', B='cd', C='ef')
    out = capture.partitions(folds, logs)
    assert out['A']['test'] == ['a', 'b']
    assert out['B']['excluded'] == ['d']
    assert out['C']['test'] == []
    for r in out.values():
        assert not {logs[s] for s in r['train']}.intersection(logs[s] for s in r['test'])
    with pytest.raises(ValueError):
        capture.partitions(dict(folds, C='ed'), logs)


def test_remote_mean_never_leaks_nearest_or_local_features():
    data = np.zeros((4224, 2), np.float32)
    data[0, 0] = 1.
    data[1, 1] = 1.
    row, far, near = context.surroundings(data)
    np.testing.assert_allclose(row[0], [1./44., 1./44.])
    np.testing.assert_array_equal(far[:2], 0.)
    np.testing.assert_allclose(far[2], [1./41., 0.])
    np.testing.assert_allclose(far[43], [1./42., 1./42.])
    np.testing.assert_allclose(near[0], [0., .5])
    np.testing.assert_allclose(near[1], [1./3., 0.])
    for block in (row, far, near):
        np.testing.assert_array_equal(block[704:], 0.)


def test_teacher_swaps_have_equal_width_and_do_not_affect_student():
    soft = np.zeros((6, 19, 32, 88), np.float16)
    soft[:, 0] = 1.
    a, arms = context.design(sample(), soft)
    soft[0, 0, :2, :2] = 0.
    soft[0, 11, :2, :2] = 1.
    b, other = context.design(sample(), soft)
    assert len({len(ids) for k, ids in arms.items() if k not in ('original', 'own', 'fine')}) == 1
    for k, ids in arms.items():
        np.testing.assert_array_equal(other[k], ids)
    np.testing.assert_array_equal(a[:, arms['student']], b[:, arms['student']])
    np.testing.assert_array_equal(a[704:], b[704:])
    for k in ('row', 'local', 'aligned'):
        assert np.any(a[0, arms[k]] != b[0, arms[k]])
    np.testing.assert_array_equal(a[0, arms['far']], b[0, arms['far']])


def test_correct_assignment_is_not_common_class_gain():
    a = np.array([[.7, .1, .2], [.2, .7, .1], [.4, .4, .2]])
    b = np.array([[.1, .7, .2], [.6, .3, .1], [.4, .4, .2]])
    classes = np.tile([0, 1], (3, 1))
    score = assign.margin(a, b, classes)
    np.testing.assert_allclose(score, [.6, -.4, 0.])
    delta = np.array([.01, -.03, .02])
    np.testing.assert_allclose(assign.margin(a+delta, b+delta, classes), score)
    np.testing.assert_allclose(assign.margin(a, b, classes[:, ::-1]), -score)


def test_assignment_targets_must_be_distinct_and_supported():
    x = sample(5)
    y = dict(land=np.array([[7, 1], [2, 2], [-1, 3], [4, 17], [3, 7]]),
             hc=np.array([[7, 1, -1, -1], [2, 3, 2, -1], [1, 2, 3, 4],
                          [1, 2, 2, 2], [1, -1, -1, -1]]),
             hd=np.array([[3, 9, 0, 0], [3, 5, 8, 0], [3, 4, 8, 8],
                          [5, 7, 8, 9], [8, 0, 0, 0]]))
    places, bands = assign.competing(x, y)
    np.testing.assert_array_equal(places[1], [1, 0, 0, 0, 1])
    np.testing.assert_array_equal(bands[1], [1, 0, 0, 1, 0])
    np.testing.assert_array_equal(bands[2], [[7, 1], [1, 2]])
