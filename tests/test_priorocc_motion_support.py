import numpy as np

from tools.eval import audit_motion_support as audit


def test_support_projects_anchor_shape_into_future_ego_with_motion_before_turn():
    turn = np.array([[0., -1., .4], [1., 0., -.8], [0., 0., 1.]])
    x = np.array([1., .2, .4])
    past = x - [.4, 0., 0.]
    goal = x + [.8, 0., 0.]
    cases = audit.hypotheses(x, past, goal, 2, turn, np.eye(3))
    pose, shift = cases['cv']
    np.testing.assert_allclose(shift, [.8, 0.])
    expected = audit.apply(x + np.r_[shift, 0.], pose)
    np.testing.assert_allclose(expected, [.2, 1., .4])
    assert not np.allclose(audit.apply(x, pose)[:2]+shift, expected[:2])
    # Changing future supervision must not affect the annotated-history extrapolation.
    for m in ['hold','static','cv']:
        changed = audit.hypotheses(x, past, goal * 3., 2, turn, turn)
        for a,b in zip(changed[m], cases[m]):
            np.testing.assert_array_equal(a,b)


def test_support_counts_only_the_matched_visible_source_voxel():
    idx = np.array([[100,100,4], [99,99,2]])
    source_ids = np.ravel_multi_index(idx.T, audit.SHAPE)
    xyz = (idx+.5) * audit.motion.STEP + audit.motion.ORIGIN
    queries = np.vstack([xyz, xyz[0] + [.4,0.,0.], xyz[0]+[80.,0.,0.]])
    assert audit.coverage(source_ids, queries).tolist()==[True,True,False,False]


def test_support_is_voxel_weighted_and_preserves_unsupported_measurements():
    base = dict(category=4,status='moving',step=1,method='cv',xy_error_m=.2,
                vacated=0,ghosts=0,entered=0,arrived=0)
    rows = [dict(base,target=9,recovered=8),dict(base,target=1,recovered=0)]
    result, = audit.aggregate(rows)
    assert result['recovered_pct'] == 80.
    assert result['ghosts_pct'] == result['arrived_pct'] == ''
