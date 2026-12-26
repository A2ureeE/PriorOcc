"""Small CPU tests for held-scene pair assignment and its negative controls."""
import numpy as np
import torch

from tools.eval import audit_teacher_pairing as audit


def examples():
    # Two valid TL-BL pairs in a single frame, opposite class assignments.
    # Invented 19-way IDs need no correspondence to the student taxonomy.
    labels = torch.tensor([[[18, 2, 2, 18], [2, 18, 18, 2]]])
    q = torch.nn.functional.one_hot(labels,19).permute(0,3,1,2)
    hits = (torch.tensor([[3,3],[1,1],[7,7],[8,8]]),
            torch.tensor([[4,7],[7,4],[-1,-1],[-1,-1]]))
    parts = [audit.examples(q.half(),(q*64).byte(),hits,i,i) for i in range(2)]
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def test_pair_assignment_controls():
    data = examples()
    np.testing.assert_array_equal(data['pair'],[0]*4)
    np.testing.assert_array_equal(data['cell'],np.arange(4))
    np.testing.assert_array_equal(data['sign'],[1,-1,1,-1])
    np.testing.assert_array_equal(data['delta'],[2]*4)
    for depth in (False,True):
        scores, known = audit.predict(data,np.ones(4,bool),depth)
        assert known.all()
        np.testing.assert_allclose(scores, np.tile([.5,.5,1.,1.,1.,0.,.5,0.],(4,1)))


def test_held_out_direction_not_used_to_fit():
    data = examples()
    data['sign'][data['scene']==1] *= -1
    scores, known = audit.predict(data,np.ones(4,bool),False)
    assert known.all()
    assert (scores[:,4]==0).all()
    scores, known = audit.predict(data,data['scene']==0,False)
    assert not known.any()
    assert (scores==.5).all()


def test_equal_depth_is_excluded_only_from_distance_task():
    data = examples()
    data['delta'][:2] = 0
    rows = list(audit.report(data,['a','b']))
    subset = {r['task']: r for r in rows if r['scene']=='all' and r['group']=='pedestrian'
              and r['method']=='geo_soft19'}
    assert subset['quadrant']['pairs'] == 4
    assert subset['depth']['pairs'] == 2
    assert subset['depth']['supported'] == 0
    assert subset['quadrant']['delta_pp'] == 50.
    for row in rows:
        np.testing.assert_allclose(row['delta_pp'], row['repaired_pp']-row['broken_pp'], atol=1e-10)


def test_macro_denominators_and_reversal():
    count, avg = audit.grouped_mean(np.array([[.5,0.],[.5,0.],[1.,1.]]),np.array([3,3,8]))
    assert count == 2
    np.testing.assert_allclose(avg,[.75,.5])
    features = np.array([[1.,-2.],[-2.,3.]])
    target = np.array([1.,-1.])
    np.testing.assert_allclose(audit.fit(features,target),audit.fit(-features,-target))
    np.testing.assert_allclose(audit.credit(np.array([.1,-.1,0]),1.),[1,0,.5])
