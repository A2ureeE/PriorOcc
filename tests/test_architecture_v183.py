import numpy as np
import pytest
import torch
from tools.eval import architecture_v183 as a


def test_separate_prediction_fixes_and_false_positives():
    truth = np.array([4,7,17,1,17])
    label = np.array([4,4,2,3,5])
    active = np.array([False, True, True, True, False])
    result = a.interventions(truth,label,active)
    np.testing.assert_array_equal(result['actual'],[17,4,2,3,17])
    np.testing.assert_array_equal(result['fix_class'],[17,7,2,1,17])
    np.testing.assert_array_equal(result['fix_mask'],[4,4,17,3,17])
    with pytest.raises(ValueError):
        a.interventions(truth,truth,active)


def test_support_is_label_specific_and_aware_of_height_and_pruning():
    points = torch.tensor([[-39.8,-39.8,-.8],[-39.8,-39.8,-.4],[-39.4,-39.8,-.8]])
    q = torch.eye(17)[[4,7,16]]
    hook = a.Lift()
    assert hook.at_sites(q,None,None,4224,None,points[:2].index_select(0,torch.tensor([0,1,1]))) is q
    rows = a.site_counts(points,hook.data,np.array([0,1,2,3200,639999]),
                        np.array([4,16,7,4,7]),np.array([4,5,7,4,17]))
    np.testing.assert_array_equal(rows[4],[2,2,1,1,1,1,2,2,1,0])
    np.testing.assert_array_equal(rows[7],[2,0,0,1,0,1,1,1,1,0])
    np.testing.assert_array_equal(rows[16],[1,1,1,1,1,1,1,0,0,0])


def test_true_motion_source_is_inverted_in_the_right_coordinate_frame():
    old = dict(translation=[2.,-5.,3.],rotation=[1.,0.,0.,0.])
    new = dict(translation=[-4.,1.,7.],rotation=[2**-.5,0.,0.,2**-.5])
    world = np.array([[-4.,2.,7.],[-3.,1.,7.]])
    np.testing.assert_allclose(a.rigid(world,old,new),[[3,-5,3],[2,-6,3]],atol=1e-6)
    np.testing.assert_allclose(a.rigid(a.rigid(world,old,new),new,old),world,atol=1e-6)


def test_intervention_scores_and_support_guards():
    from tools.eval import report_v183 as r
    truth = np.array([4,4,7,7,17,17])
    label = np.array([4,7,4,7,4,7])
    active = np.array([True,True,False,False,True,False])
    pred = a.interventions(truth,label,active)
    rows = {k:np.bincount(truth*18+v,minlength=324).reshape(18,18) for k,v in pred.items()}
    r.verify(rows,0)
    actual = r.score(rows['actual'])
    assert actual['geo']==40 and actual['correct_pct']==25
    assert actual['wrong_pct']==25 and actual['missed_pct']==50
    assert r.score(rows['fix_mask'])['geo']==100
    assert r.score(rows['fix_class'])['geo']==40
    with pytest.raises(ValueError):
        r.verify(rows,1)
    rows['fix_mask'][1,1]+=1
    with pytest.raises(ValueError):
        r.verify(rows,0)


def test_averages_require_complete_paired_experiments():
    from tools.eval import report_v183 as r
    rows = [dict(seed=seed,step='0',n=2,rate=2*seed) for seed in (0,1)]
    assert r.means(rows,'seed','mean',('step',),2)[0]['rate']==1
    with pytest.raises(ValueError):
        r.means(rows[:1],'seed','mean',('step',),2)
    rows[1]['n']+=1
    with pytest.raises(ValueError):
        r.means(rows,'seed','mean',('step',),2)
