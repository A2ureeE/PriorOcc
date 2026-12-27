import numpy as np
import pytest
from hashlib import sha256
from types import SimpleNamespace

from tools.eval import score_v190 as score
from tools.eval import report_v190 as report


def test_common_target_has_five_forecasts_for_the_identical_departure():
    anchors = set(range(2,10))
    g = dict(start=5,target_frame=6,step=1,common_target=1)
    plan = score.schedule([g],anchors,['s']*15)
    for h in range(5):
        assert plan[6-h,h]['same_target',h]==[0]
    assert plan[5,0]['before',1]==[0]
    assert plan[5,1]['source',1]==[0]
    with pytest.raises(ValueError):
        score.schedule([dict(g,common_target=0)],anchors,['s']*15)
    with pytest.raises(ValueError):
        score.schedule([g],anchors,['a']*4+['b']*11)


def exam():
    truth = np.full(32,17,np.uint8)
    truth[[0,17]] = 11
    truth[20] = 4
    prediction = np.full(32,255,np.uint8)
    prediction[[0,4,17,18,20]] = [11,17,17,11,4]
    pos,body,reference = np.array([0,17]),np.array([4,20]),np.array([-1,-1])
    source = np.array([0,1])
    field = np.array([[11,0,11,1,1],[-1,-1,11,1,0]])
    return prediction,truth,pos,body,reference,source,field


def test_body_and_floor_have_independent_errors_and_visible_wrong_height_control():
    args = exam()
    actual = dict(zip(score.MEASURES,score.indicators(*args).T))
    assert actual['hit'].tolist()==[True,False]
    assert actual['body'].all()
    assert actual['joint'].tolist()==[True,False]
    assert actual['wrong_height'].tolist()==[False,True]
    assert actual['higher_hit'].tolist()==[False,True]
    assert actual['constant_exact'].tolist()==[True,False]
    assert actual['miss_recover'].tolist()==[False,True]
    assert actual['good_conflict'].tolist()==[True,False]
    assert not actual['ordinary'].any()


def test_unknown_body_and_missing_source_do_not_count_as_correct_free_or_valid_ring():
    args = exam()
    args[3][0] = -1
    args[5][1] = -1
    actual = dict(zip(score.MEASURES,score.indicators(*args).T))
    assert not actual['body'][0] and not actual['joint'][0]
    assert not actual['ring_present'][1] and not actual['center_present'][1]
    args[0][17] = 255
    with pytest.raises(ValueError):
        score.indicators(*args)


def test_ordinary_comparison_checks_class_and_height():
    args = exam()
    args[4][0] = 17
    with pytest.raises(ValueError):
        score.indicators(*args)
    args[4][0] = 16
    args[1][16] = 11
    args[0][16] = 11
    result = dict(zip(score.MEASURES,score.indicators(*args).T))
    assert result['ordinary_hit'].tolist()==[True,False]


def test_newly_visible_and_always_visible_partition_only_confirmed_sites():
    support = np.array([True,True,False])
    before = np.array([False,True,False])
    items = dict(score.populations(support,before,np.array([0,16,32]),
                 np.ones(48,dtype=np.int32)*11,'same_target','departed'))
    assert items['all_visible'].sum()==3 and items['all'].sum()==2
    assert np.array_equal(items['new_visibility']|items['also_visible_before'],support)
    assert items['class_11'].sum()==2 and items['class_13'].sum()==0


def test_track_scene_and_log_weighting_are_distinct():
    events = [dict(scene=s,track=t) for s,t in [('a','1'),('a','1'),('a','2'),('b','3'),('c','4')]]
    n = np.array([10,1,1,1,1])
    hits = np.array([[10.],[0.],[1.],[0.],[0.]])
    info,x = report.balance(events,n,hits,{'a':'r','b':'r','c':'s'})
    assert info==(3,2,4,5,14)
    assert np.isclose(x['column'][0],11./14)
    assert np.isclose(x['track'][0],.375)
    assert np.isclose(x['scene'][0],.25)
    assert np.isclose(x['log'][0],.1875)


def test_visible_digest_and_full_v169_digest_are_independently_verified():
    truth = np.array([4,17,255,4],np.uint8)
    seen = np.array([True,True,False,True])
    valid = np.flatnonzero(seen)
    e = SimpleNamespace(box={0:{'car':{'status':'moving'}},1:{'car':{'status':'moving'}}},
                        tracks=lambda _:dict(car=True))
    e.subsets = lambda i,t: [('car',4,'moving',f,np.array(ids)) for f,ids in
                            [('target',[0,3]),('vacated',[1]),('entered',[3])]]
    pair = (sha256(),sha256())
    assert score.fingerprint(pair,e,'s',0,1,1,truth,seen)==len(valid)
    expected = sha256()
    expected.update(str(('s',0,1,1)).encode())
    expected.update(valid.astype('<i8').tobytes())
    expected.update(truth[valid].tobytes())
    assert expected.hexdigest()==pair[0].hexdigest()
    r = score.ground.replay
    pred = {g:truth[valid] for g in r.GATES}
    r.rows(e,'s',0,1,1,valid,pred,np.zeros(3),np.zeros((3,2)),expected)
    assert expected.hexdigest()==pair[1].hexdigest()
    assert pair[0].hexdigest()!=pair[1].hexdigest()
