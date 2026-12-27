"""Joint ground and body evidence, independent of the motion model."""
import numpy as np
import pytest

from tools.eval import evaluate_v210 as run
from tools.eval import report_v210 as report


def sample(kind='departed'):
    key = (2,'scene',10,1,'unique','source',kind,3)
    positions = np.array([1,4,17,21,33,37])
    body = 17 if kind=='departed' else 4
    truth = np.array([11,body,12,body,14,body])
    base = np.array([11,4,12,body,17,body])
    alt = np.array([11,body,13,body,14,body])
    pred = np.stack([alt if method=='both_all' else base for method in run.ARMS])
    jobs = [(key,(positions[::2],positions[1::2]))]
    return jobs,positions,truth,pred


def events(args):
    fields = (*run.GROUND,'method',*run.FLOOR)
    return [dict(zip(fields,r)) for r in run.surface_score(*args)]


def test_floor_joint_checks_same_column_and_both_correctness_changes():
    rows = events(sample())
    report.verify_events(rows)
    frozen = rows[run.ARMS.index('frozen')]
    alt = rows[run.ARMS.index('both_all')]
    assert frozen['hit']==2 and frozen['body']==2 and frozen['joint']==1
    assert alt['hit']==2 and alt['body']==3 and alt['joint']==2
    assert alt['corrected']==1 and alt['damaged']==1
    assert alt['new_joint']==2 and alt['lost_joint']==1
    assert frozen['body_car']==1 and alt['body_car']==0
    rows[0]['new_joint'] += 1
    with pytest.raises(ValueError,match='correction'):
        report.verify_events(rows)


def test_parked_car_keeps_positive_body_as_a_control():
    rows = events(sample('parked'))
    report.verify_events(rows)
    assert all(r['body']==r['body_car']==3 for r in rows)
    with pytest.raises(ValueError,match='Missing'):
        report.verify_events(rows[1:])
    with pytest.raises(ValueError,match='duplicate'):
        report.verify_events(rows+rows[:1])
    rows[0]['body_car'] = 2
    with pytest.raises(ValueError,match='Invalid'):
        report.verify_events(rows)


def test_reject_mismatched_event_label_or_non_surface():
    for i,c in ((0,17),(1,4)):
        args = sample()
        args[2][i] = c
        with pytest.raises(ValueError,match='ground'):
            events(args)


def test_effects_do_not_equate_two_distinct_errors_with_fix():
    truth = np.array([4,17,11,7,17,4,12])
    ref = np.array([4,17,11,4,12,0,7])
    alt = np.array([17,4,4,7,11,4,12])
    pred = np.stack([alt if m=='cover' else ref for m in run.ARMS])
    scores = dict(run.effects(truth,pred))
    assert scores['cover']==(7,3,3,1,1,1,1,1,0,1)
    assert scores['frozen']==(0,)*len(run.CHANGES)
    cm = np.bincount(18*truth+alt,minlength=18*18).reshape(18,18)
    stats = dict(zip(report.GLOBAL,report.labels(cm)))
    assert stats['empty_fp']==2 and stats['surface_tp']==1 and stats['surface_fp']==1
    assert stats['correct']==3

def test_triple_uses_same_track_horizon_and_joint_witness():
    rows = events(sample())
    key = dict(scene=report.v174.SCENES[0],anchor=10,track='unique',step=1)
    for item in rows:
        item.update(key)
    values = np.array([[2 if name=='both_all' else 1,0] for name in run.ARMS])
    record = dict(key,cls=4,entered=2,vacated=4,target=0,values=values)
    unrelated = dict(record,track='other')
    later = dict(record,step=2)
    report.verify_events(rows)
    result = report.paired([record,unrelated,later],rows)
    assert all(q[0]==.5 for q in result)
    n,ref = result[.5,'all','track','frozen']
    _,alt = result[.5,'all','track','both_all']
    assert n==(1,1,1,3,2,4)
    assert np.allclose(ref,[50.,200/3,200/3,100/3,100/6,0.,0.,0.])
    assert np.allclose(alt,[100.,200/3,100.,200/3,200/3,100/6,100/6,100/6])
