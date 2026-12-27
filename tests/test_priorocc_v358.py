import numpy as np
from tools.eval import events_v358 as law


def test_source_to_target_direction_and_visibility():
    start = np.full((200,200,16),17,dtype='u1')
    end = start.copy()
    visible = np.ones_like(start,dtype=bool)
    seen = np.zeros_like(visible)
    start[10,0,0] = 4
    visible[19,0,0] = False
    seen[[0,11,12,20],0,0] = True
    end[[0,12,20],0,0] = 4
    end[11,0,0] = 11
    change = np.eye(4)
    change[0,3] = .4
    pair = law.pair(start,visible,end,seen,change)
    counts = law.histogram(*pair,end)
    assert counts.sum()==4 and counts[18,4,4]==2 and counts[4,11,11]==1
    events = law.totals(counts,4)
    assert events['hit']==events['enter']==events['leave']==events['surface']==1
    assert events['unknown']==events['found']==2 and events['ghost']==events['keep']==0


def test_static_pose_and_old_class_residue():
    start = np.full((200,200,16),17,dtype='u1')
    present = np.zeros_like(start,dtype=bool)
    end = start.copy()
    present[3:5,4,8] = True
    start[3:5,4,8] = 7
    end[3,4,8] = 7
    pair = law.pair(start,present,end,present,np.eye(4))
    count = law.histogram(*pair,start)
    e = law.totals(count,7)
    assert e['keep']==e['stay']==e['ghost']==e['leave']==e['clear']==1
    assert e['enter']==e['free']==e['unknown']==0
