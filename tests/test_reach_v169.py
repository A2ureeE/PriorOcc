import numpy as np
import pytest

from tools.eval import reach_v169 as reach


def pos(x,y,z=0):
    return (200*x+y)*16+z


def test_translated_points_keep_height_and_drop_outside_positions():
    source = np.array([pos(0,0,1),pos(0,0,2),pos(199,198,1)])
    v = np.array([[.4,.8],[.4,.8],[.4,.8]])
    assert np.array_equal(reach.shifted(source,v),[pos(1,2,1),pos(1,2,2)])
    assert np.array_equal(reach.shifted(source,-v),[pos(198,196,1)])
    assert np.array_equal(reach.shifted(source,[0.,0.]),source)
    with pytest.raises(ValueError):
        reach.shifted(source,[np.nan,0.])


def test_physical_velocity_mapped_to_correct_pillars():
    src = np.array([pos(8,9,1),pos(9,3,1),pos(9,3,9)])
    vel = np.array([[1.,2.],[3.,4.]])
    assert np.array_equal(reach.expanded(src,vel),vel[[0,1,1]])
    with pytest.raises(ValueError):
        reach.expanded(src,vel[:1])


def test_collective_paths_are_distinct_from_static_replacement():
    q = np.array([pos(6,3,1),pos(5,3,1),pos(4,3,2)])
    src,old = np.array([pos(5,3,1)]),np.array([pos(4,3,2)])
    grid = np.column_stack([np.arange(40000)]*2)
    p = reach.paths(q,src,old,grid,grid[:,0],{'history':[.4,0.]})
    assert p['world'].tolist()==[False,True,False]
    assert p['four'].tolist()==[False,True,True]
    assert p['history'].tolist()==[True,False,False]
    assert p['history_replace'].tolist()==[True,True,True]
    assert p['history_union'].tolist()==[True,True,True]
    grid[q[1]//16,0] = -1
    assert not reach.paths(q,src,old,grid,grid[:,0],{})['world'].any()


def test_actual_ego_control_uses_true_pose_only_on_future_path():
    src = np.array([pos(5,2,3)])
    q = np.array([pos(5,4,3)])
    table = np.column_stack([np.arange(40000)]*2)
    truth = table[:,0].copy()
    truth[q//16] = src//16
    p = reach.paths(q,src,np.array([],np.int64),table,truth,
                    {'future':[0.,0.],'future_ego':[0.,0.]})
    assert not p['future'][0] and p['future_ego'][0]
