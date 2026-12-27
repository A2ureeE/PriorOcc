import numpy as np

from tools.eval import backproject_v190 as earlier


def test_projected_height_shift_and_clipping_use_target_to_source_pose():
    old = np.eye(4)
    new = np.eye(4)
    ids = np.array([0,1,16])
    assert np.array_equal(earlier.project(ids,old,new),ids)
    new[2,3] = -.4
    assert np.array_equal(earlier.project(ids,old,new),[-1,0,-1])
    new[2,3] = 0.
    old[1,3] = .4
    assert np.array_equal(earlier.project(ids,old,new),[-1,-1,0])


def test_absence_of_surface_is_not_automatically_visible_free_space():
    y = np.full(64,17,np.uint8)
    y[16] = 4
    y[32] = 11
    mask = np.zeros(64,bool)
    mask[[0,32]] = True
    x = earlier.events(y,mask,np.array([2,18,34,48]),np.array([0,16,32,-1]))
    count = dict(zip(earlier.FIELDS,x.sum(0)))
    assert count['no_lower_cell']==1 and count['all_lower_hidden']==1
    assert count['lower_visible_air']==1 and count['lower_visible_car']==0
    assert count['lower_stored_car']==1 and count['lower_stored_ground']==1
    assert count['seen_free']==1 and count['seen_car']==0 and count['seen_ground']==1
    assert count['same_below']==3 and count['outside']==1
