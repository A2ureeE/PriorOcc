import numpy as np

from tools.eval import origins_v190 as origins


def test_only_visible_cars_uniquely_assigned_to_same_vehicle_are_matched():
    truth = np.array([4,4,17,11,14,4,255,15],np.uint8)
    mask = np.array([True]*5+[False,True,True])
    ids = np.arange(-1,len(truth))
    names = origins.category(ids,truth,mask,np.array([0]))
    assert names.tolist()==['outside','track','car','air','ground','ground','hidden','hidden','other']
