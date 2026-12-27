import numpy as np
import pytest

from tools.eval import assess_v198 as assess
from tools.eval import reveal_v198 as reveal


def setup():
    col = np.array([0,2,3,4],np.int32)
    state = np.full((2,4,16),17,np.uint8)
    state[0,:,3] = 4
    state[1,1,5] = 4
    state[1,2,3] = 4
    state[1,3,0] = 12
    debit = np.zeros((4,16))
    debit[:,3] = .6
    arrival = np.zeros_like(debit)
    occupancy = np.full(80,17,np.uint8)
    occupancy[[0,32,48,64]] = 11
    occupancy[4] = 11
    visible = np.ones_like(occupancy,bool)
    x = dict(columns=col,labels=state)
    earlier = state[1].copy()
    earlier[:,0] = 11
    ring = np.zeros((4,16,4),np.uint8)
    ring[:,0,0] = 10
    gate,out = reveal.readout(*state,debit,arrival,earlier,np.zeros((4,16,4)),ring)
    pred = np.full((2,len(occupancy)),17,np.uint8)
    pred[:,(col[:,None]*16+np.arange(16)).ravel()] = state.reshape(2,-1)
    return x,gate,out,occupancy,visible,pred


def test_bounds_add_only_permitted_ground_cells_without_hiding_false_positives():
    x,gate,out,truth,mask,pred = setup()
    cm = assess.record.tp.confusion(truth,pred)[1]
    bound = dict(assess.upper_bounds(truth,mask,x,gate,cm))
    assert [int(m[11,11]) for m in bound.values()]==[2,3,4,5]
    mask[0] = False
    cm = assess.record.tp.confusion(truth[mask],pred[:,mask])[1]
    bound = dict(assess.upper_bounds(truth,mask,x,gate,cm))
    assert [int(m[11,11]) for m in bound.values()]==[1,2,3,4]


def test_scoring_slices_only_after_release_and_checks_untouched_sites():
    x,gate,out,truth,mask,pred = setup()
    mask[0] = False
    data,details,valid = assess.join(x,pred[:,mask],truth,mask,gate,out,[4,4,0,0,0],0.)
    assert np.array_equal(valid,np.arange(1,80)) and (data[:,0]==255).all()
    assert data[assess.ARMS.index('reclass'),64]==11
    assert (data[assess.ARMS.index('consensus'),valid]==pred[1,mask]).all()
    pred[0,18] = 5
    with pytest.raises(ValueError):
        assess.join(x,pred[:,mask],truth,mask,gate,out,[4,4,0,0,0],0.)


def test_corrections_are_separate_from_damage_and_error_class_changes():
    x,gate,out,truth,mask,pred = setup()
    data,_,valid = assess.join(x,pred,truth,mask,gate,out,[4,4,0,0,0],0.)
    records = {r[1]:dict(zip(assess.IMPACT,r[2:])) for r in assess.effects('all',valid,truth,data)}
    for name in reveal.RULES:
        assert records[name]['corrected']==1
        assert records[name]['damaged']==0 and records[name]['other_change']==0
    with pytest.raises(ValueError):
        list(assess.effects('incoming',valid,truth,data))
