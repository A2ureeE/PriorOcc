import numpy as np
import pytest

from tools.eval.audit_motion_budget import unique_regions, correction, measures


def test_dedup_and_partition_of_time_effects():
    r = unique_regions([
        ('a',4,'moving','vacated',np.array([1,2,3])),
        ('b',7,'moving','vacated',np.array([2,3,4])),
        ('c',4,'parked','target',np.array([5])),
        ('b',7,'moving','target',np.array([0])),
        ('b',7,'moving','entered',np.array([0]))])
    gt = np.array([7,17,17,17,17,4],dtype=np.uint8)
    old = np.array([7,4,17,7,17,4],dtype=np.uint8)
    pred = np.array([17,4,7,17,17,4],dtype=np.uint8)
    stats = measures(gt,pred,old,r)
    assert stats==dict(target=1,entered=1,vacated=4,entered_as_free=1,entered_other=0,
                       stale=2,stale_already_in_current=1,stale_added=1,stale_removed=1)
    diff = correction(gt,pred,r['vacated'])
    assert diff[17,4]==diff[17,7]==-1 and diff[17,17]==2
    assert not diff.sum(1).any()
    with pytest.raises(ValueError):
        unique_regions([('a',7,'moving','entered',np.array([0]))])


def test_empty_oracle_does_not_change_counts():
    r = unique_regions([])
    empty = np.empty(0,dtype=np.uint8)
    assert not correction(empty,empty,r['vacated']).any()
    assert not any(measures(empty,empty,empty,r).values())
