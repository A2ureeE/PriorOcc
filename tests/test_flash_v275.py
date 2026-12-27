import numpy as np
import pytest
from tools.eval import flash_v275 as report


def test_evaluator_skips_only_empty_unions():
    cm = np.zeros((2,5,18,18),np.int64)
    cm[:,:,2,2] = 2
    cm[:,:,17,17] = 10
    cm[1,:,17,6] = 1
    score,count = report.official(cm)
    np.testing.assert_array_equal(score[0],100.)
    np.testing.assert_array_equal(score[1],50.)
    np.testing.assert_array_equal(count[0],1)
    np.testing.assert_array_equal(count[1],2)
    with pytest.raises(ValueError):
        report.official(0*cm)


def test_fixed_class_count_and_temporal_average():
    cm = np.zeros((2,5,18,18),np.int64)
    cm[:,:,7,7] = 3
    cm[:,:,17,17] = 10
    cm[1,0,7,7] = 2
    cm[1,0,7,17] = 1
    cm[:,1:4,7,7] = 0
    cm[:,1:4,7,17] = 1
    row,labels = report.stats('test','all',cm)
    assert np.isclose(row['now'],100*(1+2/3)/2/17)
    assert np.isclose(row['future'],25/17)
    assert labels[7]['tp']==2.5 and labels[7]['fn']==.5
    assert labels[7]['two']==100.
