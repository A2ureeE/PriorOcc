import numpy as np
import pytest
from tools.eval import audit_pedestrian_crossover as x


def test_paired_errors_with_free_and_occupied_competitors():
    gt = np.array([7,7,7,7,7,7,4,4,17,17])
    a = np.array([7,7,7,17,4,17,4,7,7,17])
    b = np.array([7,17,4,7,7,17,7,4,17,7])
    d = np.zeros(len(gt),int)
    matrix = x.hist(gt,a,b,d)
    m = x.summary(matrix[0])
    assert m['gt']==6 and m['tp']==3 and m['base_tp']==3
    assert m['miss_free']==2 and m['miss_other']==1
    assert m['fp_free']==1 and m['fp_other']==1
    assert m['lost']==2 and m['recovered']==2
    assert m['fp_added']==2 and m['fp_removed']==2
    assert m['iou']==pytest.approx(37.5)
    assert m['fn_pp']+m['fp_pp']==0
    m = x.summary(x.hist(gt,a,np.full_like(b,17),d).sum(0))
    assert m['fn_pp']+m['fp_pp']==pytest.approx(-37.5)
    assert not matrix[1:].any()


def test_strata_aggregate_and_reject_bad_class():
    gt = np.array([7,7,7,17])
    a,b = np.array([17,7,7,7]),np.array([7,17,17,7])
    h = x.hist(gt,a,b,np.array([0,0,1,2]))
    assert h.sum()==4
    r = x.summary(h.sum(0))
    assert r['iou']==25 and r['lost']==2 and r['recovered']==1
    with pytest.raises(ValueError):
        x.hist(gt,a,b+1,np.zeros(4,int))
