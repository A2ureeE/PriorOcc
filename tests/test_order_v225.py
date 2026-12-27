import numpy as np
import pytest

from tools.eval import support_v225 as s, order_v225 as o


def test_occlusion_free_and_missing_support_partition():
    p = np.array([[.1,.2,.3,.15,.25],[.1,.2,.3,.15,.25]])
    labels = np.array([[4,11,17,17,7],[7,7,17,17,11]])
    seen = np.array([[True,True,False,True,False]]*2)
    valid = np.ones_like(seen)
    y = np.where((labels<17)&seen,labels,255)
    raw,parts,groups = s.observations(p,y,valid,labels,seen)
    assert raw['mixed'].tolist()==[True,False]
    np.testing.assert_allclose(raw['minor'],[.1,0])
    np.testing.assert_allclose(raw['raw_minor'],[.2,.25])
    assert groups['near'].tolist()==[True] and not groups['far'][0]
    assert parts['hidden_empty'][0]==.3 and parts['visible_empty'][0]==.15


def test_dilation_splits_ties_and_shifts_never_wrap():
    a = np.array([[1,0,0,0]],bool)
    b = np.array([[0,0,1,0]],bool)
    w = np.array([[0.,1.,0.,0.]])
    small,total = s.tolerant(w,a|b|True,s.distances(a),s.distances(b),1)
    assert small[0]==.5 and total[0]==1.
    assert s.shift(w,2).sum()==0 and s.shift(w,-1)[0,2]==1.


def test_all_pairs_normalized_orientation_and_balance():
    a = np.array([[1,0,1],[0,0,1]],bool)
    b = ~a
    p = np.array([[.1,.5,.4],[.4,.1,.5]])
    r,lo,hi,y,w = o.pairs(a,b,p)
    assert (lo<hi).all() and np.array_equal(a[r,lo],y>0)
    np.testing.assert_allclose(w,[1/3,2/3,2/3,1/3])
    np.testing.assert_allclose(np.bincount(r,w),1.)
    stats = list(o.score(y,w,dict(near=np.ones(4),tie=np.zeros(4))))
    assert stats[0]['balanced']==50. and stats[1]['accuracy']==50.


def test_no_heldout_training_statistics_and_no_label_features():
    gram = np.array([[4.,1.],[1.,1.]])
    data = {1:(gram,np.array([1.,1.])),2:(gram,np.array([0.,1.]))}
    before = o.fit(data,1,2)
    data[1] = (gram*12.,np.array([-700.,300.]))
    np.testing.assert_array_equal(before,o.fit(data,1,2))
    with pytest.raises(ValueError):
        o.fit({1:data[1]},1,2)
    p = np.full((1,88),1/88)
    a = np.zeros_like(p,bool)
    b = np.zeros_like(a)
    a[0,4],b[0,25] = True,True
    design = lambda x,y:o.design(p,np.ones_like(a),p,np.array([20]),*o.pairs(x,y,p)[:3])[0]
    np.testing.assert_array_equal(design(a,b),design(b,a))
