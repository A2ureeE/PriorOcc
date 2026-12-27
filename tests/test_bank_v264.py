import numpy as np
import torch
import pytest
from tools.eval import bank_v264 as b, cross_v264 as c


def test_dense_5d_readout_counts_agree_with_masked_cpu():
    g = np.random.default_rng(732)
    truth = g.integers(0,20,(5,200,200,16),dtype=np.uint8)
    visible = g.random(truth.shape)<.20
    visible[3] = False
    pred = g.integers(0,18,(3,*truth.shape),dtype=np.uint8)
    ids = np.flatnonzero(visible&(truth<18))
    encoded = truth.flatten()[ids].astype(np.int32)*18+324*(ids//640000)
    plan = b.Score(0,True,None,torch.from_numpy(ids.astype(np.int32)),encoded)
    counts = b.count(list(torch.from_numpy(pred)),plan)
    for n,draw in enumerate(pred):
        for k in range(5):
            ref = c.x.t.mini_scores.confusion(truth[k],visible[k],draw[k])
            np.testing.assert_array_equal(ref,counts[n,k])


def test_wrong_size_or_identity_is_rejected():
    with pytest.raises(ValueError):
        b.count([torch.zeros((1,200,200,16),dtype=torch.uint8)],None)
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        c.decode('same-flat-cameratable')
    for arm in c.ARMS:
        assert '-'.join(c.decode(arm))==arm


def test_preparing_a_split_checks_isolation_even_for_unlabelled_frames():
    from types import SimpleNamespace
    data = SimpleNamespace(ids=[10,11],scenes=['one','one'],geometry={'gaps':np.array([[0.,0.],[0.,.5]])},
                           anchors=set())
    labels = ({10:None,11:None},{10:None,11:None})
    assert list(b.checked(labels,data,[0,1]))==[(0,10,True),(1,11,False)]
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        list(b.checked(labels,data,[0]))
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        list(b.checked(({11:None},{11:None}),data,[1]))
