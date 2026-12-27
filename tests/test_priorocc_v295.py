from collections import namedtuple
import numpy as np
import pytest
from tools.eval import enlarge_v295 as e

Track = namedtuple('Track','site observed velocity weight')


def track(sites):
    n = len(sites)
    return Track(np.asarray(sites,'i8'),np.arange(n*2).reshape(n,2),np.ones((n,2)),np.ones(n))


def test_no_wrap_or_reassignment():
    to,idx = e.candidates(np.array([0]),np.array([False,True,False,False,False,False]),(2,3))
    assert sorted(to.tolist())==[3,4] and not idx.any()
    t = track([199])
    packet = np.zeros((200,200,25))
    packet[1,199,0] = 1
    out = e.build(t,packet,np.zeros((80000,20)))
    assert out['geometry'].site.tolist()==[198,199,398]
    assert out['prior'].site.tolist()==out['raw'].site.tolist()==[199]


def test_unique_donor_and_class_evidence():
    t = track([0,2])
    t.weight[0] = .6
    packet = np.zeros((200,200,25),dtype='f2')
    packet[0,0,2] = packet[0,1,2] = packet[0,2,1] = 1.
    field = np.zeros((80000,20),dtype='f2')
    field[1,2] = field[9,3] = 1.
    field[40000,2] = field[40008,2] = .5
    out = e.build(t,packet,field)
    for name,v in out.items():
        assert np.all(np.diff(v.site)>0)
        anchors = np.searchsorted(v.site,t.site)
        for orig,value in zip(t,v):
            np.testing.assert_array_equal(value[anchors],orig)
        if name=='base':
            continue
        i = np.flatnonzero(v.site==1).item()
        k = int(name in ('geometry','wrong'))
        np.testing.assert_array_equal(v.observed[i],t.observed[k])
        assert v.weight[i]==pytest.approx(t.weight[k])


def test_empty_and_unmatched_evidence():
    out = e.build(track([]),np.zeros((200,200,25)),np.zeros((80000,20)))
    assert set(out)==set(e.ARMS) and all(not len(v.site) for v in out.values())
    with pytest.raises(ValueError):
        e.candidates(np.array([-1]),np.zeros(6,bool),(3,2))
    v = np.array([[1.,0.],[0.,1.],[.5,.5],[0.,0.]])
    np.testing.assert_allclose(e.affinity(v,[0,1,2,3],[1,0,0,3]),[0.,0.,2**-.5,0.])
