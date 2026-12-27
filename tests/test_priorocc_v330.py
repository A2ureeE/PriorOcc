import numpy as np
import pytest

from projects.priorocc31 import sampling as p


def test_quota_conservation_and_skew():
    rng = np.random.default_rng(91)
    for n in [np.array([1,1,130000]),np.array([1,2,4,5]),rng.integers(1,5000,54)]:
        for size in [len(n),len(n)+2,int(n.sum()-1),int(n.sum()),int(n.sum()//2)]:
            q = p.allocate(n,size)
            assert q.sum()==size and (q>0).all() and (q<=n).all()
    with pytest.raises(ValueError):
        p.allocate(np.ones(5,dtype=int),4)


def test_subcell_membership_ignores_unknown_and_hidden():
    labels = np.full(p.NATIVE,255,dtype=np.uint8)
    mask = np.zeros(p.NATIVE,bool)
    labels[:9] = [7,17,2,11,6,3,17,255,3]
    mask[:8] = True
    mask[5] = False
    result = p.population(labels,mask)
    np.testing.assert_array_equal(result.cell,[0,0,1,1,2,3])
    np.testing.assert_array_equal(result.border,[1,1,2,2,0,0])
    np.testing.assert_array_equal(p.paired(result,[0,1,2,4,5]),[1,1,0,0,0])


def test_corrected_draws_preserve_category_totals():
    rng = np.random.default_rng(12)
    labels = rng.integers(0,18,p.NATIVE)
    labels[500:] = 17
    mask = rng.random(p.NATIVE)>.85
    data = p.population(labels,mask)
    for mode in ('category','conflict'):
        ix,w = p.select(data,512,rng,mode)
        assert len(np.unique(ix))==512
        np.testing.assert_allclose(np.bincount(data.label[ix],weights=w)*len(data.label)/512,
                                   np.bincount(data.label))
