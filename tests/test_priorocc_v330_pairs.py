import itertools
import numpy as np
from projects.priorocc31 import sampling as base, paired as p


def test_pairs_cover_the_maximum_possible_conflicts_and_never_duplicate():
    for n in range(1,9):
        for seq in itertools.combinations_with_replacement([0,2,17],n):
            labels = np.asarray(seq)
            want = min(n//2,n-np.bincount(labels).max())
            cell = np.zeros(n,dtype=np.int64)
            pop = base.Population(np.arange(n),labels,cell,np.ones(n,dtype=np.int64))
            pair,rest = p.units(pop)
            assert len(pair)==want
            assert (labels[pair[:,0]]!=labels[pair[:,1]]).all()
            np.testing.assert_array_equal(np.sort(np.r_[pair.ravel(),rest]),np.arange(n))


def test_marginal_invariance_and_rare_categories():
    rng = np.random.default_rng(12)
    y = np.full(base.NATIVE,17,dtype=np.int64)
    y[:2000] = rng.integers(0,18,2000)
    known = np.arange(base.NATIVE)<9000
    pop = base.population(y,known)
    for count in (512,2048,8999,9000):
        ids,w = p.select(pop,count,rng)
        assert len(ids)==len(np.unique(ids))==count and (w>0.).all()
        np.testing.assert_allclose(np.bincount(y[ids],weights=w)*len(y[known])/count,
                                   np.bincount(y[known]))


def test_empty_and_balanced_populations():
    for a in (np.zeros(512,dtype=np.int64),np.arange(512)%2):
        pop = base.Population(np.arange(512),a,np.arange(512)//8,np.repeat(a.max(),512))
        ids,w = p.select(pop,256,np.random.default_rng(0))
        assert len(ids)==256
        np.testing.assert_allclose(w,1.)
