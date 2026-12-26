import numpy as np
import pytest

from tools.eval.decompose_priorocc_iou import split, report, check_seeds


def test_replication_seeds_are_explicit_and_exhaustive():
    assert check_seeds([3,2])==(2,3)
    for invalid in ((),[1],[0,0],[0,1,1],[2,-1]):
        with pytest.raises(ValueError):
            check_seeds(invalid)
    matrices = {(tag,'fixed',seed,h):np.eye(18,dtype=int)
                for tag in ('a','b') for seed in (2,3) for h in range(5)}
    rows = list(report(matrices,('a','fixed'),('b','fixed'),(2,3)))
    assert len(rows)==51 and all(x['delta']==0 for x in rows)
    with pytest.raises(KeyError):
        list(report(matrices,('a','fixed'),('b','fixed')))


def test_exact_and_symmetric_on_sparse_classes():
    rng = np.random.default_rng(73)
    a,b = (np.stack([rng.multinomial(i,np.full(18,1./18)) for i in range(18)])
           for _ in range(2))
    a[:,0] = 0
    b[:,0] = 0
    for cm in (a,b):
        cm[:,-1] += np.arange(18)-cm.sum(1)
    f,r = split(a,b),split(b,a)
    for key in ('delta','fewer_misses','fewer_class_fn','fewer_free_fp','fewer_class_fp'):
        np.testing.assert_allclose(f[key],-r[key],atol=1e-12)
        assert f[key][0]==0
    b[4,3] += 1
    with pytest.raises(ValueError):
        split(a,b)


def test_equal_pedestrian_recall_with_fewer_false_positives():
    a = np.eye(18,dtype=np.int64)
    a[17,7] = 2
    b = a.copy()
    b[17,7] -= 1
    b[17,17] += 1
    v = split(a,b)
    assert v['fewer_free_fp'][7]==pytest.approx(100/6)
    assert v['delta'][7]==pytest.approx(v['fewer_free_fp'][7])
    assert sum(v['contribution'])==pytest.approx(100/6/17)
    assert not v['fewer_misses'].any()
