import numpy as np
from tools.eval import audit_v338 as audit


def test_mixed_overlap_weights_change_even_with_same_ground_truth():
    new = np.zeros((1,2,5,18,18))
    new[0,0,:,0,0] = 2
    new[0,1,:,0,0] = 8
    new[0,0,:,17,17] = 20
    new[0,1,:,17,17] = 20
    old = new.copy()
    old[0,0,:,17,17] -= 10
    old[0,0,:,17,0] += 10
    effect = audit.mean_split(new,old)
    np.testing.assert_allclose(effect['pooled'][0,:,0],50.)
    np.testing.assert_allclose(effect['equal'][0,:,0],100.*(1.-2./12.)/2.)
    assert np.all(effect['weight'][0,:,0]>0)
    np.testing.assert_allclose(effect['pooled'],effect['within']+effect['weight'])


def test_identical_models_and_missing_classes_do_not_create_gains():
    rng = np.random.default_rng(338)
    counts = rng.integers(0,5,size=(2,4,5,18,18))
    counts[:,:,:,7,:] = 0
    counts[:,:,:,:,7] = 0
    rows = audit.compare(counts,counts,['a','b','c','d'])
    assert len(rows)==36
    assert all(row['miou']==0 and row['vru']==0 and row['improved_classes']==0 for row in rows)
