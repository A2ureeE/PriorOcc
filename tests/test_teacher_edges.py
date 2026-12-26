"""CPU-only checks of paired teacher-edge measurement, not model performance."""
import numpy as np
import pytest
import torch

from tools.eval import audit_teacher_edges as audit


def inputs():
    # TL, BL, TR, BR. Building and wall merge into manmade, sky is ignored.
    label = torch.tensor([[[2,10,0,0], [3,11,0,0]]])
    q = torch.nn.functional.one_hot(label,19).permute(0,3,1,2)
    return q.half(), (q*64).byte()


def test_alignment_mapping_common_support_and_shift_no_wrap():
    values, mapped = audit.scores(*inputs())
    assert values.shape == (6,2,5)
    np.testing.assert_array_equal(values[:,0,0],1)
    np.testing.assert_array_equal(values[:,0,1],1)
    assert values[0,0,2] == 0
    np.testing.assert_array_equal(mapped[:,0], [True,False,True,False,True,False])
    np.testing.assert_array_equal(values[:,0,3],0)
    assert np.isnan(values[:,1,3]).all()
    assert mapped[:,1].all()


def test_distinct_controls_pair_identity_and_soft_variation():
    q, hard = inputs()
    q[0,:,0,1] = q[0,:,0,0]
    q[0,:,1,1] = .5*q[0,:,1,0]+.5*q[0,:,0,0]
    values, _ = audit.scores(q,hard)
    expected = [1.,0.,.5,1.,.5,.5]
    np.testing.assert_allclose(values[:,0,0],expected)
    np.testing.assert_allclose(values[:,0,4],np.array(expected)[[4,0,3,2,5,1]])


def test_gap_threshold_and_strata_share_pairs():
    hits = (torch.tensor([[0,0],[3,2],[4,3],[4,3]]),torch.tensor([[4,0],[4,1],[7,-1],[7,1]]))
    valid, cls, gap = audit.outcomes(hits)
    assert valid.sum() == 9
    np.testing.assert_array_equal(cls[:,0],[0,1,1,1,1,0])
    np.testing.assert_array_equal(gap[:,0],[0,1,1,0,0,0])
    events, local = audit.frame(*inputs(),hits)
    rows = list(audit.report('fake',[events],local))
    paired = [r for r in rows if r['support']=='common' and r['stratum']=='all']
    assert len(paired) == 2*len(audit.METHODS)
    assert {r['pairs'] for r in paired} == {3}
    assert {r['gt_pairs'] for r in paired} == {9}
    assert all(r['method'] in ('soft19','hard19') for r in rows if r['support'] != 'common')


def test_ties_fixed_rule_and_empty_slices():
    r = audit.summarize(np.array([0.,.5,.5,1.]),np.array([0,0,1,1],bool))
    assert r['auroc'] == .875
    assert r['recall'] == 1 and r['fpr'] == .5
    assert r['precision'] == pytest.approx(2/3)
    empty = audit.summarize(np.array([]),np.array([],bool))
    assert empty['auroc'] is empty['recall'] is empty['precision'] is None


def test_within_cell_auc_weights_cells_equally():
    # Cell 0 has two positive-negative comparisons. Cell 1 has only one.
    values = np.array([[1.,.5], [0.,.5], [0.,1.]])[:,:,None]
    valid = np.array([[1,1],[1,1],[1,0]],bool)
    truth = np.array([[1,1],[0,0],[0,1]],bool)
    n, wins = audit.within_auc(values,valid,truth)
    assert n == 2 and wins[0]/n == .75


def test_reject_wrong_fold_and_swapped_tokens(monkeypatch):
    train = list(range(242))
    monkeypatch.setattr(audit.bench,'scene_split',lambda names,fold:(train,[]))
    pack = dict(scenes=[],gt_paths=[f'path/{i}/labels.npz' for i in train])
    cache = dict(train=train, tokens=list(map(str,train)),
                 soft=torch.zeros(1,dtype=torch.float16).expand(242,6,19,32,88),
                 hard=torch.zeros(1,dtype=torch.uint8).expand(242,6,19,32,88))
    assert audit.check(cache,pack) == train
    with pytest.raises(ValueError,match='identities'):
        audit.check(dict(cache,tokens=cache['tokens'][::-1]),pack)
    with pytest.raises(ValueError,match='training'):
        audit.check(dict(cache,train=train[1:]+[999]),pack)
