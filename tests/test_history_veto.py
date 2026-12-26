"""Fixed-flux occupancy-only counterfactuals on CPU."""
import numpy as np
import pytest
import torch

from tools.eval import audit_history_veto as veto


def head():
    h = veto.fp.PathHead('flux')
    h.occupancy = veto.fp.PathHead('dual')
    return h.eval()


@pytest.mark.parametrize('k',[0,1,4])
def test_same_scores_as_original_head_and_current_weights(k):
    h = head()
    torch.manual_seed(106)
    with torch.no_grad():
        for p in h.parameters():
            p.normal_()
    x = torch.rand(64,6,18).half()
    x[:4,0] = 0
    x[4:10,1] = 0
    s,free = veto.gate(x,h,k)
    baseline = h.decide(x,k)
    assert torch.equal(s.masked_fill(free[0],17),baseline)
    ac = x.clone()
    ac[:,[1,3]] = 0
    assert torch.equal(free[1],h.occupancy(ac,k).argmax(1)==17)
    assert torch.equal(s,h(x,k)[:,:17].argmax(1))


def test_cold_and_missing_history_do_not_change_decisions():
    x = torch.rand(52,6,18)
    x[:,[1,3,4,5]] = 0
    x[0,0] = 0
    x[0,2] = 0
    x[0,2,17] = 1
    _,free = veto.gate(x,head(),0)
    assert torch.equal(free[0],free[1])
    assert torch.equal(free[0],free[2])


def test_dilution_distinct_from_free_vote_and_history_rescue():
    # A,C have ped mass .6 each, B,D instead vote car .6. The largest
    # individual class loses to free .4, but alignment preserves .6 vs .4.
    x = torch.zeros(4,6,18)
    x[:,[0,2],7] = .6
    x[:,[0,2],17] = .4
    x[:,[1,3],4] = .6
    x[:,[1,3],17] = .4
    x[1,[1,3],4] = 0
    x[1,[1,3],17] = 1
    x[2,[0,2],7] = .4
    x[2,[0,2],17] = .6
    x[2,[1,3],4] = 0
    x[2,[1,3],17] = 0
    x[2,[1,3],7] = 1
    # If no current occupied probability survives, alignment abstains.
    x[3,[0,2],7] = 0
    x[3,[0,2],17] = 1
    _,free = veto.gate(x,head(),2)
    assert free.T.tolist() == [[True,False,False], [True,False,True],
                               [False,True,False], [True,True,True]]


def test_transition_counts_exclude_irrecoverable_semantic_errors():
    gt = np.array([7,7,7,7,17,11])
    s = np.array([7,4,7,4,7,7])
    free = np.array([[1,1,0,0,1,0],[0,0,1,0,0,1],[0,0,0,0,1,0]],bool)
    stats,cm = veto.statistics(gt,s,free,dict(entered=[0,2],vacated=[4]))
    assert stats['veto_gt']==2 and stats['rescue_gt']==1
    assert stats['veto_useful']==stats['rescue_useful']==stats['veto_dilution']==1
    assert stats['veto_fp']==stats['rescue_fp']==1
    assert stats['full_entered']==stats['ac_entered']==1
    assert stats['full_vacated']==0 and stats['ac_vacated']==1
    assert (cm.sum((1,2))==6).all()
    assert stats['full_miss_free']==2 and stats['ac_miss_free']==1
