import pytest
import torch

from tools.eval import audit_teacher_intervention as probe


def test_mapping_ignores_sky_and_merges_people():
    x = torch.zeros(1,19,2,2)
    x[0,10,0,0],x[0,11,1,0],x[0,12,0,1],x[0,13,1,1] = 1,1,1,1
    p = probe.mapped(x).flatten()
    assert p[7]==pytest.approx(2/3) and p[4]==pytest.approx(1/3)
    assert p.sum()==pytest.approx(1)
    x.zero_()
    x[:,10]=1
    assert probe.mapped(x).sum()==0


def test_intervention_rescues_and_damage_both_count():
    gt = torch.tensor([7, 7, 4, 4, 17])
    labels = torch.tensor([4,7,7,4,17])
    change = torch.tensor([7,4,4,4,4])
    before = torch.eye(18)[labels]*4
    after = torch.eye(18)[change]*4
    stats = probe.counts(gt,before,after)
    assert stats['corrected'].sum()==2 and stats['broken'].sum()==2
    assert stats['n'][7]==2 and stats['corrected'][7]==1
    assert stats['broken'][17]==1 and stats['delta_p'][17]<0
    assert stats['delta_p'][4]>0 and stats['delta_p'][7]==pytest.approx(0.)
    assert stats['union'][4]==4 and stats['tp'][4]==2
    assert stats['union'][7]==2 and stats['tp'][7]==1
    assert probe.miou(stats)==pytest.approx((.5+.5)*100/17)
    assert probe.miou(probe.counts(gt,before,before))==pytest.approx((1/3+1/3)*100/17)
