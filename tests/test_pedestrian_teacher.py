"""CPU controls for teacher conflict, abstention and actual CE scaling."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import audit_pedestrian_teacher as audit


def example(city_ids, foreground=.25, ped_logit=0.):
    net = SimpleNamespace(lifter=audit.b.pv7.JointEnergyLifterV7(64,17,88,rank=2))
    target = torch.nn.functional.one_hot(torch.tensor(city_ids),19).permute(0,3,1,2)
    raw = ((64*target).byte(),target.half())
    s = torch.zeros(1,17,1,1)
    s[:,7],s[:,11] = foreground,1-foreground
    base = torch.zeros_like(s)
    base[:,7] = ped_logit
    ds, dt = audit.gradients(net,base,s,raw,'binary')
    prediction = audit.targets(raw[0])
    hit = (torch.tensor([0]),torch.tensor([0]),torch.tensor([7]))
    vals = audit.measures(s,hit,prediction,(ds,dt),base,base+dt)
    return ds,dt,vals


def test_pooling_can_erase_the_foreground_quadrant():
    ds,dt,v = example([[[11,0],[0,0]]])
    assert v['fine'].item()==1 and v['coarse'].item()==.25
    assert v['fine_fg_coarse_bg'].item()
    assert v['bias'].item()==0
    assert v['opposing'].item() and not v['reversed_up'].item()
    assert ds[0,7].item()==pytest.approx(.25*(.25-1/17))
    assert dt[0,7].item()==pytest.approx(.25*(.25-8/17)/8)
    assert dt[0,4].item()==dt[0,7].item()
    assert dt[0,11].item()==pytest.approx(-dt[0,7].item()*8/9)
    assert abs(v['within_group_change'].item())<1e-6


def test_sky_and_rail_are_abstentions_not_background():
    _,dt,v = example([[[10,16],[16,10]]])
    assert not dt.any()
    assert not v['coarse_valid'].item()
    assert not v['coarse_bg'].item() and not v['coarse_tie'].item()
    _,dt,v = example([[[11,10],[16,10]]])
    assert v['coarse'].item()==1.
    assert v['active_mass'].item()==.25
    assert dt[0,7].item()==pytest.approx(.25*.25*(1-8/17)/8)


def test_strong_student_correct_pedestrian_can_be_pushed_down():
    ds,dt,v = example([[[0,0],[0,0]]],foreground=1.,ped_logit=9.)
    assert ds[0,7].item()>0 and (ds+dt)[0,7].item()<0
    assert v['reversed_up'].item()
    assert v['prob_step'].item()<0
    assert v['bias'].item()==-1.


def test_disjoint_buckets_reconstruct_pure_mixed_and_range_slices():
    _,_,values = example([[[11,0],[0,0]]])
    repeated = {k:v.repeat(4) for k,v in values.items()}
    stats = audit.aggregate(repeated,torch.tensor([0,4,8,9]))
    rows = list(audit.rows({('all',0,'binary'):stats},values.keys()))
    lookup = {(r['cell'],r['radius']):r['hits'] for r in rows}
    assert lookup['all','all']==4
    assert lookup['pure','all']==lookup['mixed','all']==2
    assert lookup['pure4','near']==lookup['one_in_four','near']==1
    assert lookup['all','near']==2
    assert lookup['all','middle']==lookup['all','far']==1
    assert all(np.isfinite(r['teacher_over_surface_abs_pct']) for r in rows)
