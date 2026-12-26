import pytest
import torch

from tools.eval import teacher_response as t, eval_real_nuscenes_v7 as b, run_v95
from tools.eval.audit_teacher_response import record
from collections import defaultdict
import numpy as np


def data():
    torch.manual_seed(29)
    raw = torch.rand(6,19,6,10)
    q = t.cs.distribution(raw)
    y = torch.rand(6,17,3,5).softmax(1)
    y[:,:,:1] = 0.
    z = torch.randn_like(y,requires_grad=True)
    table = t.response(t.co_counts(y,q))
    return y,raw,q,z,table


def test_fit_excludes_every_sample_of_own_scene():
    y,raw,q,_,table = data()
    city = {i:(raw.roll(i,1),None) for i in range(6)}
    targets = {i:y.roll(i,1) for i in range(6)}
    scenes = ['a','a','b','b','c','c']
    first = t.fit(targets,city,scenes)
    targets[0] = torch.zeros_like(y)
    targets[1] = torch.zeros_like(y)
    city[0] = (raw*0,None)
    second = t.fit(targets,city,scenes)
    torch.testing.assert_close(first['a'],second['a'],rtol=0.,atol=0.)
    assert not torch.equal(first['b'],second['b'])
    torch.testing.assert_close(table.sum(1),torch.ones(17))
    prior = t.response(torch.zeros(17,19))
    torch.testing.assert_close(prior,torch.full_like(prior,1./19))
    with pytest.raises(ValueError):
        t.fit({},city,scenes)
    with pytest.raises(ValueError):
        t.excluding_scene({'a':table})


@pytest.mark.parametrize('mode',t.MODES)
def test_forward_likelihood_uses_every_class_and_keeps_coarse_supervision(mode):
    y,raw,q,z,table = data()
    obs = t.observed(z,q,y,table,mode)
    close = torch.testing.assert_close
    close(t.loss(z,q,y,table,mode),obs+t.guard.loss(z,q,y,'both'))
    assert obs.isfinite() and obs>0
    obs.backward()
    assert z.grad[:,:,:1].abs().sum()==0.
    assert z.grad[:,:,1:].abs().sum()>0.
    if mode!='joint':
        offset = torch.zeros_like(z)
        for g in t.GROUPS:
            offset[:,g] = torch.rand(6,1,3,5)*10.
            close(z.grad[:,g].sum(1),torch.zeros_like(z.grad[:,0]),rtol=0.,atol=2.e-8)
        close(obs,t.observed(z+offset,q,y,table,mode))
    if mode=='within':
        close(obs,t.observed(z,q.roll(-(q.size(3)//2),3),y,table,'wrong'))
    if mode=='expected':
        close(obs,t.observed(z,torch.zeros_like(q),y,table,mode))
    if mode=='joint':
        expected = torch.einsum('bchw,ct->bthw',z.softmax(1),table)
        close(obs,-(expected.log()*q*y.sum(1,keepdim=True)).sum(1).mean())


def test_missing_classes_follow_measured_taxonomy_not_truck_index():
    y,raw,q,z,table = data()
    missing = set(range(17))-set(t.cs.SHARED)
    assert missing=={0,5,8,9,12}
    sums = defaultdict(lambda:np.zeros(3))
    record(sums,'scene',y,q,table,table)
    np.testing.assert_allclose(sums['all','no_direct'],sum(sums['all',str(i)] for i in missing))
    assert sums['all','no_direct'][1]==0.


def test_no_external_inference_dependency_and_fair_queue():
    assert b.RESPONSE_STUDENTS==tuple(run_v95.GROUPS['v117'])
    assert set(b.RESPONSE_STUDENTS).issubset(b.CITY_TRAIN)
    jobs = dict(run_v95.stages('v117'))
    assert 'v109_both' in str(jobs['classes'][1])
    args = torch.randn(152,256,1,1)*.02, torch.zeros(152)
    torch.manual_seed(27)
    control = b.RealV7BenchModel('Real_v109_both',*args)
    for name in b.RESPONSE_STUDENTS:
        torch.manual_seed(27)
        candidate = b.RealV7BenchModel(name,*args)
        assert not candidate.requires_prior
        torch.testing.assert_close(candidate.state_dict(),control.state_dict(),rtol=0,atol=0)
