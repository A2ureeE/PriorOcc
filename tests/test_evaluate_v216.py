from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import camera_v216 as camera
from tools.eval import evaluate_v216 as replay
from tools.eval import report_v216 as audit


def test_bgr_single_swap_and_history_on_exact_timestamps():
    n = 1
    a = torch.tensor([0,1,2],dtype=torch.uint8).expand(n,1,1,3)
    b = torch.tensor([4,5,6],dtype=torch.uint8).expand(n,1,1,3)
    rows = {}
    for i in range(2):
        rows[i] = dict(token=str(i),rgb=torch.stack((a,b) if i else (a*0,a)),
                   K=torch.zeros(2,3,3),s2e=torch.zeros(2,4,4),
                   image_valid=torch.tensor([bool(i),True]),prev2cur=torch.zeros(2,4,4),
                   gaps=torch.zeros(2))
    data = SimpleNamespace(ids=[0,1],scenes=['a','a'],rows=rows)
    def batch(ids):
        result = camera.ar.stack([rows[i] for i in ids])
        result['rgb'] = result['rgb'].flip(-1)
        return result
    data.batch = batch
    assert torch.equal(camera.window(data,1)['rgb'][0,0],a.flip(-1))
    data.batch = lambda ids:camera.ar.stack([rows[i] for i in ids])
    with pytest.raises(ValueError,match='color'):
        camera.window(data,1)
    data.batch = batch
    data.scenes[1] = 'b'
    with pytest.raises(ValueError,match='reset'):
        camera.window(data,1)


def vehicle(y):
    x = torch.zeros(camera.motion.GRID)
    x[...,17] = 1.
    x[99:102,:,3,11] = .95
    x[99:102,:,3,17] = .05
    region = x[99:102,y:y+6,3:6]
    region[...,11] = 0.
    region[...,4] = .8
    region[...,17] = .2
    return x


@torch.no_grad()
def test_same_posterior_budget_and_original_sparse_readout():
    current,previous = vehicle(100),vehicle(96)
    pose = np.eye(3)
    actions,_,count = replay.plan(current,previous,pose,.5,
                    camera.motion.encode(current),camera.motion.encode(previous))
    assert count==1
    frozen = camera.motion.forecast(current,previous,pose,.5)
    cells = torch.arange(40000)
    # The original relative routes stay unmodified with the same world sample.
    table = torch.stack([cells-1,cells-2,cells],1)
    table[:2,:2] = -1
    table[0,:2] = -1
    selected = np.concatenate((np.arange(16),np.arange(20090*16,20116*16)))
    head = camera.ar.fp.PathHead('flux')
    head.occupancy = camera.ar.fp.PathHead('dual')
    head.occupancy.routes[:,0] += 1.
    head.occupancy.routes[:,1] += .5
    for k in (1,2):
        checks = actions[k]
        assert tuple(checks)==replay.ARMS[1:]
        for x,y in zip(checks['geometry'],frozen[k]):
            assert (x is None and y is None) or (torch.equal(x.index,y.index) and torch.equal(x.values,y.values))
        labels = camera.readout(head,(previous,current),table,k,selected,checks)
        indices = torch.from_numpy(selected)
        base = camera.ar.fp.query((previous,current),table,indices)
        assert np.array_equal(head.decide(base,k).numpy(),labels['still'])
        for name in ('geometry','skip_low','reverse','empty_source'):
            a,b = checks[name]
            changed = (camera.motion.replace(previous,b),camera.motion.replace(current,a))
            actual = camera.ar.fp.query(changed,table,indices)
            votes = base.clone()
            votes[:,:2] = actual[:,:2]
            assert np.array_equal(head.decide(votes,k).numpy(),labels[name])
        assert not np.array_equal(labels['geometry'],labels['still'])
        if k==2:
            assert np.array_equal(labels['geometry'],labels['current_world'])


def test_hindsight_opportunities_do_not_mix_overlapping_errors():
    # One car is underneath a predicted ground label, another is higher.
    # The new-location voxels may also belong to either stratum.
    cm = np.zeros((18,18),dtype=int)
    cm[4,[4,11,17]] = [4,2,1]
    cm[11,[4,11]] = [2,3]
    cm[17,[4,17]] = [1,10]
    def layer(n,hit=0,car=0,surface=0):
        row = np.zeros(len(replay.study.COUNTS),dtype=int)
        row[[0,1,4,5]] = n,hit,car,surface
        return row
    data = dict(car_low_known=layer(2,1,1,1),car_higher=layer(4,2,2,1),
                ground_below=layer(2,1,1,1),ground_other=layer(3,2,1,2),
                entered=layer(2,1,1,1),vacated=layer(3,2,1,0))
    result = dict(zip(audit.LIMITS,audit.upper_bound(cm,data)))
    assert result['car_union']==10
    assert np.isclose(result['low_car_gain'],100*(5/9-4/10))
    assert result['low_car_gain']==result['paired_car_gain']
    assert np.isclose(result['all_swap_car_gain'],100*(6/8-4/10))
    assert result['all_swap_miou17_gain']>0
    data['car_higher'][5] = 0
    with pytest.raises(ValueError,match='allocation'):
        audit.upper_bound(cm,data)


def test_trajectory_floor_requires_both_correct_in_same_column():
    key = ('scene-0103',3,1)
    truth = np.array([4,4,17,11,17,13,17])
    pred = np.repeat(np.array([[4,17,17,11,4,12,17]]),len(replay.ARMS),0)
    pred[1] = truth
    areas = [('car',4,'moving',np.array([0,1]),np.array([2]))]
    sites = {'car':(np.array([3,5]),np.array([4,6]))}
    events = [((1,key[0],3,1,'car','source','departed',2),sites['car'])]
    outputs = dict(replay.scores(key,truth,pred,areas,events,sites,np.arange(len(truth))))
    assert tuple(outputs['tracks'][len(replay.EVENT):len(replay.EVENT)+10])==(1,0,1,1,0,2,0,2,2,2)
    assert tuple(outputs['ground'][len(replay.GROUND):len(replay.GROUND)+6])==(1,1,0,2,2,2)

def test_contact_motion_intersection_contributes_once_to_each_confusion():
    truth = np.array([11,4,4,4,4,7,17,12,17])
    indices = np.array([0,1,3,17,18,32,48,64,65])
    areas = [('car',4,'moving',np.array([3,4]),np.array([8])),
             ('parked',4,'parked',np.array([1,2]),np.empty(0,dtype=int))]
    masks,_,_ = replay.study.strata(truth,indices,areas,())
    baseline = np.array([4,11,4,11,4,7,17,4,4])
    pred = np.repeat(baseline[None,:],len(replay.ARMS),0)
    layer = {k:x[0] for k,x in replay.layer_scores(truth,pred,masks).items()}
    cm = camera.counts(truth,baseline)
    result = audit.partitions(layer,cm)
    assert sum(x[0] for x in result.values())==len(truth)
    assert result['entered_low'][5]==1 and result['remaining_low'][5]==1
    assert result['entered_higher'][4]==1 and result['remaining_higher'][4]==1
    assert result['vacant'][4]==1 and result['other_air'][4]==0
    layer['entered_low'] = layer['entered'].copy()
    with pytest.raises(ValueError,match='Overlapping'):
        audit.partitions(layer,cm)
