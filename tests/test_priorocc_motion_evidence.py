from types import SimpleNamespace

import numpy as np
import torch

from tools.eval import audit_motion_evidence as ev


def test_inverse_four_layer_compression_and_omitted_ground_channels():
    raw = torch.zeros(1,71,2,3)
    m = torch.tensor([.02,.08,.12,.2])
    f = torch.tensor([.6,.2,.1,0.])
    o = torch.tensor([.1,.3,.2,.8])
    raw[0,:20:5,0,0] = m/(m.sum()+.05)
    raw[0,3:20:5,0,0] = (2*f).log1p()
    raw[0,4:20:5,0,0] = (2*o).log1p()
    raw[:,20:37] = 13.
    raw[:,37+4] = .6
    raw[:,54+7] = .8
    restored = ev.unpack(raw)
    torch.testing.assert_close(restored[0,:12,0,0],torch.cat([m,f,o]))
    assert restored[0,:12,1,1].count_nonzero()==0
    assert restored[0,12:,0,0].count_nonzero()==2
    assert restored[0,12+4,0,0]==.6 and restored[0,29+7,0,0]==.8


def test_ego_registration_and_directional_match_with_equal_semantic_distractors(monkeypatch):
    monkeypatch.setattr(ev.bench,'NX',15)
    monkeypatch.setattr(ev.bench,'NY',15)
    monkeypatch.setattr(ev.bench,'GRID_CFG',dict(x=(-3.,3.,.4),y=(-3.,3.,.4)))
    # Static world shifts -1 column due to ego. Actual object moves +2
    # columns in aligned coordinates. Other endpoints are still occupied.
    old = torch.zeros(1,46,15,15)
    new = torch.zeros_like(old)
    delta = torch.eye(4)
    delta[0,3] = -.4
    xy = np.array([[7,7]])
    for x,y in [(5,7),(9,7),(7,5),(7,9),(7,7)]:
        old[0,1,y,x+1] = 1
        old[0,16,y,x+1] = 1
    new[0,1,7,7] = 1
    new[0,16,7,7] = 1
    old[0,5,7,8] = 1
    new[0,5,7,5] = 1
    data,valid = ev.fields(old,new,delta)
    assert not valid[7,-1] and valid[7,0]
    keep,scores = ev.probes(data,valid,xy,ev.offsets([2,0],True))
    assert keep.all()
    r = ev.rank(scores,True)
    assert r['paired_win']==1 and r['paired_vs_static']==1
    assert r['departure_win']==1 and r['paired_mirror']==1
    # Equal-mass, equal-class distractors are indistinguishable at entry.
    for method in ('entry','match'):
        values = scores[0,:4,ev.METHODS.index(method)]
        np.testing.assert_allclose(values, values[0], atol=1e-6)
    flipped = ev.probes(data,valid,xy,ev.offsets([-2,0],True))[1]
    assert ev.rank(flipped,True)['paired_mirror']==0


def test_visibility_is_not_free_and_support_stays_on_the_same_height_layer():
    x = np.zeros((1,50))
    y = np.zeros_like(x)
    x[:,8] = 1
    x[:,4] = 1
    x[:,33] = 1
    y[:,16] = 1
    y[:,0] = 1
    j = ev.METHODS.index('paired')
    assert ev.score_pairs(x,y)[0,j]==0
    y[:,13] = 1  # departure in a different height layer
    assert ev.score_pairs(x,y)[0,j]==0
    y[:,12] = 1
    assert ev.score_pairs(x,y)[0,j]==1
    y[:,16] = 0  # no compatible semantic evidence
    assert ev.score_pairs(x,y)[0,j]==0
    assert ev.score_pairs(x,y)[0,ev.METHODS.index('physical')]==1


def test_missing_fields_do_not_win_and_static_perturbations_use_common_grid():
    fields = np.zeros((11,11,50))
    valid = np.ones((11,11),dtype=bool)
    valid[5,8] = False
    xy = np.array([[1,2],[6,5],[4,4]])
    keep,scores = ev.probes(fields,valid,xy,ev.offsets([0,0],False))
    assert keep.tolist()==[False,False,True]
    stats = ev.rank(scores,False)
    assert stats['paired_win']==.5 and stats['paired_tie']==1
    assert stats['paired_false_move']==stats['paired_strict']==0
    scores[:,2,:] = 1.
    assert ev.rank(scores,False)['paired_false_move']==1


def test_true_free_transition_rejects_invisible_or_unmatched_source():
    old_idx = np.array([[99,99,4],[99,99,5]])
    new_idx = old_idx+[4,0,0]
    poses = {0:np.eye(4),1:np.eye(4)}
    labels = {i:torch.full(ev.support.SHAPE,17,dtype=torch.uint8) for i in poses}
    masks = {i:torch.ones_like(labels[i],dtype=torch.bool) for i in poses}
    strata = SimpleNamespace(pose=poses,labels=labels,masks=masks)
    world = ev.motion.world_centres(new_idx,poses[1])
    old = dict(translation=[-.2,-.2,1.],size=[.8,.8,1.],rotation=[1.,0.,0.,0.])
    now = dict(old, translation=[1.4,-.2,1.])
    ids = np.ravel_multi_index(old_idx.T,ev.support.SHAPE)
    labels[0][tuple(old_idx.T)]=4
    labels[1][tuple(new_idx.T)]=4
    assert ev.gt_support(world,ids,now,old,1,0,strata)['both_gt']==2
    masks[1][tuple(old_idx[0])] = False
    assert ev.gt_support(world,ids,now,old,1,0,strata)['both_gt']==1
    assert ev.gt_support(world,ids[:1],now,old,1,0,strata)['both_gt']==0
