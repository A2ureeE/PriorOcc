"""Check sparse causal supervision against independent complete 3D transports."""
from collections import namedtuple
import numpy as np
import torch
from tools.eval import sample_v297 as s

law = s.law
Track = namedtuple('Track','site observed velocity weight')


def mini():
    torch.manual_seed(97)
    v = [torch.randn(4,3,16,18).softmax(-1) for _ in range(2)]
    plans = []
    for t in (0,1):
        cells = np.array([0,3,5,10])
        vel = np.array([[.8,0.],[0.,0.],[0.,-.4],[1.,-.5]])
        offset = np.array([[.1,.1],[0.,0.],[-.15,.2],[.6,.1]])*t
        track = Track(cells,offset,vel,np.array([1.,.75,.5,.81]))
        plans.append(s.transfer.prepare(track,'split',bool(t),shape=(4,3)))
    sites = np.arange(12*16*5)%192
    when = np.repeat(np.arange(5),192)
    columns = np.stack((sites//16,(sites//16+1)%12),1)
    rows = np.stack([p.routes.lookup.numpy()[(when+i-1).clip(min=0),columns[:,i]]
                     for i,p in enumerate(plans)],1)
    rows[when==0,0] = -1
    rng = np.random.default_rng(17)
    select = when,sites,columns,rows,np.zeros(len(sites),dtype='i8')
    features = [rng.standard_normal((4,4)).astype('f') for _ in v]
    return s.compile_batch(select,plans,features,v),select,plans,v


def test_original_recovered_at_zero_and_collisions_normalized():
    batch,(_,site,_,rows,_),plans,v = mini()
    full = batch.votes.clone()
    for i in (0,1):
        ref = s.transfer.transfer(v[i],plans[i])
        ok = rows[:,i]>=0
        full[ok,i] = ref.field[rows[ok,i],site[ok]%16]
    pred = law.move(batch,law.probabilities(batch.r,batch.x,torch.zeros(4)))
    torch.testing.assert_close(pred,full,rtol=1.e-5,atol=2.e-6)
    torch.testing.assert_close(pred.sum(-1),torch.ones_like(pred[...,0]))
    assert pred.min()>=-1.e-7
    together = s.glue([batch,batch])
    torch.testing.assert_close(law.move(together,together.r),torch.cat([pred,pred]))


def test_source_gradient_through_both_endpoints():
    batch,*_ = mini()
    weights = torch.tensor([.1,.2,-.1,.05],requires_grad=True)
    coefficient = torch.randn_like(batch.votes)
    def objective(w):
        return (law.move(batch,law.probabilities(batch.r,batch.x,w))*coefficient).sum()
    gradients, = torch.autograd.grad(objective(weights),weights)
    h = .01
    finite = torch.stack([(objective(weights.detach()+step)-objective(weights.detach()-step))/(2*h)
                          for step in torch.eye(4)*h])
    torch.testing.assert_close(gradients,finite,rtol=.01,atol=.001)
    assert gradients.abs().sum()>0.


def test_class_probe_uses_motion_and_observed_pose():
    field = np.zeros((200,200,25),'f2')
    field[100,100,1] = 1.
    other = np.zeros_like(field)
    other[99,100,1] = 1.
    cue = np.zeros((80000,20),'f2')
    now = law.observation(field,cue)
    old = law.observation(other,cue)
    track = Track(np.array([20100]),np.zeros((1,2)),np.array([[.8,0.]]),np.array([.5]))
    design = law.design(track,now,old,np.eye(3),.5,False)
    assert design.shape==(1,22)
    np.testing.assert_allclose(design[0,4:7],[1.,0.,1.],atol=1.e-6)
    assert not design[0,10:].any()
    pose = np.eye(3)
    pose[0,2] = .4
    design = law.design(track,now,old,pose,.5,False)
    np.testing.assert_allclose(design[0,4:7],[1.,1.,0.],atol=1.e-6)


def test_absent_path_stays_neutral_in_two_decisions():
    votes = torch.zeros(3,4,18)
    votes[:,2:,3] = 1.
    votes[1,:,3] = 0.
    votes[1,2:,17] = 1.
    votes[2,2:,5] = .5
    cfg = torch.zeros(5,94)
    cfg[:,:4] = .25
    cfg[:,40:58] = 1.
    y = torch.tensor([3,17,5])
    a,b = law.scores(votes,torch.arange(3),(cfg,2,cfg))
    assert law.decide(a,b).tolist()==[3,17,3]
    assert torch.isfinite(law.risk(a,b,y,torch.ones(18)))
    r = torch.tensor([0.,1.,.4])
    score = law.probabilities(r,torch.ones(3,1),torch.ones(1))
    assert score[0]==0. and score[1]==1. and score[2]>.4
