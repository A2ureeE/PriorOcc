import numpy as np
import pytest
import torch
from tools.eval import rank_v268 as rank, parts_v268 as motion, measure_v268 as assessment
from tools.eval import cross_v267 as next_run


def group(x,second=False):
    top = torch.full((200,200,16),17,dtype=torch.uint8)
    peak = torch.zeros(200,200,17)
    body = torch.zeros(200,200,16)
    for j in ([x,170] if second else [x]):
        top[j:j+4,80:82,6:9] = 4
        peak[j:j+5,80:82,4] = .6
        body[j:j+4,80:82,6:9] = .6
    v = dict(labels=top,peak=peak,body=body,image=torch.ones(100,100,64))
    return motion.regions(v,{'presence0':np.full((100,100,17),1./17.)})


def test_estimates_are_ego_compensated_and_continuous():
    torch.set_num_threads(1)
    a,b,c = group(70),group(74),group(78)
    assert a.n==1 and np.sum(a.index>=0)==8 and np.sum(a.extent>=0)==10
    poses = np.stack([np.eye(3)]*2)
    poses[:,0,2] = .3
    _,v,feat = motion.candidates([a,b,c],poses,np.full(2,.5))
    np.testing.assert_allclose(v,np.array([[2.6,0.],[2.6,0.]]),atol=1.e-5)
    np.testing.assert_allclose(feat['context'][:,1],0.,atol=1.e-5)
    np.testing.assert_allclose(feat['context'][:,3],1.,atol=1.e-5)
    with pytest.raises(ValueError):
        motion.candidates([a,b,c],poses,np.array([.5,.0]))


def test_static_option_foreign_supervision_and_padding():
    a,b,c = group(70),group(74),group(78,True)
    ids,v,feat = motion.candidates([a,b,c],np.stack([np.eye(3)]*2),np.full(2,.5))
    item = dict(kind=c.kind,ids=ids,velocity=v,**feat)
    batch = rank.pack({12:item},[12],0,'presence')
    assert len(batch.rows)==2 and batch.mask[1].sum()==1 and batch.mask[0].sum()==3
    assert batch.mask[:,0].all() and not batch.displacement[:,0].count_nonzero()
    gt = {(12,0):np.asarray([1.6,0.],dtype='f')}
    model,history = rank.fit(batch,gt,0,epochs=5)
    values,p = rank.estimate(model,batch)
    assert np.isfinite(history).all() and p[1]==1.
    assert np.max(np.abs(values[1]))==0.
    with pytest.raises(ValueError):
        rank.fit(batch,{(11,0):gt[(12,0)]},0,epochs=1)
    with pytest.raises(KeyError):
        rank.pack({12:item},[12],1,'presence')


def test_unmatched_stays_still_and_uses_only_selected_fold():
    val = np.full((2,3,1,2),2.)
    ix = np.array([[0,-1]])
    src = np.array([0,1,16])
    info = dict(index=ix,extent=ix,ids=np.array([0]),velocity=np.array([[1.,0.]]))
    v = assessment.sample(val,info,src,np.array([.5,0.]),.5)
    assert v.shape==(2,9,3,2)
    assert not v[:,:,-1].any() and (v[:,1,:2,0]==1.).all() and (v[:,3,:2]==2.).all()
    assert not v[:,0].any()


def test_experiment_arms():
    for name in next_run.ARMS:
        assert next_run.decode(name)[2] in next_run.fitted.MODES
    with pytest.raises((ValueError,RuntimeError,AssertionError)):
        next_run.decode('same-paired-unknown')
