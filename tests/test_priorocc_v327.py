import numpy as np
import pytest
import torch

from projects.priorocc31 import sequence
from tools.eval import train_v327 as train


def test_shuffle_tail_and_every_possible_restart():
    batches = list(sequence.order(13,4,3,4))
    assert len(batches)==12
    for epoch in range(3):
        assert sorted(i for batch in batches for e,i in batch if e==epoch)==list(range(13))
    for i in range(13):
        assert list(sequence.order(13,4,3,4,i))==batches[i:]
    with pytest.raises(ValueError):
        list(sequence.order(13,4,3,4,13))


def test_clip_does_not_carry_earlier_measurements_or_touch_future():
    motion = np.broadcast_to(np.eye(4),(3,2,4,4)).copy()
    motion[0,1,1,3] = 8.
    motion[1,0,1,3] = 8.
    motion[1,1,0,3] = motion[2,0,0,3] = 2.
    gaps = np.full((3,2),.5)
    d,g = sequence.history(motion,gaps)
    assert not d[:1,:,:3,3].any() and d[1,0,1,3]==0. and d[1,1,0,3]==2.
    assert g.tolist()==[[0.,0.],[0.,.5],[.5,.5]]
    assert motion[0,1,1,3]==8. and gaps.min()==.5
    motion[2,0,0,3] += .1
    with pytest.raises(ValueError):
        sequence.history(motion,gaps)


def test_sampler_restarts_and_matches_original_sparse_queries():
    rng = np.random.default_rng(327)
    frames = [(rng.integers(18,size=5300,dtype='u1'),rng.random(5300)>.35) for _ in range(5)]
    points,y = sequence.training_points(lambda i:frames[i-8],8,33)
    loc,truth = [],[]
    for i,(a,m) in enumerate(frames):
        loc.append(np.flatnonzero(m)+i*640000)
        truth.append(a[m].astype('i8')*18+i*324)
    from types import SimpleNamespace
    step = SimpleNamespace(index=8,visible=torch.tensor(np.concatenate(loc)),truth=np.concatenate(truth))
    when,voxel,labels = train.learning.sparse.sample(step,33)
    np.testing.assert_array_equal(points,when*640000+voxel)
    np.testing.assert_array_equal(y,labels)


def test_complete_tensor_hash_is_layout_independent_and_checks_last_element():
    x = torch.randn(8,22).T
    content = dict(state={0:dict(c=x)},batch=[3],step=torch.tensor(2))
    target = train.content_hash(content)
    content['state'][0]['c'] = x.contiguous()
    assert train.content_hash(content)==target
    content['state'][0]['c'][-1,-1] += .1
    assert train.content_hash(content)!=target
