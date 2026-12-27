import numpy as np
import torch

from tools.eval import full_v174 as full
from tools.eval import shape_v174 as shape


def unit(x):
    frame = dict(xy=np.array([[x,100]]),label=np.array([[4]+[17]*15]),
                 scores=np.ones((1,16,2)),camera=np.ones((1,4)))
    p = np.zeros((200,200),np.float32)
    p[x,100] = 1.
    return shape.components(frame,4),p


def test_short_velocity_unaffected_by_second_past_visual_evidence():
    now,p = unit(90)
    old,q = unit(89)
    _,r = unit(88)
    past = [(-1,np.eye(3),.5),(-2,np.eye(3),1.)]
    a,_,_ = full.measure_changing(now,old,p,q,r,past)
    b,_,_ = full.measure_changing(now,old,p,q,p,past)
    assert np.allclose(a[0],[[.8,0.]])
    assert np.array_equal(a[0],b[0])
    assert np.array_equal(a[0],a[1])
    assert np.array_equal(b[1],np.zeros((1,2)))


def test_transport_only_changes_top_car_evidence_and_free_mass():
    now = torch.zeros((10,12,2,18))
    now[...,17] = 1.
    now[5,5,0,17],now[5,5,0,4] = .2,.8
    now[5,5,1,17],now[5,5,1,7] = .1,.9
    patches,debit,spread,_ = full.stage(now,torch.tensor([[5,5]]),np.array([[.8,0.]]),1)
    assert np.isclose(debit,.8) and np.isclose(spread,0.)
    for name,(lookup,result,_) in patches.items():
        src = lookup[5*12+5]
        assert torch.allclose(result[src,1],now[5,5,1])
        assert torch.isclose(result[src,0,4],torch.tensor(0.))
        if name!='reverse':
            dest = lookup[6*12+5]
            assert torch.isclose(result[dest,0,4],torch.tensor(.8 if name=='forward' else .4))
        assert torch.allclose(result.sum(-1),torch.ones_like(result[...,0]))


def test_clipped_reverse_direction_forbids_forward_mass_too():
    now = torch.zeros((10,12,1,18))
    now[...,17] = 1.
    now[0,5,0,17],now[0,5,0,4] = .2,.8
    _,debit,_,_ = full.stage(now,torch.tensor([[0,5]]),np.array([[.8,0.]]),1)
    assert debit==0.


def test_sparse_selection_preserves_winner_at_ties_and_subcell_mass():
    from tools.eval import sparse_v174 as sparse
    gen = torch.Generator().manual_seed(14)
    p = torch.randn(19,8,16,18,generator=gen).softmax(-1)
    p[0,0] = 1/18
    p[0,1] = 1/18
    p[0,1,0,4] += 1.e-6
    p[0,1,0,0] -= 1.e-6
    peak,xy,hard,score = sparse.selected(p)
    expected = p.argmax(-1)
    x,y = xy.T
    assert torch.equal(xy,(expected==4).any(-1).nonzero())
    assert torch.equal(hard,expected[x,y])
    assert torch.equal(score,p[x,y][:,:,[4,7]].half())
    assert np.array_equal(peak,p[...,4].amax(2).half().numpy())
