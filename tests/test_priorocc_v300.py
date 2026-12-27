from collections import namedtuple
import numpy as np
import torch
import pytest
from tools.eval import registration_v300 as joint

Track = namedtuple('Track','site observed velocity weight')


def example():
    return Track(np.array([0,3,7,9]),np.array([[.3,.2],[-.2,.1],[0.,0.],[0.,-.2]]),
                 np.array([[.8,0.],[0.,0.],[2.,-1.],[0.,.45]]),np.array([.4,.3,.9,1.]))


def test_collapse_and_zero_continuation():
    tr = example()
    for a,b,mode in [(tr.weight,tr.weight,'split'),(np.ones(4),np.zeros(4),'observed')]:
        u = joint.register(tr,a,b,(4,3))
        v = joint.move.prepare(tr,mode,True,(4,3))
        for k in vars(v.routes):
            torch.testing.assert_close(getattr(v.routes,k),getattr(u.routes,k))
        torch.testing.assert_close(u.fraction,v.fraction)
    with pytest.raises(ValueError):
        joint.register(tr,tr.weight,np.ones(4),(4,3))


def test_current_independent_of_future_and_normalized():
    tr = example()
    torch.manual_seed(100)
    p = torch.randn(4,3,16,18).softmax(-1)
    out = []
    for f in (np.zeros(4),tr.weight,np.ones(4)):
        plan = joint.register(tr,np.ones(4),f,(4,3))
        t = joint.move.transfer(p,plan)
        z = p.view(-1,16,18)[None].repeat(5,1,1,1)
        z[t.lookup>=0] = t.field[t.lookup[t.lookup>=0].long()]
        torch.testing.assert_close(z.sum(-1),torch.ones_like(z[...,0]))
        assert z.min()>=-1.e-7
        out.append(z)
    assert torch.equal(out[0][0],out[1][0]) and torch.equal(out[0][0],out[2][0])
    assert (out[0][1:]!=out[1][1:]).any()


def test_known_stop_at_intermediate_point():
    tr = Track(np.array([0]),np.array([[0.,.4]]),np.array([[0.,.8]]),np.array([.3]))
    p = torch.zeros(1,6,1,18)
    p[:,:,:,17] = 1.
    p[:,0,:,17] = 0.
    p[:,0,:,4] = 1.
    plan = joint.register(tr,np.array([.8]),np.array([.3]),(1,6))
    out = joint.move.transfer(p,plan)
    pred = out.field[out.lookup[1,:3].long(),0,4]
    torch.testing.assert_close(pred,torch.tensor([.2,.5,.3]))
