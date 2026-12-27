import numpy as np
import pytest
import torch
from tools.eval import exchange_v280 as f


def example():
    x = torch.zeros(8,9,2,18)
    x[...,17] = 1.
    x[3,3,1] = 0.
    x[3,3,1,2] = .3
    x[3,3,1,6] = .3
    x[3,3,1,11] = .1
    x[3,3,1,17] = .3
    v = np.zeros((8,9,2))
    v[3,3,1] = .8
    return x,v


def test_stationary():
    x,v = example()
    entry = f.redistribute(x,f.prepare(v*0))
    assert len(entry.field)==0 and entry.totals.sum()==0
    assert torch.equal(f.dense(x,entry),x[None].expand(4,-1,-1,-1,-1))


def test_fixed_altitude_and_fractions():
    x,v = example()
    result = f.redistribute(x,f.prepare(v))
    moved = f.dense(x,result)
    torch.testing.assert_close(moved.sum(-1),torch.ones_like(moved[...,0]))
    for k in range(4):
        assert moved[k,3,4+k,1,2]==.3 and moved[k,3,4+k,1,6]==.3
        assert moved[k,3,3,1,2]==0 and moved[k,3,3,1,6]==0
        torch.testing.assert_close(moved[k,3,3,1,11],torch.tensor(.25))
        assert torch.equal(moved[k,:,:,0],x[:,:,0])
        torch.testing.assert_close(moved[k,:,:,1,2].sum(),torch.tensor(.3))
    torch.testing.assert_close(result.totals[:5],torch.tensor([2.4,2.4,0.,2.4,0.]))


def test_half_cell_and_reverse():
    x,v = example()
    for sign in (1,-1):
        y = f.dense(x,f.redistribute(x,f.prepare(v*sign*.5)))
        assert y[0,3,3+sign,1,2]==.15 and y[0,3,3,1,2]==.15
        assert y[1,3,3+sign,1,2]==.3 and y[1,3,3,1,2]==0


def test_leave_versus_arrive_and_exchangeable():
    x,v = example()
    a,b,c = (f.dense(x,f.redistribute(x,f.prepare(v),m))[0] for m in ['arrive','leave','empty'])
    torch.testing.assert_close(a[3,3],x[3,3])
    torch.testing.assert_close(b[3,4],x[3,4])
    assert a[3,4,1,2]>0 and b[3,3,1,2]==0
    assert c[3,3,1,11]==.1
    torch.testing.assert_close(c[3,3,1,17],torch.tensor(.9))


def test_arrival_collision_preserves_parked_evidence():
    x,v = example()
    x[3,5] = x[3,3].clone()
    v[3,5,1] = -.8
    x[3,4,1,17] = .2
    x[3,4,1,4] = .8
    r = f.redistribute(x,f.prepare(v))
    y = f.dense(x,r)
    assert y[0,3,4,1,4]==.8
    torch.testing.assert_close(y[0,3,4,1,2],torch.tensor(.1))
    torch.testing.assert_close(r.totals[2],torch.tensor(1.))
    assert (y>=0.).all()


def test_scene_exit_and_missing_background():
    x,v = example()
    x[3,3,1,11] = x[3,3,1,17] = 0.
    x[3,3,1,6] = .7
    r = f.redistribute(x,f.prepare(v*10.))
    assert r.totals[4]==4.
    assert torch.all(f.dense(x,r)[:,3,3,1,17]==1.)
    for name in ('x','hard'):
        with pytest.raises(ValueError):
            f.redistribute(x,f.prepare(v),name)


def test_random_conservation_and_accounting():
    rng = np.random.default_rng(12)
    x = torch.from_numpy(rng.random((12,20,4,18)).astype('f'))
    x = x/x.sum(-1,keepdim=True)
    v = rng.normal(size=(12,20,2))
    v[::2] = 0.
    for m in ('both','empty'):
        out = f.redistribute(x,f.prepare(v),m)
        y = f.dense(x,out)
        torch.testing.assert_close(y.sum(-1),torch.ones_like(y[...,0]))
        after = y[...,f.MOBILE].double().sum()
        expected = 4*x[...,f.MOBILE].double().sum()-out.totals[2]-out.totals[4]
        torch.testing.assert_close(after,expected,atol=1.e-4,rtol=1.e-6)
        assert y.min()>=0.
    with pytest.raises(ValueError):
        f.prepare(np.full((4,4,2),np.nan))
