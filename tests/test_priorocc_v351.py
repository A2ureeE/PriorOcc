import pytest
import torch
from projects.priorocc31 import redistribution as r
from projects.priorocc31.camera import Observation


def test_fixed_mass_and_coverage():
    g = torch.Generator().manual_seed(351)
    v = torch.rand(37,17,dtype=torch.double,generator=g)
    v[:,1] = 0.
    s = torch.randn(37,17,dtype=torch.double,generator=g)
    keep = torch.arange(len(v))%2==0
    out,err = r.reallocate(v,s,keep)
    assert err.max()<1.e-12
    assert torch.allclose(v.sum(0),(v*out.exp()).sum(0))
    assert out[~keep].count_nonzero()==0
    uniform = torch.arange(17,dtype=torch.double).expand_as(s)/17.
    assert r.reallocate(v,uniform,keep)[0][:,[0,2,4,16]].abs().max()<1.e-12
    assert r.reallocate(v,s,keep&False)[0].count_nonzero()==0
    with pytest.raises(ValueError):
        r.reallocate(v,s,keep.float())


def test_second_order_fit_against_true_derivatives():
    role = Observation().role.double()
    g = torch.Generator().manual_seed(352)
    prob = torch.randn(121,18,dtype=torch.double,generator=g).softmax(1)[:,:17]
    cue = torch.rand(121,17,dtype=torch.double,generator=g)
    cue[::3] = 0.
    y = torch.randint(0,18,(121,),generator=g)
    w = torch.rand(121,dtype=torch.double,generator=g)
    moments = r.moments(prob,cue,y,w,role)
    take = cue.sum(1)>0.
    def objective(theta):
        z = (prob[take]*w[take,None]).log()+r.score(cue[take],role,theta)
        actual = torch.nn.functional.one_hot(y[take],18)[:,:17]*w[take,None]
        return -(z.log_softmax(0)*actual).sum()
    zero = torch.zeros(3,2,dtype=torch.double,requires_grad=True)
    gradient = torch.autograd.grad(objective(zero),zero)[0]
    h = torch.autograd.functional.hessian(objective,zero).reshape(6,6)
    torch.testing.assert_close(-gradient,moments[0])
    torch.testing.assert_close(h,torch.block_diag(*moments[1].unbind()))
    beta,_ = r.solve([moments])
    assert beta.abs().max()<=2.
    assert objective(beta)<objective(zero)
    blank = r.moments(prob,0.*cue,y,w,role)
    assert r.solve([blank])[0].count_nonzero()==0


def test_parent_order_and_total():
    z = torch.zeros(200,200,16,18)
    z[2,4,8,7] = 90.
    coarse = r.parent_mass(z)
    assert coarse.shape==(80000,17)
    assert int(coarse[:,7].argmax())==1*800+2*8+4
    assert abs(float(coarse[820,7])-1.-7./18)<1.e-6
