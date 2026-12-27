import numpy as np
import pytest
import torch
from tools.eval import probe_v252 as check, trace_v245 as tr


def test_exchange_has_measurable_effect_unless_sites_share_a_cell():
    p = torch.tensor([[.5,.5]])
    ok = p.bool()
    a = torch.tensor([[1.,0.]])
    z = torch.full((1,17),-torch.inf)
    z[0,4] = z[0,11] = 0.
    for address in [1,2]:
        loc = torch.tensor([[0,address]])
        left,right = [tr.reduce(p,ok,loc,z,a,name)[:,:17] for name in ('paired','reverse')]
        if address==1:
            assert torch.equal(left,right)
        else:
            assert left[0,4]>.57 and left[1,11]>.57
            assert right[0,11]>.57 and right[1,4]>.57
            assert left[1,4]==left[0,11]==right[0,4]==right[1,11]==0
            # The same logits attached to different cells change a hard decision.
            e = tr.Evidence('only_prior')
            e.weight.data[5] = 1.
            x = torch.zeros((2,18))
            x[:,[4,11]] = .5
            results = [e(x,torch.nn.functional.pad(r[:2],(0,3))).argmax(-1).tolist() for r in (left,right)]
            assert results==[[4,11],[11,4]]


@pytest.mark.parametrize('mode',['paired','reverse','independent'])
def test_assignment_agrees_with_independent_saturation_and_xyz(mode):
    g = torch.Generator().manual_seed(782)
    p = torch.randn(97,88,generator=g).softmax(1)
    z = torch.randn(97,17,generator=g)*2
    valid = torch.rand(p.shape,generator=g)>.4
    valid[0] = False
    loc = torch.randint(0,640000,p.shape,generator=g)
    a = torch.rand(p.shape,generator=g)
    a[2,:] = .8
    oracle,volume = check.manual(p,valid,a,z,loc,mode)
    plan = tr.o.assign(p,valid,a,z,mode)
    features = tr.reduce(p,valid,loc,z,a,mode)
    mass = features[:,:17].square()*features[:,17:18].exp()
    np.testing.assert_allclose(plan.mobile,oracle,atol=1.e-6,rtol=1.e-6)
    np.testing.assert_allclose(mass,volume,atol=1.e-6,rtol=1.e-6)
    np.testing.assert_allclose(check.fields(plan.mobile,plan.mass,z,loc,valid),volume,atol=1.e-6,rtol=1.e-6)


def test_strongest_opposite_rank_controls_preserve_both_totals():
    g = torch.Generator().manual_seed(782)
    w = torch.rand(101,12,generator=g).softmax(1)*torch.rand(101,12,generator=g)
    a = torch.rand(w.shape,generator=g)
    share = torch.rand(101,1,generator=g)
    w[0] = 0.
    share[1] = 1.
    share[2] = 0.
    upper = check.extreme(w,share,a)
    lower = check.extreme(w,share,a,True)
    for m in [upper,lower]:
        assert torch.all((m>=0)&(m<=w))
        torch.testing.assert_close(m.sum(1,keepdim=True),w.sum(1,keepdim=True)*share)
    assert check.conflict(w,upper,a).min()>=-1.e-6
    assert check.conflict(w,lower,a).max()<=1.e-6
    assert ((upper-lower).abs().sum(1)>.01).sum()>70
