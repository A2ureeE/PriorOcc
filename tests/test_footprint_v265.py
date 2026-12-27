import torch
import pytest
from tools.eval import footprint_v265 as angular, train_v265 as study
from tools.eval import support_v265 as probe


def test_coverage_is_not_precision():
    trace = torch.zeros(4,20)
    trace[0,2] = trace[1,2] = trace[3,7] = 1.
    hist = probe.confusion(trace,torch.arange(4),torch.tensor([2,7,2,7]))
    assert hist[2,17]==1 and hist[2,2]==1 and hist[7,2]==1 and hist[7,7]==1
    rows = probe.evaluate(hist)
    assert rows[2]['iou']==pytest.approx(1./3)
    assert rows[2]['recall']==rows[2]['precision']==.5
    assert rows[7]['precision']==1. and rows[7]['recall']==.5


def example():
    rays = torch.tensor([[0,1,44,45],[0,1,44,45],[0,1,44,45]])
    weight = torch.tensor([[.2,.3,.4,.1],[.1,.4,.4,.1],[0.,0.,.2,.8]])
    return angular.f.Lookup(torch.arange(3),rays,weight,torch.tensor([2.,4.,5.]),3)


def test_one_vote_per_class_and_no_occlusion_by_thick_walls():
    loc = example()
    out = angular.spread(loc,torch.tensor([4,4,11]))
    torch.testing.assert_close(out[[0,1,44,45],4],torch.tensor([.2,.4,.4,.1]))
    torch.testing.assert_close(out[[0,1,44,45],11],loc.coeff[2])
    assert out[704:].count_nonzero()==0 and out[:,7].count_nonzero()==0
    with pytest.raises(ValueError):
        angular.spread(loc,torch.tensor([4,17,11]))


def test_missing_and_multiple_support():
    x = torch.zeros(2,10,17)
    y = torch.zeros_like(x)
    x[0,1,2] = 1.
    y[0,1,4] = .7
    y[0,6,7] = .8
    z = study.targets('merge',x,y)
    assert z[0,1,2]==.5 and z[0,1,4]==.5 and z[0,6,7]==1.
    assert z[1].count_nonzero()==0
    a = study.targets('joint',x,y)
    assert a[0,1,4]==.7 and a[0,1,2]==1. and a[0,6,7]==.8


@pytest.mark.parametrize('name',study.MODES)
def test_learning_is_train_only_and_has_no_nan(name):
    g = torch.Generator().manual_seed(851)
    y = torch.randint(0,17,(33,88),generator=g)
    y[:10] = 255
    p = torch.rand(33,88,generator=g).softmax(1)
    thin,_ = study.f.labels.marginals(y,p)
    q = torch.rand(2,33,17,generator=g)
    teacher = torch.rand(2,33,17,generator=g)
    if name=='roll':
        # Half-view roll always uses full camera dimensions.
        q = q[:,:1].repeat(1,4224,1)
        teacher = teacher[:,:1].repeat(1,4224,1)
        thin = thin[:1].repeat(4224,1)
    target = study.targets(name,thin[None].repeat(2,1,1),q)
    rows,_,cost = study.supervision(target,teacher,[0],name)
    assert not rows[1].count_nonzero()
    z = torch.randn(33,17,generator=g,requires_grad=True)
    a = torch.randn(33,88,generator=g,requires_grad=True)
    value = study.losses(z,a,y,p,rows[0,:33],cost)
    value.backward()
    for t in [z,a]:
        assert torch.isfinite(t.grad).all() and t.grad.abs().sum()>0
