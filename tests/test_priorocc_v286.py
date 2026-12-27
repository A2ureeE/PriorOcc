import pytest
import torch
from tools.eval import semantic_v286 as model


def toy():
    g = torch.Generator().manual_seed(442)
    phi = model.geom.features(torch.rand(5,88,generator=g).softmax(1))
    q = torch.rand(5,17,generator=g).softmax(1)
    hits = torch.tensor([5,97,403,412,415])
    index = torch.tensor([0,1,0,1,2])
    return phi,q,hits,index


def test_average_products_not_product_of_averages():
    phi,q,hits,k = toy()
    data = model.state(phi,q,hits,k,3)
    for v in range(3):
        region = hits[k==v]
        torch.testing.assert_close(data.depth[v],phi.reshape(-1,6)[region].mean(0))
        torch.testing.assert_close(data.same[v],torch.stack([q[i//88].sqrt()[:,None]*phi[i//88,i%88]
                                                             for i in region]).mean(0))
    flipped = phi.clone()
    flipped[:,:,3] *= -1
    expected = model.state(flipped,q,hits,k,3)
    torch.testing.assert_close(expected,model.reverse(data))
    with pytest.raises(ValueError):
        model.state(phi,q,hits,k,4)


def test_design_equals_inference():
    g = torch.Generator().manual_seed(442)
    data = model.state(*toy(),3)
    for arm in model.TASKS:
        x,u = model.layout(data,arm)
        w = torch.randn(x.shape[1],17,generator=g)
        v = torch.randn(u.shape[1],generator=g)
        expected = x@w+(u@v).view(3,17)
        torch.testing.assert_close(expected,model.scores(data,model.expand(w,v)))


def test_balancing_and_empty_label():
    y = torch.tensor([0,1,1,1,1])
    a = model.balancing(y,True)
    torch.testing.assert_close(a[0],2.*a[-1])
    torch.testing.assert_close(a.mean(),torch.tensor(1.))
    with pytest.raises(ValueError):
        model.balancing(torch.tensor([17]),False)


def test_shared_evidence_predicts_only_matching_label():
    y = torch.arange(17).repeat(7)
    q = torch.nn.functional.one_hot(y,17).float()
    z = torch.zeros(len(y),17)
    phi = torch.zeros(len(y),6)
    phi[:,0] = 1.
    d = model.Inputs(phi,q[:,:,None]*phi[:,None,:])
    w,meta = model.fit(d,z,y,'joint',False)
    assert meta['final']<.4*meta['initial']
    assert w.gain[0]>0.
    torch.testing.assert_close(model.scores(d,w).argmax(1),y)
    dc = model.Inputs(phi,d.same.roll(1,0))
    assert (model.scores(dc,w).argmax(1)==y).sum()==0
    _,meta = model.fit(d,z,y,'depth',True)
    assert abs(meta['initial']-meta['final'])<1.e-6
