"""Projection checks without external images or labels."""
import torch

from tools.eval import category_v290 as c


def example(n=13):
    rng = torch.Generator().manual_seed(290)
    feat = torch.randn((n,256),generator=rng)
    slope = torch.randn((n,3),generator=rng)
    z = torch.rand(n,generator=rng)
    p = torch.randn((n,88),generator=rng).softmax(-1)
    valid = torch.rand((n,88),generator=rng)>.49
    valid[0] = False
    valid[1,:] = False
    valid[1,8] = True
    return feat,slope,z,p,valid


def test_equal_capacity_and_depth_marginals():
    for mode in ('flat','height','range'):
        model = c.Prior(mode)
        assert sum(w.numel() for w in model.parameters())==34854
        inp = example()
        i,d,orig = c.joint(model,*inp,check=True)
        assert torch.equal(torch.nonzero(inp[-1]),torch.stack((i,d),1))
        for action in ('independent','reverse'):
            a,b,val = c.joint(model,*inp,mode=action,check=True)
            assert torch.equal(i,a) and torch.equal(d,b) and val.min()>=0.
            if mode=='flat':
                torch.testing.assert_close(val,orig,atol=2.e-7,rtol=1.e-5)
            else:
                assert (val-orig).abs().max()>.0001


def test_metric_features_match_depth_and_height():
    p = torch.zeros(1,88)
    p[0,4] = p[0,12] = .5
    phi = c.coordinates(p,torch.tensor([-.25]),torch.tensor([1.75]),'height')
    torch.testing.assert_close(phi[0,4,0],torch.tensor(-.5))
    torch.testing.assert_close(phi[0,12,0],torch.tensor(.5))
    torch.testing.assert_close(phi[0,4,3],torch.tensor((1.-2.2)/3.2))
    torch.testing.assert_close(phi[0,12,3],torch.tensor(-2.2/3.2))


def test_marginal_reflection_splits_nonuniform_intervals():
    p = torch.tensor([[.1,.0,.6,.3]])
    valid = torch.tensor([[True,False,True,True]])
    rows,d = torch.where(valid)
    joint = torch.zeros(3,17)
    joint[:,:3] = torch.diag(torch.tensor([.1,.6,.3]))
    flipped = c.reverse_mass(p,valid,rows,d,joint)
    expected = torch.zeros_like(flipped)
    expected[:,:3] = torch.tensor([[0.,0.,.1],[0.,.4,.2],[.1,.2,0.]])
    torch.testing.assert_close(flipped,expected,atol=1.e-7,rtol=1.e-6)


def test_projected_class_dependence_and_gradient():
    net = c.Prior()
    inp = example()
    i,d,value = c.joint(net,*inp)
    address = torch.arange(13*88).reshape(13,88)
    output = c.aggregate(inp[3],address,i,d,value)
    assert torch.isfinite(output).all()
    assert not output[40001:,:].count_nonzero()
    value[:,4].sum().backward()
    grad = net.net[-1].weight.grad
    assert torch.isfinite(grad).all() and grad[:17].abs().sum()>0 and grad[17:].abs().sum()>0


def test_misalignment_stays_inside_camera_and_row():
    x = torch.arange(2*4224)
    mapped = c.columns(x)
    assert torch.equal(c.shift(x[:,None])[:,0],mapped)
    assert torch.equal(c.columns(mapped),x) and torch.equal(x//44,mapped//44)
