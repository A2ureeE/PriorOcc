import pytest
import torch
from tools.eval import vertical_v180 as v


def test_vertical_margins_controls_and_empty_events():
    m = torch.zeros(4,16,17,dtype=torch.double)
    m[0,2,5] = .1
    m[0,3,7] = .2
    m[0,10,4] = .3
    assert v.replace_coupling(m,'joint_z') is m
    for mode in v.MODES:
        x = v.replace_coupling(m,mode)
        assert (x>=0).all()
        torch.testing.assert_close(x.sum(2),m.sum(2))
        torch.testing.assert_close(x.sum(1),m.sum(1))
        assert x[1:].count_nonzero()==0
    coarse = v.replace_coupling(m,'coarse_z')
    assert coarse[0,3,5]>0 and coarse[0,3,4]==0
    assert v.replace_coupling(m,'product_z')[0,3,4]>0
    with pytest.raises(ValueError):
        v.replace_coupling(m,'other')


def test_exact_pillar_across_views_and_scenes():
    q = torch.eye(17)[:4].requires_grad_()
    mass = torch.arange(1.,5.).requires_grad_()
    pixels = torch.tensor([0,704,2*v.PIXELS-1,640])
    xyz = torch.tensor([[.2,.6,-.8],[.2,.6,-.8],[.2,.6,-.8],[39.99,-39.99,5.39]])
    sites = v.Sites()
    args = q,mass,pixels,v.PIXELS*2,pixels,xyz
    assert sites.at_sites(*args) is q
    ids,m = sites.data
    assert ids.tolist()==[199,20300,60300]
    assert m[1,0,0]==1 and m[1,0,1]==2 and m[2,0,2]==3 and m[0,15,3]==4
    assert m.sum()==10
    m.sum().backward()
    torch.testing.assert_close(mass.grad,torch.ones_like(mass))
    torch.testing.assert_close(q.grad,mass[:,None].expand_as(q))
    with pytest.raises(ValueError):
        sites.at_sites(*args)


@pytest.mark.parametrize('mode',list(v.MODES))
def test_filter_matches_explicit_convolution_and_grad(mode):
    torch.manual_seed(180)
    kernel = v.HeightReadout().double()
    with torch.no_grad():
        kernel.kernel.normal_()
    m = torch.rand(3,16,17,dtype=torch.double,requires_grad=True)
    x = v.replace_coupling(m,mode)
    x = 4*x/(.25+x.sum((1,2),keepdim=True))
    w = kernel.kernel.flip(-1).reshape(34,1,9)
    slow = torch.nn.functional.conv1d(x.transpose(1,2),w,padding=4,groups=17)
    slow = slow.transpose(1,2).reshape(3,16,17,2)
    a,f = kernel.offsets(m,mode)
    torch.testing.assert_close(a,slow[...,0])
    torch.testing.assert_close(f,slow[...,1].sum(2,keepdim=True))
    reference = torch.autograd.grad(slow[...,0].square().sum()+slow[...,1].sum(2).square().sum(),
                                    (kernel.kernel,m),retain_graph=True)
    gradients = torch.autograd.grad(a.square().sum()+f.square().sum(),(kernel.kernel,m))
    torch.testing.assert_close(gradients,reference)


def test_factorized_sparse_residual_has_no_boundary_wrap_and_restores_axes():
    module = v.HeightReadout()
    raw = torch.zeros((1,200,200,16,18))
    raw[...,:17] = -torch.log(torch.tensor(17.))
    sites = v.Sites()
    m = torch.zeros((1,16,17))
    m[0,15,7] = .75
    sites.data = torch.tensor([201]),m
    assert torch.equal(module(raw,sites,'joint_z'),raw)
    with torch.no_grad():
        module.kernel[7,0,3] = 1.
        module.kernel[7,1,5] = 2.
    out = module(raw,sites,'joint_z')
    assert out[0,1,1,14,7]>raw[0,1,1,14,7]
    assert torch.equal(out[...,17],raw[...,17])
    assert (raw!=out).any(-1).sum()==1
    torch.testing.assert_close(out[0,1,1,:,:17].exp().sum(1),torch.ones(16))
    loss = -out[0,1,1,14,7]+out[0,1,1,14,17]
    loss.backward()
    assert module.kernel.grad[7,1,3]>0 and module.kernel.grad[7,0,3]<0
