import torch
from projects.priorocc31 import prevalence as law


def sample():
    g = torch.Generator().manual_seed(340)
    z = torch.randn((4,120,18),dtype=torch.double,generator=g,requires_grad=True)
    y = torch.randint(0,18,(4,120),generator=g)
    y[0,y[0]==0] = 17
    y[1] = 17
    w = torch.rand(y.shape,dtype=z.dtype,generator=g)+.1
    return z,y,w


def test_fitted_frame_bias_preserves_spatial_gradients_not_prevalence():
    z,y,w = sample()
    loss,e = law.objective(z,y,w,'frame')
    assert e<1.e-10 and loss>0
    loss.backward()
    assert torch.isfinite(z.grad).all()
    assert z.grad.sum(1).abs().max()<1.e-10 and z.grad.abs().max()>0
    assert z.grad[1].abs().sum()==0 and z.grad[0,:,0].abs().sum()==0
    noise = torch.arange(18,dtype=z.dtype)[None,None,:]*.45
    second,e = law.objective(z.detach()+noise,y,w,'frame')
    torch.testing.assert_close(second,loss,rtol=0.,atol=1.e-10)


def test_scope_decides_which_updates_cancel():
    for mode in ('empty','batch'):
        z,y,w = sample()
        loss,e = law.objective(z,y,w,mode)
        assert e<1.e-9
        loss.backward()
        g = z.grad.sum(1)
        if mode=='empty':
            assert g[:,17].abs().max()<1.e-10
            assert g[:,:17].abs().max()>1.e-4
        else:
            assert g.abs().max()>1.e-4
            assert g.sum(0).abs().max()<1.e-10


def test_envelope_derivative_with_clamped_observation():
    z,y,w = sample()
    d = torch.linspace(-2.,1.,z.numel(),dtype=z.dtype).view_as(z).cos()
    eps = 1.e-4
    loss,_ = law.objective(z,y,w,'frame')
    analytic = (torch.autograd.grad(loss,z)[0]*d).sum()
    left,_ = law.objective(z.detach()-eps*d,y,w,'frame')
    right,_ = law.objective(z.detach()+eps*d,y,w,'frame')
    torch.testing.assert_close(analytic,(right-left)/(2*eps),rtol=1.e-5,atol=1.e-8)
