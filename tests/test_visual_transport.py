"""Independent dense checks of ray-wise context allocation."""
import pytest
import torch

from tools.eval import eval_real_nuscenes_v7 as b

vt = b.visual_transport


def small():
    torch.manual_seed(453)
    n,d,h,w,r,k,c = 2,7,2,3,2,17,64
    p = torch.randn(n,d,h,w,dtype=torch.double).softmax(1)
    u = torch.randn(n*d*h*w,r,dtype=torch.double)
    v = torch.randn(n*h*w,r,k,dtype=torch.double)
    classifier = torch.randn(k,c,dtype=torch.double)
    live = torch.arange(n*d*h*w)
    pix = live//(d*h*w)*(h*w)+live%(h*w)
    return p,u,v,classifier,live,pix


def test_semantic_right_inverse_is_stable_and_shift_invariant():
    w = small()[3]
    b0 = vt.synthesis(w,1.e-8)
    torch.testing.assert_close(b0 @ (w-w.mean(0)).T,torch.eye(len(w),dtype=w.dtype)-1./len(w),
                               atol=2.e-7,rtol=1.e-6)
    torch.testing.assert_close(vt.synthesis(w),vt.synthesis(w+torch.randn(1,w.shape[1])))
    for repeated in (w*0,w[:1].expand_as(w),w[:2].repeat(7,1)):
        assert torch.isfinite(vt.synthesis(repeated.float())).all()


@pytest.mark.parametrize('mode',vt.MODES)
def test_transport_dense_equivalence_and_ready_gradients(mode):
    p,u,v,w,live,pix = small()
    for a in (p,u,v):
        a.requires_grad_()
    plan = vt.factors(mode,p,u,v,.73,w)
    x = vt.query(plan,live,pix)
    wrong = v.roll(5,-1) if mode=='permuted' else v
    residual = torch.einsum('ir,irk->ik',u,wrong[pix])*.73
    residual = residual-residual.mean(-1,keepdim=True)
    e = residual@vt.synthesis(w)
    expected = e.reshape(*p.shape,-1)
    if mode!='direct':
        expected = expected-(p[...,None]*expected).sum(1,keepdim=True)
        torch.testing.assert_close((p[...,None]*x.view(*p.shape,-1)).sum(1),torch.zeros_like(expected[:,0]))
    if mode=='reverse':
        expected = -expected
    torch.testing.assert_close(expected.reshape_as(x),x)
    ids = torch.tensor([8,6,6,24,31,0,len(live)-1])
    torch.testing.assert_close(vt.query(plan,live[ids],pix[ids]),x[ids])
    torch.testing.assert_close(x,vt.query(vt.factors(mode,p,u,v+v[...,:1],.73,w),live,pix))
    variables = (u,v) if mode=='direct' else (p,u,v)
    a = torch.autograd.grad(x.square().sum(),variables,retain_graph=True)
    d = torch.autograd.grad(expected.square().sum(),variables)
    for got,ref in zip(a,d):
        torch.testing.assert_close(got,ref)
        assert got.abs().sum()>0


@pytest.mark.parametrize('mode',vt.MODES)
def test_control_preserves_v96_initialization_and_sparse_map(monkeypatch,mode):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    x = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*3.
    weights = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    torch.manual_seed(97)
    ref = b.RealV7BenchModel('Real_v96_both',*weights).eval()
    torch.manual_seed(97)
    net = b.RealV7BenchModel('Real_v128_'+mode,*weights).eval()
    assert net.variant not in b.CITY_TRAIN and not net.requires_prior
    assert sum(p.numel() for p in net.parameters())==150111
    with torch.no_grad():
        forward = lambda:net.forward_frame(x,None,xyz,batch_size=2)[0]
        original = ref.forward_frame(x,None,xyz,batch_size=2)[0]
        torch.testing.assert_close(forward(),original,rtol=0.,atol=0.)
        net.lifter.v_head.weight.normal_()
        net.net.head_free.bias.fill_(-10.)
        full = forward()
        labels = net.forward_frame(x,None,xyz,batch_size=2,labels_only=True)[0]
        assert torch.equal(labels,full.argmax(-1))
    net.train()
    pred,_,aux,_ = net.forward_frame(x,None,xyz,return_aux=True,batch_size=2)
    pred.square().mean().backward()
    for layer in (net.lifter.s_vis,net.lifter.u_head,net.lifter.v_head):
        assert torch.isfinite(layer.weight.grad).all()
        assert layer.weight.grad.abs().sum()>0


def test_fail_closed():
    p,u,v,w,_,_ = small()
    with pytest.raises(ValueError):
        vt.factors('unknown',p,u,v,1.,w)
    with pytest.raises(ValueError):
        vt.factors('center',p,u,v[:-1],1.,w)
    with pytest.raises(ValueError):
        vt.synthesis(w,0.)
