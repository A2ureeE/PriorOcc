from types import SimpleNamespace

import pytest
import torch
from tools.eval import first_surface_joint as fs
from tools.eval import eval_real_nuscenes_v7 as b


def synthetic():
    def query(anchor, prior, alpha, u, v, cam, z, pix, local, d, hw):
        return u[cam,z,local].softmax(-1)
    p = torch.tensor([.6,.3,.1]).view(1,3,1,1).requires_grad_()
    logits = torch.tensor([[3.,0.],[0.,3.],[0.,0.]]).view(1,3,1,2).requires_grad_()
    pack = (torch.zeros(1,2,1,1),None,logits,None,SimpleNamespace(compute_live_joint_q=query))
    hits = (torch.tensor([[0],[1],[0],[0]]),torch.tensor([[0],[1],[0],[-1]]))
    return p,pack,hits,torch.tensor([1.,2.,1.])


def test_product_preserves_both_weighted_marginals():
    p,pack,hits,w = synthetic()
    losses = [fs.loss(p,pack,hits,w,m) for m in fs.MODES]
    a,b0,c = [torch.autograd.grad(loss,p,retain_graph=True)[0] for loss in losses]
    torch.testing.assert_close(a,b0)
    torch.testing.assert_close(b0,torch.tensor([-.5/.6,-.5/.3,0.]).view_as(p))
    torch.testing.assert_close(c,b0/(1+3*p))
    # Frequencies 2:1, class weights 1:2. Each depth has half of the mass.
    torch.testing.assert_close(losses[0]-losses[1],torch.tensor(1.5))
    with torch.no_grad():
        pack[2].copy_(pack[2].flip(-1))
    reverse = fs.loss(p,pack,hits,w,'paired')
    torch.testing.assert_close(reverse-losses[1],torch.tensor(3.))


@pytest.mark.parametrize('mode',fs.MODES)
def test_empty_rays_are_ignored(mode):
    p,pack,(z,c),w = synthetic()
    loss = fs.loss(p,pack,(z,torch.full_like(c,-1)),w,mode)
    loss.backward()
    assert loss == 0 and not p.grad.any() and not pack[2].grad.any()


@pytest.mark.parametrize('variant',b.FIRST_STUDENTS)
def test_same_student_training_only(monkeypatch,variant):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(24)
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    feat = torch.randn(12,256,3,4)
    pts = torch.rand(12,88,3,4,3)*3.
    torch.manual_seed(5)
    base = b.RealV7BenchModel('Real_v96_both',*init).eval()
    torch.manual_seed(5)
    model = b.RealV7BenchModel(variant,*init).eval()
    assert not model.requires_prior and model.net.split_route=='both'
    with torch.no_grad():
        torch.testing.assert_close(model.state_dict(),base.state_dict(),rtol=0,atol=0)
        torch.testing.assert_close(model.forward_frame(feat,None,pts,batch_size=2)[0],
                                   base.forward_frame(feat,None,pts,batch_size=2)[0],rtol=0,atol=0)
    model.train()
    _,dp,aux,_ = model.forward_frame(feat,None,pts,batch_size=2,return_aux=True)
    hits = (torch.randint(88,(4,144)),torch.randint(-1,17,(4,144)))
    value = fs.loss(dp,aux['joint'],hits,torch.ones(18),variant.rsplit('_',1)[1])
    value.backward()
    assert model.depth_conv.weight.grad.norm()>0 and torch.isfinite(value)
