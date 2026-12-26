"""Internal semantics can affect geometry only on the opt-in students."""
import pytest
import torch
from tools.eval import eval_real_nuscenes_v7 as b


def test_height_null_preserves_mass_and_both_marginals_not_pairing():
    a = torch.tensor([[.75,0.],[0.,0.]],requires_grad=True)
    c = torch.tensor([[0.,.25],[0.,0.]],requires_grad=True)
    denom = torch.tensor([[1.05],[.05]])
    full = torch.stack(b.pv7.height_moments(a,c,denom,False),1)
    null = torch.stack(b.pv7.height_moments(a,c,denom,True),1)
    for axis in (1,2):
        torch.testing.assert_close(full.sum(axis),null.sum(axis))
    assert not torch.allclose(full,null)
    assert not null[1].any() and null[0,0,1]>0
    (null.square().sum()+full.square().sum()).backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(c.grad).all()


@pytest.mark.parametrize('name',b.EARLY_STUDENTS)
def test_same_initial_weights_and_shared_geometry_gradient(monkeypatch,name):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(0)
    weights = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    torch.manual_seed(8)
    m = b.RealV7BenchModel(name,*weights)
    torch.manual_seed(8)
    ref = b.RealV7BenchModel('Real_v86_surface',*weights)
    torch.testing.assert_close(m.state_dict(),ref.state_dict(),rtol=0,atol=0)
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    for net in (ref,m):
        net.eval()
        y = net(x,xyz)
        grad = torch.autograd.grad(y[...,17].square().mean(),net.net.sem_embed[0].weight,allow_unused=True)[0]
        if net is m:
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
        else:
            assert grad is None or not grad.any()
    m.train()
    y,d,aux,_ = m.forward_frame(x,None,xyz,return_aux=True)
    loss = y.square().mean()+aux['p_vg_log'].square().mean()+d.square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_stop_only_the_early_injection_gradient(monkeypatch):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(20)
    params = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    live = b.RealV7BenchModel('Real_v90_early',*params).eval()
    stopped = b.RealV7BenchModel('Real_v93_detach',*params).eval()
    stopped.load_state_dict(live.state_dict())
    x = torch.randn(2,256,3,4)
    xyz = torch.rand(2,88,3,4,3)*3
    results = []
    for model in (live,stopped):
        seen = []
        hook = model.net.sem_embed.register_forward_pre_hook(lambda m,args:seen.append(args[0]))
        y = model(x,xyz)
        hook.remove()
        assert len(seen)==1 and seen[0].requires_grad==(model is live)
        y[...,17].square().mean().backward()
        results.append((y.detach(),model.net.sem_embed[0].weight.grad,model.depth_conv.weight.grad))
    torch.testing.assert_close(results[0][0],results[1][0],rtol=0,atol=0)
    torch.testing.assert_close(results[0][1],results[1][1],rtol=0,atol=0)
    assert (results[0][2]-results[1][2]).abs().sum()>0
