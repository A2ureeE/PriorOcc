import pytest
import torch
from tools.eval import bench_priorocc_window as base, source_credit as credit


def factorized(n):
    a = torch.randn(*n,17,requires_grad=True)
    b = torch.randn(*n,1,requires_grad=True)
    return a,b,torch.cat([a.log_softmax(-1),b],-1)


def test_local_half_space_projection_in_pre_normalization_coordinates():
    torch.manual_seed(146)
    a,b,y = factorized((19,30))
    gt = (torch.arange(19)-1)[:,None].expand(-1,30)
    h = torch.randn_like(y)
    g,s = torch.autograd.grad(y,(a,b),h,retain_graph=True)
    for kind in (False,True):
        corrected = credit.compatible(y.detach(),h,gt,geometry_only=kind)
        new,free = torch.autograd.grad(y,(a,b),corrected,retain_graph=True)
        torch.testing.assert_close(new[0],g[0])
        torch.testing.assert_close(new[-1],g[-1])
        torch.testing.assert_close(free[0],s[0])
        assert (free[1:18]>=0).all() and (free[18]<=0).all()
        independent = torch.nn.functional.cross_entropy(a[1:-1].flatten(0,1),
            gt[1:-1].flatten(),reduction='sum')
        delta = torch.autograd.grad(independent,a,retain_graph=True)[0]
        dot = (delta*g).sum(-1,keepdim=True)
        expected = g if kind else g-dot.clamp_max(0)/delta.square().sum(-1,keepdim=True).clamp_min(1.e-12)*delta
        torch.testing.assert_close(new,expected,rtol=1.e-5,atol=1.e-6)
        if not kind:
            assert (new*delta).sum(-1).min()>-2.e-6
            assert (new-g).norm()>0


@pytest.mark.parametrize('mode',credit.MODES)
def test_temporal_labels_do_not_affect_forward_or_previous(mode):
    torch.manual_seed(14)
    shape = (2,7,3,4)
    a,b,x = factorized(shape)
    history = torch.randn_like(x,requires_grad=True)
    maps = torch.randint(-1,21,(2,5,3,21))
    ids = torch.randint(84,(2,5,120))
    gt = torch.randint(18,(2,5,7,3,4),dtype=torch.uint8)
    visible = torch.rand_like(gt,dtype=torch.float32)>.2
    v = base.selected_votes(x,history.detach(),maps,ids)
    w = credit.selected(mode,x,history,maps,ids,gt,visible)
    torch.testing.assert_close(w,v,rtol=0,atol=0)
    old = torch.autograd.grad((v[0]*v[0]).sum(),(a,b),retain_graph=True)
    current = torch.autograd.grad((w[0]*w[0]).sum(),(a,b),retain_graph=True)
    for i in range(2):
        torch.testing.assert_close(current[i],old[i])
    (w[1:]**2).sum().backward()
    assert history.grad is None
    for grad in (a.grad,b.grad):
        assert torch.isfinite(grad).all()
        assert bool(grad.abs().max()>0)==(mode!='stop')


def test_guard_keeps_unknown_and_exact_match_even_when_current_and_future_ids_differ():
    x = torch.randn(1,2,2,2,18,requires_grad=True)
    s = torch.tensor([[[[5,7],[8,2]],[[2,-1],[5,17]]]])
    y = torch.tensor([[[4,1],[17,5]]])
    credit.route('guard',x,s,y).sum().backward()
    assert (x.grad[:,0]==1).all()
    assert x.grad[:,1,:,:,0].tolist()==[[[0,1],[1,0]]]


def test_project_preserves_both_head_gradients():
    torch.manual_seed(12)
    _,_,x = factorized((2,2,4,3))
    h = torch.randn_like(x)
    maps = torch.randint(-1,8,(2,5,3,8))
    ids = torch.randint(24,(2,5,11))
    gt = torch.randint(18,(2,5,2,4,3))
    mask = torch.ones_like(gt,dtype=torch.bool)
    votes = credit.selected('project',x,h,maps,ids,gt,mask)
    clean = base.selected_votes(x,h,maps,ids)
    sel = gt.flatten(2).gather(2,ids)
    head = base.fp.PathHead('flux')
    head.occupancy = base.fp.PathHead('dual')
    parameters = list(head.parameters())
    loss,loss0 = (base.temporal_loss(head,v,sel) for v in (votes,clean))
    torch.testing.assert_close(loss,loss0,rtol=0,atol=0)
    for g,g0 in zip(torch.autograd.grad(loss,parameters),torch.autograd.grad(loss0,parameters)):
        torch.testing.assert_close(g,g0,rtol=0,atol=0)
