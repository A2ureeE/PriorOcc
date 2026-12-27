import pytest
import torch
from tools.eval import dual_v233 as d
from tools.eval import ownership_v221 as o


def rays(n=49,k=9):
    g = torch.Generator().manual_seed(12)
    w = torch.rand(n,k,generator=g,dtype=torch.double)
    a = torch.rand(n,k,generator=g,dtype=torch.double)
    w[w<.3] = 0
    w[0] = 0.
    w[1,1:] = 0.
    a[2] = 1.
    a[3] = 0.
    m = d.split(w,w*a)
    x,y = [torch.randn(n,k,dtype=torch.double,generator=g) for _ in range(2)]
    return m,x,y


def test_metric_and_exchange_linear_form():
    part,x,y = rays()
    p = part.total
    A = torch.diag_embed(p)
    for g in part:
        denom = g.sum(-1).clamp_min(1.e-15)
        A -= (g.unsqueeze(-1)*g.unsqueeze(-2))/denom[:,None,None]
    torch.testing.assert_close((A@x[:,:,None]).squeeze(-1),d.metric(part,x))
    torch.testing.assert_close(d.inner(part,x,y),(x*d.metric(part,y)).sum(1,keepdim=True))
    assert torch.linalg.eigvalsh(A).min()>-1.e-12
    u = torch.sigmoid(y)
    new = d.exchange(part,u)
    torch.testing.assert_close(new.total-p,d.metric(part,u))
    for g,h in zip(part,new):
        assert (h>=0).all() and (h<=2*g).all() and (h[g==0]==0).all()
        torch.testing.assert_close(h.sum(1),g.sum(1))
    rev = d.exchange(part,1.-u)
    torch.testing.assert_close(rev.total+new.total,2*p)


def test_minimum_norm_projection_and_two_descent_inequalities():
    p,x,y = rays(1024,12)
    target = d.teacher(p,x,y)
    assert target.priority.min()>=0 and target.priority.max()<=1
    assert target.change_now.max()<1.e-12 and target.change_future.max()<1.e-12
    assert target.change_now.min()<-.01 and target.change_future.min()<-.01
    v = target.alpha*x+(1-target.alpha)*y
    for grad in (x,y):
        assert (d.inner(p,grad,v)-target.norm2).min()>-1.e-12
    step = d.exchange(p,target.priority).total-p.total
    torch.testing.assert_close((x*step).sum(1,keepdim=True),target.change_now)
    torch.testing.assert_close((y*step).sum(1,keepdim=True),target.change_future)
    mean = d.teacher(p,x,y,'mean')
    assert (mean.change_now>1.e-6).any() or (mean.change_future>1.e-6).any()


def test_opposed_flat_and_equal_objectives():
    p,x,_ = rays()
    for f in (-x,-2.8*x,x*0.):
        z = d.teacher(p,x,f)
        torch.testing.assert_close(d.exchange(p,z.priority).total,p.total)
    assert (d.teacher(p,x,x).change_future<=1.e-10).all()
    z = d.teacher(p,x,x)
    assert (z.alpha==.5).all()
    torch.testing.assert_close(z.priority[0],torch.full_like(x[0],.5))


def test_same_image_class_totals_after_reallocation():
    part,x,y = rays()
    z = torch.randn(len(x),17,dtype=torch.double)
    old = o.assign(part.total,part.total>0,torch.sigmoid(x),z)
    r = d.split(old.mass,old.mobile)
    moved = d.exchange(r,d.teacher(r,x,y).priority)
    def classes(g):
        delta = g.mobile-g.total*old.share
        return (g.total[:,:,None]*old.classes[:,None]+delta[:,:,None]*old.contrast[:,None]).sum(1)
    torch.testing.assert_close(classes(r),classes(moved))


def test_student_priority_can_backpropagate():
    roles,x,y = rays(5,5)
    pred = x.requires_grad_()
    assert torch.autograd.gradcheck(lambda w:d.exchange(roles,w.sigmoid()).total,(pred,))
    with pytest.raises(ValueError):
        d.teacher(roles,x,y[1:])
