import pytest
import torch
from tools.eval import repair_v273 as repair


def example(dtype=torch.float64):
    gen = torch.Generator().manual_seed(43)
    r = 24
    w = torch.randn(r,10,generator=gen,dtype=dtype).softmax(1)
    w[:3] = 0.
    w[2,3] = .9
    q = torch.rand(r,17,generator=gen,dtype=dtype)
    q[q<.43] = 0.
    q[:,5] = 0.
    q = q/q.sum(1,keepdim=True)
    x = torch.randn(r,8,generator=gen,dtype=dtype)
    return w,q,x,(2,3,4)


def test_keep_the_most_supported_mass_for_every_category():
    w,q,x,view = example()
    ids,ref,rank = repair.d.relative(w,view)
    weight = ref/ref.sum(1,keepdim=True)
    result = repair.condition(q[ids],weight,q)
    torch.testing.assert_close((weight[:,:,None]*result.posterior).sum(1),q)
    assert result.posterior.min()>=0.
    torch.testing.assert_close(result.posterior.sum(2),torch.ones_like(weight))
    torch.testing.assert_close((weight*result.kept).sum(1),
                               1.-.5*(result.reference-q).abs().sum(1))
    # The query contains a rare class entirely missing from the available donors.
    local = torch.eye(3)[:2].unsqueeze(0)
    target = torch.tensor([[.25,.25,.5]])
    report = repair.condition(local,torch.tensor([[.5,.5]]),target)
    torch.testing.assert_close(report.posterior,torch.tensor([[[.5,0.,.5],[0.,.5,.5]]]))
    torch.testing.assert_close(report.kept,torch.full_like(report.kept,.5))


@pytest.mark.parametrize("method",repair.STYLE)
def test_visual_class_and_depth_marginals(method):
    w,q,x,view = example()
    w.requires_grad_()
    q.requires_grad_()
    x.requires_grad_()
    plan = repair.split(w,q,x,view,method)
    i,j = torch.meshgrid(torch.arange(len(q)),torch.arange(w.shape[1]),indexing='ij')
    for name in ['joint','independent','reverse']:
        entry = repair.order(plan,name)
        full = entry.joint(i,j)
        assert full.min()>-1.e-12
        torch.testing.assert_close(full.sum(1),entry.classes*w.sum(1,keepdim=True))
        torch.testing.assert_close(full.sum(2),w)
    y = w[:,:,None]*x[:,None]+plan.amount[:,:,None]*plan.vector[:,None]
    torch.testing.assert_close(y.sum(1),w.sum(1,keepdim=True)*x)
    (y.square().sum()+plan.joint(i,j).square().sum()).backward()
    for t in (w,q,x):
        assert torch.isfinite(t.grad).all()


def test_specific_binding_and_null_cases():
    w,q,x,view = example()
    a,b,c = (repair.split(w,q,x,view,name) for name in ('keep','other','blind'))
    torch.testing.assert_close(a.vector+b.vector,c.vector)
    prior = repair.base.pair(w,q,x,view,'blind').allocation
    torch.testing.assert_close(prior.amount,c.amount)
    torch.testing.assert_close(prior.vector,c.vector)
    assert not torch.allclose(c.vector,a.vector)
    uniform = repair.split(w,torch.full_like(q,1./q.shape[1]),x,view)
    torch.testing.assert_close(uniform.vector,c.vector)
    for method in repair.STYLE:
        isolated = repair.split(w,q,x,(24,1,1),method)
        assert isolated.vector.abs().max()==0.
        empty = repair.split(0.*w,q,x,view,method)
        assert empty.vector.abs().max()==0. and empty.amount.abs().max()==0.
    altered = repair.split(w,q,torch.cat([x[:12],x[12:]+10000.]),view)
    torch.testing.assert_close(a.vector[:12],altered.vector[:12])


def test_neighbors_of_a_pure_category_cannot_replace_it():
    w = torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
    q = torch.eye(3)
    x = torch.tensor([[1.],[2.],[3.]])
    keep = repair.split(w,q,x,(1,1,3))
    ablated = repair.split(w,q,x,(1,1,3),'blind')
    assert keep.vector[1]==0. and ablated.vector[1]>0.
    torch.testing.assert_close(keep.contrast,torch.zeros_like(q))


def test_dense_depth_joint_matches_the_factors():
    w,q,x,view = example()
    ids,ref,b = repair.d.relative(w,view)
    weight = ref/ref.sum(1,keepdim=True)
    m,s = repair.base.difference(weight,b)
    posterior = repair.condition(q[ids],weight,q)
    allocated = repair.split(w,q,x,view)
    d = allocated.amount
    joint = w[:,:,None]*weight[:,None]+d[:,:,None]*s[:,None]
    assert joint.min()>-1.e-12
    torch.testing.assert_close(joint.sum(2),w)
    torch.testing.assert_close(joint.sum(1),weight*w.sum(1,keepdim=True))
    i,j = torch.meshgrid(torch.arange(len(q)),torch.arange(w.size(1)),indexing='ij')
    torch.testing.assert_close(torch.bmm(joint,posterior.posterior),allocated.joint(i,j))
    precise = posterior.kept[:,:,None]*(x[ids]-x[:,None])
    middle = (precise*weight[:,:,None]).sum(1,keepdim=True)
    result = torch.bmm(joint,x[:,None]+precise-middle)
    torch.testing.assert_close(result,w[:,:,None]*x[:,None]+d[:,:,None]*allocated.vector[:,None])
