import torch
import pytest
from tools.eval import distribute_v259 as d


def toy():
    # Center sees a car at the first site and a wall at the last site.
    w = torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
    q = torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
    x = torch.tensor([[3.,1.],[1.,1.],[-1.,1.]])
    return w,q,x,(1,1,3)


def test_center_separates_surfaces_and_the_reverse_exchanges_them():
    w,q,x,v = toy()
    f,r = (d.split(w,q,x,v,order) for order in ['far','near'])
    ray = torch.tensor([1,1])
    depth = torch.arange(2)
    t = f.joint(ray,depth)
    torch.testing.assert_close(t,r.joint(ray,depth.flip(0)))
    assert t[0,0]>.25 and t[1,1]>.25
    signal = w[:,:,None]*x[:,None]+f.amount[:,:,None]*f.vector[:,None]
    assert signal[1,0,0]>.5 and signal[1,1,0]<.5
    torch.testing.assert_close(signal.sum(1),x)
    torch.testing.assert_close(signal[0],w[0,:,None]*x[0])


def test_no_neighbors_leak_or_wrap():
    ids,valid = d.adjacent(6,16,44,'cpu')
    assert ids[0,valid[0]].tolist()==[0,1,44,45]
    assert ids[703,valid[703]].tolist()==[658,659,702,703]
    assert ids[704,valid[704]].tolist()==[704,705,748,749]
    assert torch.equal(ids[:,4],torch.arange(len(ids)))
    w,q,x,v = toy()
    double = d.split(w.repeat(2,1),q.repeat(2,1),torch.cat([x,x*1.e8]),(2,1,3))
    torch.testing.assert_close(double.vector[:3],d.split(w,q,x,v).vector)


@pytest.mark.parametrize('order',['far','near','linear','none'])
def test_dense_joint_and_feature_equivalence(order):
    gen = torch.Generator().manual_seed(490)
    w = torch.rand(30,13,dtype=torch.double,generator=gen)
    w[4] = 0.
    w[5,1:] = 0.
    w = w/w.sum(1,keepdim=True).clamp_min(1.)
    q = torch.randn(30,17,dtype=torch.double,generator=gen).softmax(-1)
    x = torch.randn(30,64,dtype=torch.double,generator=gen)
    q[:,2] = 0.
    q = q/q.sum(-1,keepdim=True)
    view = (2,3,5)
    f = d.split(w,q,x,view,order)
    i,j = torch.meshgrid(torch.arange(len(w)),torch.arange(w.shape[1]),indexing='ij')
    joint = f.joint(i,j)
    assert joint.min()>=-1.e-12
    torch.testing.assert_close(joint.sum(2),w)
    torch.testing.assert_close(joint.sum(1),w.sum(1,keepdim=True)*q)
    ids,mass,b = d.relative(w,view)
    alpha = d.local_prior(q,ids,mass)
    # Materialize all 17 appearance alternatives for this test only.
    visual = torch.bmm(alpha.transpose(1,2),x[ids])
    conditioned = x[:,None]+visual-(visual*q[:,:,None]).sum(1,keepdim=True)
    expected = torch.bmm(joint,conditioned)
    actual = w[:,:,None]*x[:,None]+f.amount[:,:,None]*f.vector[:,None]
    torch.testing.assert_close(actual,expected)
    torch.testing.assert_close(actual.sum(1),w.sum(1,keepdim=True)*x)
    if order=='none':
        assert f.amount.abs().sum()==0


def test_marginal_degeneracies_are_neutral():
    w,q,x,v = toy()
    for weights,classes,visual in [(w,q,torch.ones_like(x)),(w,torch.full_like(q,.5),x),
                                    (w[1:2].expand_as(w),q,x),(w*0,q,x)]:
        f = d.split(weights,classes,visual,v)
        effect = f.amount[:,:,None]*f.vector[:,None]
        assert torch.isfinite(effect).all() and effect.abs().max()<2.e-6


def test_joint_feature_split_is_differentiable_off_discrete_boundaries():
    gen = torch.Generator().manual_seed(718)
    shapes = [(4,4),(4,3),(4,2)]
    args = tuple(torch.randn(*shape,generator=gen,dtype=torch.double,requires_grad=True) for shape in shapes)
    def operation(a,b,c):
        f = d.split(a.softmax(1),b.softmax(1),c,(1,2,2))
        return f.amount[:,:,None]*f.vector[:,None]
    assert torch.autograd.gradcheck(operation,args,eps=1.e-6,atol=2.e-5)
