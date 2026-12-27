from itertools import product
import torch
from tools.eval import first_v249 as proj


def enumerate_posterior(p,q):
    """Direct Jeffrey update on all class configurations for comparison."""
    cases = list(product(range(p.size(-1)),repeat=len(p)))
    weight = torch.stack([torch.prod(p[torch.arange(len(p)),list(x)]) for x in cases])
    hit = torch.tensor([next((z for z in x if z!=p.size(-1)-1),p.size(-1)-1) for x in cases])
    total = torch.zeros(p.size(-1),dtype=p.dtype).scatter_add_(0,hit,weight)
    scale = torch.cat([(1.-total[-1])*q/total[:-1],torch.ones_like(total[-1:])])
    return (torch.nn.functional.one_hot(torch.tensor(cases),p.size(-1))*(weight*scale[hit])[:,None,None]).sum(0)


def test_exact_conditional_matches_direct_enumeration_and_preserves_distance_given_class():
    rng = torch.Generator().manual_seed(12)
    p = torch.randn(5,4,4,dtype=torch.float64,generator=rng).softmax(-1)
    q = torch.randn(5,3,dtype=torch.float64,generator=rng).softmax(1)
    valid = torch.ones(5,4,dtype=torch.bool)
    r = proj.render(p,valid)
    y = proj.change(r,q)
    pred = proj.proposal(p,valid,y)
    torch.testing.assert_close(y.mass.sum(1),q*(1.-r.miss))
    torch.testing.assert_close(y.mass/y.mass.sum(1,keepdim=True),r.mass/r.mass.sum(1,keepdim=True))
    torch.testing.assert_close(pred,torch.stack([enumerate_posterior(x,z) for x,z in zip(p,q)]))


def test_neutrality_and_occlusion():
    # A categorical wall must isolate every voxel behind it.
    p = torch.tensor([[[.1,.4,.5],[.6,.4,0.],[.2,.5,.3]],[[.1,.1,.8],[.6,.2,.2],[.1,.3,.6]]])
    valid = torch.tensor([[True,True,True],[False,False,False]])
    q = torch.tensor([[.95,.05],[.4,.6]])
    r = proj.render(p,valid)
    torch.testing.assert_close(proj.proposal(p,valid,r),p)
    pred = proj.proposal(p,valid,proj.change(r,q))
    torch.testing.assert_close(pred[0,2],p[0,2])
    torch.testing.assert_close(pred[1],p[1])
    assert not torch.allclose(pred[0,0],p[0,0])


def test_interventions_remain_probabilities():
    rng = torch.Generator().manual_seed(399)
    p = torch.randn(9,88,18,generator=rng).softmax(-1)
    valid = torch.rand(9,88,generator=rng)>.3
    q = torch.rand(9,17,generator=rng).softmax(-1)
    p[1,:,:] = 0.
    p[1,:,-1] = 1.
    p[2,:,0] = 0.
    p[2] = p[2]/p[2].sum(-1,keepdim=True)
    depth = torch.rand(9,88,generator=rng)
    group = torch.nn.functional.one_hot(torch.arange(17)%3).float()
    r = proj.render(p,valid)
    for mode in proj.MODES:
        target = proj.change(r,q,mode,depth,group)
        pred = proj.proposal(p,valid,target)
        assert pred.min()>=0. and pred.isfinite().all()
        torch.testing.assert_close(pred.sum(2),torch.ones_like(depth))
        torch.testing.assert_close(pred[~valid],p[~valid])
        torch.testing.assert_close(target.mass.sum((1,2)),1.-r.miss[:,0])
        if mode=='independent':
            torch.testing.assert_close(target.mass.sum(2),r.mass.sum(2))


def test_duplicate_samples_are_not_two_independent_walls_and_collisions_average():
    idx = torch.tensor([[1,1,3,0],[0,1,0,0]])
    active = torch.tensor([[True,True,True,False],[True,True,False,False]])
    use = proj.unique(idx,active)
    torch.testing.assert_close(use,torch.tensor([[True,False,True,False],[True,True,False,False]]))
    p = torch.rand(2,4,3).softmax(-1)
    base = torch.rand(4,3).softmax(-1)
    out,n = proj.deposit(p,idx,use,base)
    torch.testing.assert_close(n.flatten(),torch.tensor([1.,2.,0.,1.]))
    torch.testing.assert_close(out[1],.5*(p[0,0]+p[1,1]))
    torch.testing.assert_close(out[2],base[2])


def test_differentiable_away_from_support_boundaries():
    p = torch.randn(2,8,5,dtype=torch.float64,requires_grad=True)
    q = torch.randn(2,4,dtype=torch.float64,requires_grad=True)
    active = torch.ones_like(p[:,:,0],dtype=torch.bool)
    def operation(x,t):
        u = x.softmax(2)
        return proj.proposal(u,active,proj.change(proj.render(u,active),t.softmax(1)))
    assert torch.autograd.gradcheck(operation,(p,q),fast_mode=True)
