"""Conservation, identification controls and sparse implementation of the two roles."""
import pytest
import torch

from tools.eval import ownership_v221 as o, space_v211 as s


def data(precision=torch.double):
    g = torch.Generator().manual_seed(14)
    w = torch.rand(23,9,dtype=precision,generator=g)
    z = torch.randn(23,17,dtype=precision,generator=g)*4
    a = torch.rand(23,9,dtype=precision,generator=g)
    v = torch.rand(23,9,generator=g)>.3
    v[0] = False
    v[1] = False
    v[1,0] = True
    a[2:5] = torch.tensor([0.,1.,.25]).view(3,1)
    z[3:5,o.MOVABLE] = torch.tensor([100.,-100.],dtype=precision).view(2,1)
    return w,v,a,z


@pytest.mark.parametrize('mode',o.MODES)
@pytest.mark.parametrize('precision',[torch.float,torch.double])
def test_same_marginals(mode,precision):
    w,v,a,z = data(precision)
    plan = o.assign(w,v,a,z,mode)
    r,d = torch.meshgrid(torch.arange(len(w)),torch.arange(w.size(1)),indexing='ij')
    joint = plan.joint(r,d)
    tol = 3.e-6 if precision==torch.float else 1.e-13
    assert joint.min()>=-tol
    torch.testing.assert_close(joint.sum(2),w*v,atol=tol,rtol=tol)
    torch.testing.assert_close(joint.sum(1),(w*v).sum(1,keepdim=True)*z.softmax(1),atol=tol,rtol=tol)
    torch.testing.assert_close(joint[:,:,o.MOVABLE].sum(2),plan.mobile,atol=tol,rtol=tol)
    assert (joint[~v]==0).all()
    assert plan.delta[:5].abs().max()<tol
    covariance = (plan.delta*a).sum(1)
    if mode in ('paired','symmetric'):
        assert covariance.min()>=-tol and covariance.max()>.00001
    elif mode in ('reverse','opposite'):
        assert covariance.max()<=tol and covariance.min()<-.00001
    else:
        assert plan.delta.abs().max()==0


def test_reversible_identical_strength():
    d = data()
    x,y = (o.assign(*d,mode=m) for m in ('symmetric','opposite'))
    torch.testing.assert_close(x.delta,-y.delta,atol=0,rtol=0)
    assert torch.count_nonzero(x.delta)>10


@pytest.mark.parametrize('case',[.12,.5,.9])
def test_two_atom_optimal_support(case):
    w = torch.tensor([[.2,.3,.5]])
    a = torch.tensor([[1.,0.,1.]])
    z = torch.full((1,17),-torch.inf)
    z[0,4] = torch.tensor(case).log()
    z[0,11] = torch.tensor(1.-case).log()
    for mode,target in [('paired',min(.7,case)),('reverse',max(0.,case-.3))]:
        x = o.assign(w,w>0,a,z,mode)
        torch.testing.assert_close((x.mobile*a).sum(),torch.tensor(target))


def test_autograd_and_dead_ray():
    w,v,a,z = data()
    g = [x.requires_grad_() for x in (w,a,z)]
    for mode in o.MODES:
        plan = o.assign(w,v,a,z,mode)
        grads = torch.autograd.grad(plan.mobile.square().sum(),g,allow_unused=True)
        assert all(x is not None and x.isfinite().all() and (x[0]==0).all() for x in grads)
    w,a,z = [x[6:8].detach().requires_grad_() for x in g]
    assert torch.autograd.gradcheck(lambda p,r,q:o.assign(p,v[6:8],r,q).mobile,(w,a,z))


def test_two_factor_pool_and_role_maps_are_aligned():
    g = torch.Generator().manual_seed(54)
    xyz = torch.rand(12,3,2,3,3,generator=g)
    xyz[...,2] *= 10
    xyz[6:,...,0] -= 5.
    sites = s.locations(xyz)
    p = torch.randn(12,3,2,3,generator=g).softmax(1)
    z = torch.randn(12,17,2,3,generator=g)
    a = torch.rand(p.shape,generator=g)
    plan = o.factorize(p,xyz[...,2]<5.4,a,z)
    pooled = s.pool(sites,o.images(plan.mass,p.shape),o.images(plan.classes,p.shape),
                    (o.images(plan.delta,p.shape),o.images(plan.contrast,p.shape)))
    brute = torch.zeros(80000,17)
    d = (sites.depth//6)%3
    brute.index_add_(0,sites.column,plan.joint(sites.ray,d))
    brute = brute.reshape(2,200,200,17)
    torch.testing.assert_close(pooled,brute.permute(0,3,1,2))
    roles = o.reduce_roles(plan,sites)
    torch.testing.assert_close(roles[...,0],brute[...,o.MOVABLE].sum(3).transpose(1,2))
    torch.testing.assert_close(roles.sum(3),brute.sum(3).transpose(1,2))
    assert (roles[0,:99]==0).all() and (roles[1,99:]==0).all()


def test_reject_mismatched_values():
    w,v,a,z = data()
    for d in [(w,v.float(),a,z),(w,v,a,z[:,:16]),(w,v,a[:,1:],z)]:
        with pytest.raises(ValueError):
            o.assign(*d)
    with pytest.raises(ValueError):
        o.assign(w,v,a,z,'not-paired')
