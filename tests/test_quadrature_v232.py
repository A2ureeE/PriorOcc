import pytest
import torch
from tools.eval import quadrature_v232 as r


def test_only_deposited_physical_atoms_can_donate():
    from tools.eval import screen_v232 as screen
    xyz = torch.zeros(6,5,1,1,3)
    xyz[:,0,:,:,0] = torch.nextafter(torch.tensor(40.),torch.tensor(0.))
    xyz[:,1,:,:,0] = -40.01
    xyz[:,2,:,:,2] = -2.
    xyz[:,3,:,:,0] = -40.
    p = torch.full_like(xyz[...,0],.2)
    sites = screen.c.quick.sites(xyz,p,'top2')
    assert screen.base.physical(xyz)[:,0].all()
    assert int(sites.depth.numel())==6*4
    active = screen.effective(xyz,sites)
    assert not active[:,:3].any() and active[:,3:].all()


def sample(dtype):
    g = torch.Generator().manual_seed(370)
    p = torch.randn(69,88,generator=g,dtype=dtype).softmax(1)
    mask = torch.rand(69,88,generator=g)>.25
    mask[:2] = False
    mask[1,80] = True
    a = torch.rand(69,88,generator=g,dtype=dtype)
    z = torch.randn(69,17,generator=g,dtype=dtype)
    z[2,r.o.MOVABLE] = -1.e8
    z[3,r.o.MOVABLE] = 1.e8
    return r.o.assign(p,mask,a,z)


@pytest.mark.parametrize('dtype',[torch.double,torch.float])
@pytest.mark.parametrize('k',[2,7,16])
@pytest.mark.parametrize('arm',['balanced','spread','inverse','plain'])
def test_positive_support_two_moments_and_budget(dtype,k,arm):
    src = sample(dtype)
    val = r.coarsen(src,k,arm)
    assert (val.mass>=0).all() and (val.mobile<=val.mass).all() and (val.mobile>=0).all()
    assert (val.mass[src.mass==0]==0).all() and ((val.mass>0).sum(1)<=2*k).all()
    tol = 3.e-5 if dtype==torch.float else 1.e-12
    torch.testing.assert_close(r.moments(val.mass),r.moments(src.mass),rtol=tol,atol=tol)
    if arm!='plain':
        torch.testing.assert_close(r.moments(val.mobile),r.moments(src.mobile),rtol=tol,atol=tol)
        torch.testing.assert_close(r.moments(val.mass-val.mobile),r.moments(src.mass-src.mobile),rtol=tol,atol=tol)


def test_continuous_centres_and_holes():
    a = torch.tensor([[.5,0.,0.,0.,.5],[.1,.1,.4,.3,.1],[1.,0.,0.,0.,0.]])
    b = r.integrate(a,torch.tensor([[1],[2],[4]]),4)
    torch.testing.assert_close(a[0],b[0])
    torch.testing.assert_close(b[1],torch.tensor([0.,.3,.2,.5,0.]))
    torch.testing.assert_close(a[2],b[2])


def test_gradient_away_from_kinks():
    w = torch.tensor([[.3,.13,.24,.11,.09,.14]],requires_grad=True,dtype=torch.double)
    assert torch.autograd.gradcheck(lambda x:r.integrate(x,torch.tensor([[3]]),3),w)


def test_combined_class_integral():
    p = sample(torch.double)
    r1 = r.coarsen(p,8,'spread')
    # Conditional class masses consist of a shared ray prior plus an
    # affine role contrast. Matching each role moment suffices for all 17.
    def total(w,m):
        return r.moments(w)[:,:,None]*p.classes[:,None]+r.moments(w*0.+m-w*p.share)[:,:,None]*p.contrast[:,None]
    torch.testing.assert_close(total(r1.mass,r1.mobile),total(p.mass,p.mobile))
