import pytest
import torch
from tools.eval import frustum_v262 as f, space_v211, trace_v245


def example():
    k = torch.tensor([[600.,0.,780.],[0.,650.,420.],[0.,0.,1.]]).expand(1,6,3,3).clone()
    e = torch.eye(4).expand(1,6,4,4).clone()
    e[0,:,0,3] = torch.arange(6)
    e[0,:,1,3] = torch.arange(6)*.15
    e[0,:,2,3] = -1.
    return k,e


def test_grid_order_recovers_exact_original_cell_centers():
    for factor in (1,2,4,8):
        pts = f.centers(factor,'cpu')
        original = f.centers(1,'cpu')
        ids = trace_v245.compact(torch.arange(640000),factor)
        got = original.double().new_zeros(len(pts),3).index_add_(0,ids,original.double())/factor**3
        torch.testing.assert_close(pts,got.float(),atol=8.e-6,rtol=0.)


def test_camera_inverse_and_lookup_match_endpoint_rays():
    k,e = example()
    e[0,3,:3,:3] = torch.tensor([[0.,-1.,0.],[0.,0.,1.],[-1.,0.,0.]])
    xyz = space_v211.frustum(k,e)
    for i in (0,3,5):
        points = xyz[i,(1,6,87),(11,1,14),(10,16,41)]
        u,v,z = f.project(points,k,e)
        torch.testing.assert_close(u[i],torch.tensor([10.,16.,41.])*(703./43.),atol=2.e-4,rtol=0.)
        torch.testing.assert_close(v[i],torch.tensor([11.,1.,14.])*17.,atol=2.e-4,rtol=0.)
        torch.testing.assert_close(z[i],torch.tensor([1.5,4.,44.5]))
        sites = f.lookup(points,k,e)
        own = sites.rays[:,0]//704==i
        assert own.sum()==3
        best = sites.rays[own].gather(1,sites.coeff[own].argmax(1,keepdim=True)).flatten()
        assert best.tolist()==[i*704+y*44+x for x,y in zip((10,16,41),(11,1,14))]
        assert ((sites.rays//704)==(sites.rays[:,:1]//704)).all()
        torch.testing.assert_close(sites.coeff.sum(1),torch.ones(len(sites.cell)))


@pytest.mark.parametrize('mode',f.MODES)
def test_nonnegative_mass_and_no_votes_for_invisible_points(mode):
    k,e = example()
    pts = torch.tensor([[2.,0.,5.],[0.,0.,-3.],[0.,0.,50.],[0.,0.,10.]])
    sites = f.lookup(pts,k,e)
    g = torch.Generator().manual_seed(256)
    x = torch.randn(4224,88,generator=g)
    p,a = x.softmax(1),x.sigmoid()
    z = torch.randn(4224,17,generator=g)
    valid = torch.rand(4224,88,generator=g)>.05
    raw = f.features(sites,p,z,a,valid,mode)
    assert torch.isfinite(raw).all() and raw.min()>=0
    torch.testing.assert_close(raw[:,:17].sum(1),raw[:,17],rtol=1.e-5,atol=1.e-6)
    assert raw[1:3].count_nonzero()==0 and raw[0].sum()>0
    assert f.trace(sites,p,z,a,valid,mode)[1:3].count_nonzero()==0
    if mode=='behind':
        total = f.features(sites,p,z,a,valid,'survive')[:,:18]+raw[:,:18]
        torch.testing.assert_close(total,f.features(sites,p,z,a,valid,'flat')[:,:18])
    if mode=='uniform':
        torch.testing.assert_close(raw[:,0],raw[:,16])


def test_calibrated_feature_registration():
    from tools.eval import taps_v261
    for stride in (8,16):
        height,width = 256//stride,704//stride
        v,u = torch.meshgrid(torch.arange(height),torch.arange(width),indexing='ij')
        sample = ((u+100*v)*stride).float().expand(1,256,-1,-1)
        y = taps_v261.registered(sample,stride)
        torch.testing.assert_close(y[0,0,3,10],torch.tensor(10.*703/43+3.*17*100))
        assert y[0,0,-1,-1]==sample[0,0,-1,-1]
