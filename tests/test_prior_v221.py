import torch
from tools.eval import prior_v221 as f


def test_affine_ray_slopes_and_batch_flattening():
    k = torch.tensor([[1000.,0.,801.],[0.,988.,417.],[0.,0.,1.]]).expand(2,6,3,3).clone()
    e = torch.eye(4).expand(2,6,4,4).clone()
    e[:,2:,2,3] = 1.2
    e[:,0,0,0] = -1.
    xyz = f.labels.space.frustum(k,e)
    direction = f.directions(k,e)
    torch.testing.assert_close((xyz[:,-1]-xyz[:,0]).reshape(2,-1,3)/43.5,direction,atol=1e-6,rtol=1e-6)
    torch.manual_seed(19)
    x = torch.randn(12,256,16,44)
    prior = f.Prior()
    z,a = prior(x,xyz)
    i = torch.tensor([0,703,704,714,4121])
    for b in range(2):
        sl = slice(6*b,6*(b+1))
        subset = f.values(x[sl],i)
        torch.testing.assert_close(subset,f.o.flatten(x[sl])[i])
        z1,a1 = prior.rows(subset,direction[b,i])
        torch.testing.assert_close(f.o.flatten(z[sl])[i],z1)
        torch.testing.assert_close(f.o.flatten(a[sl])[i],a1.sigmoid())


def test_prior_ignores_masked_and_dead_sites():
    g = torch.Generator().manual_seed(75)
    z = torch.randn(4,17,generator=g,requires_grad=True)
    a = torch.zeros(4,3,requires_grad=True)
    p = torch.ones(4,3)/3
    y = torch.tensor([[4,11,255],[255,255,255],[2,4,9],[11,11,11]])
    loss = f.objective(z,a,y,p)
    loss.backward()
    assert a.grad[0,0]<0 and a.grad[0,1]>0
    assert (a.grad[y==255]==0).all() and (z.grad[1]==0).all()
    assert (a.grad[2]<0).all() and (a.grad[3]>0).all()
    assert f.objective(z,a,y.fill_(255),p)==0
