import torch
import pytest
from projects.priorocc31 import projection as view


def test_rank_write_matches_forward_and_all_gradients():
    torch.manual_seed(314)
    for n in (0, 1, 105):
        weight = torch.randn(n, 3, dtype=torch.double, requires_grad=True)
        vector = torch.randn(7, 3, 12, dtype=torch.double, requires_grad=True)
        i = torch.randint(0, 7, (n,))
        j = torch.randint(0, 4, (n,))
        expected = weight.new_zeros(5, 12).index_add_(0, j, torch.einsum('nk,nkc->nc', weight, vector[i]))
        actual = view.Write.apply(weight, vector, i, j, 5, 11)
        torch.testing.assert_close(actual, expected)
        g = torch.randn_like(actual)
        before = torch.autograd.grad((expected * g).sum(), [weight, vector])
        after = torch.autograd.grad((actual * g).sum(), [weight, vector])
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=1.e-10, atol=1.e-10)


def test_rank_write_finite_differences_and_bad_addresses():
    a = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
    b = torch.randn(4, 3, 2, dtype=torch.double, requires_grad=True)
    i = torch.tensor([0, 0, 1, 2, 3])
    j = torch.tensor([2, 0, 1, 0, 0])
    assert torch.autograd.gradcheck(lambda u,v:view.Write.apply(u,v,i,j,3,2), (a,b))
    with pytest.raises(ValueError):
        view.Write.apply(a,b,i,j[:-1],3,1)


def test_appearance_is_camera_local_and_preserves_channel_sum():
    torch.manual_seed(53)
    p = torch.rand(1408, 88, dtype=torch.float64)
    p[2:5] = 0.
    p[7, 1:] = 0.
    v = torch.randn(1408, 11, dtype=p.dtype)
    a,d = view.appearance(p, v)
    p2,v2 = p.clone(),v.clone()
    p2[704:] = 0.
    v2[704:] = 1.e3
    b,e = view.appearance(p2, v2)
    torch.testing.assert_close(a[:704], b[:704])
    torch.testing.assert_close(d[:704], e[:704])
    assert not e[704:].count_nonzero()
    for x in (view.balanced(p,a), view.ordered(p,a)):
        torch.testing.assert_close(x.sum(1), torch.zeros_like(a[:,0]), atol=1.e-11, rtol=0.)
        assert (x.abs()<=p+1.e-10).all()


def test_boundary_context_image_support_and_batched_addresses():
    p = torch.full((4224*2,88),1./88.)
    xyz = torch.zeros((len(p),88,3))
    xyz[:, :4, 2] = -3.
    xyz[:, 4, 2] = 7.
    xyz[:, 5, 0] = -40.1
    xyz[:, 6, 0] = 40.
    sites = view.addresses(p,xyz)
    assert sites.admit[0,:7].tolist()==[True,True,False,False,False,True,False]
    assert not sites.physical[:,:7].any() and not sites.semantic[:,:7].any()
    assert (sites.compact[4224:]-sites.compact[:4224]==80000).all()
    assert (sites.column[4224:]-sites.column[:4224]==40000).all()
    assert (sites.scale>1.).all()


def sample(n,dev):
    k = torch.tensor([[940.,0.,800.],[0.,940.,450.],[0.,0.,1.]],device=dev).repeat(n,6,1,1)
    e = torch.tensor([[0.,0.,1.,0.],[-1.,0.,0.,0.],[0.,-1.,0.,1.7],[0.,0.,0.,1.]],device=dev).repeat(n,6,1,1)
    d,x,h = [torch.randn(n*6,c,16,44,device=dev,requires_grad=True) for c in (88,64,256)]
    return view.frustum(k,e),d,x,h


def test_front_gradients_and_batch_isolation():
    torch.manual_seed(12)
    net = view.Projection()
    xyz,d,x,h = sample(2,'cpu')
    grid,cue = net(xyz,d.softmax(1),x,h)
    assert grid.shape==(2,64,200,200) and cue.shape==(2,80000,17)
    assert (cue.square().sum(-1)<=1.000001).all()
    assert (cue.sum(-1)==0.).any()
    with torch.no_grad():
        each = net(xyz[6:],d[6:].softmax(1),x[6:],h[6:])
    for batched,own in zip((grid,cue),each):
        torch.testing.assert_close(batched[1],own[0],atol=2.e-6,rtol=1.e-5)
    loss = (grid[0].square().sum()+cue[0,:,4].sum())/1000.
    loss.backward()
    for v in [d,x,h,*net.parameters()]:
        assert torch.isfinite(v.grad).all() and v.grad.abs().sum()>0.
    for v in [d,x,h]:
        assert not v.grad[6:].count_nonzero()
