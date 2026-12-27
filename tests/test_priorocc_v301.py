import torch
from tools.eval import continuous_v301 as c


def simple():
    K = torch.eye(3).view(1,1,3,3).repeat(1,6,1,1)
    K[:,:,0,0] = K[:,:,1,1] = 1000.
    K[:,:,0,2],K[:,:,1,2] = 800.,450.
    poses = torch.eye(4).view(1,1,4,4).repeat(1,6,1,1)
    xyz = torch.tensor([[0.,0.,10.],[.05,.15,4.],[1.,1.,-2.]])
    depth = torch.full((4224,88),1./88.)
    return c.coordinates(xyz,K,poses,depth)


def test_views_normalized_and_no_vote_outside():
    s = simple()
    assert s.ray.shape==(12,4)
    assert s.features.abs().max()<=1.00001
    w = torch.zeros(3).index_add_(0,s.cell,s.factor.sum(1))
    torch.testing.assert_close(w,torch.tensor([1.,1.,0.]))
    assert (s.ray//704==s.ray[:,0:1]//704).all()
    f = (s.features[:,:,-2:]*s.factor[:,:,None]).sum(1)
    torch.testing.assert_close(f,torch.zeros_like(f),atol=1.e-5,rtol=0.)


def test_teacher_forward_identical_and_backward_budget():
    torch.manual_seed(50)
    s = simple()
    x = torch.randn(*s.factor.shape,17,requires_grad=True)
    teacher = torch.rand_like(s.factor,requires_grad=True)
    normal = c.fuse(x,s)
    adjusted = c.fuse(x,s,teacher)
    assert torch.equal(normal,adjusted)
    adjusted.sum().backward()
    assert teacher.grad is None
    expected = c.priority(s,teacher.detach())
    torch.testing.assert_close(x.grad,expected[:,:,None].expand_as(x))
    assert (expected>=0).all() and not torch.equal(s.factor,expected)
    total = torch.zeros(3).index_add_(0,s.cell,expected.sum(1))
    torch.testing.assert_close(total,torch.tensor([1.,1.,0.]))
    torch.testing.assert_close(s.factor,c.priority(s,torch.full_like(teacher,.7)))


def test_offset_is_antisymmetric_about_range_control():
    torch.manual_seed(10)
    s = simple()
    value = torch.randn(4224,8,17)
    x = c.predict(value,s,'offset')
    reversed_ = c.predict(value,s,'offset','flip')
    control = c.predict(value,s,'range')
    torch.testing.assert_close(.5*(x+reversed_),control)
    torch.testing.assert_close(c.predict(value,s,'offset','remove'),control)
    assert (x-control).abs().max()>.001


def test_matched_parameter_budget_and_camera_shift():
    torch.manual_seed(23)
    net = c.Student()
    assert sum(w.numel() for w in net.parameters())==34984
    x = torch.randn(4224,256)
    d = torch.randn(4224,3)
    torch.testing.assert_close(net(x,d,'image'),net(c.prior.shift(x),d))
    assert torch.equal(c.prior.shift(c.prior.shift(x)),x)
