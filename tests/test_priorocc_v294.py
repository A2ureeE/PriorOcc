import torch
from tools.eval import distance_v294 as d


def inputs():
    g = torch.Generator().manual_seed(294)
    x = torch.randn(12,256,generator=g)
    v = torch.randn(12,3,generator=g)
    h = torch.randn(12,generator=g)
    p = torch.randn(12,88,generator=g).softmax(1)
    valid = torch.rand(12,88,generator=g)>.5
    valid[0] = False
    p[1] = 0
    p[3,1:6] = 0
    return x,v,h,p,valid


def test_equal_budget_and_identity_initialization():
    values = inputs()
    p = values[3]
    for scheme in d.MODES:
        if scheme=='displaced':
            continue
        net = d.Student(scheme)
        assert sum(w.numel() for w in net.parameters())==34854
        z,a,_ = net.field(*values[:4])
        assert not torch.count_nonzero(a)
        i,b,q = d.law(net,*values,check=True)
        torch.testing.assert_close(q,p[i,b,None]*z.softmax(1)[i],atol=1.e-7,rtol=1.e-5)
        torch.testing.assert_close(d.marginal(p,i,b,q),p)


def test_class_labels_change_depth_only_if_the_orders_are_different():
    p = torch.tensor([[.4,.1,.5],[.5,.1,.4]])
    valid = torch.tensor([[True,False,True],[True,False,True]])
    z = torch.zeros(2,17)
    z[0,0] = z[1,1] = 10.
    coeff = torch.zeros(2,1,17)
    coeff[:,0,0] = -1.
    coeff[:,0,1] = 1.
    phi = torch.tensor([[[-1.],[0.],[1.]]]).expand(2,3,1)
    def solve(mode):
        s,a = d.budget(z,coeff,mode)
        i,b,q = d.allocate(p,valid,s,a,phi,True)
        return d.marginal(p,i,b,q)
    for mode in ('flat','average'):
        torch.testing.assert_close(solve(mode),p)
    updated = solve('normal')
    assert updated[0,0]>.7 and updated[1,2]>.7
    torch.testing.assert_close(updated[:,1],p[:,1])
    torch.testing.assert_close(updated.sum(1),p.sum(1))
    assert not torch.allclose(updated,solve('change'))


def test_only_visible_free_supervision_can_discourage_an_empty_depth():
    p = torch.tensor([[.25,.25,.25,.25]])
    y = torch.tensor([[255,17,3,255]],dtype=torch.uint8)
    a = torch.zeros((1,4,17),requires_grad=True)
    phi = torch.eye(4)[None]
    m = torch.ones(17)
    old = d.conditional_loss(a,phi,p,y,m,False)
    actual = d.conditional_loss(a,phi,p,y,m,True)
    torch.testing.assert_close(old,torch.tensor(0.))
    torch.testing.assert_close(actual,torch.log(torch.tensor(2.)))
    actual.backward()
    torch.testing.assert_close(a.grad[0,:,3],torch.tensor([0.,.5,-.5,0.]))
    assert torch.count_nonzero(a.grad)==2


def test_log_normalization_does_not_impute_empty_or_excluded_pairs():
    z = torch.randn(4,17).softmax(1)
    a = torch.randn(4,5,17,requires_grad=True)
    phi = torch.randn(4,7,5)
    valid = torch.ones(4,7,dtype=torch.bool)
    valid[3] = False
    p = torch.rand(4,7)
    p[1] = 0
    p[2,:5] = 0
    i,b,v = d.allocate(p,valid,z,a*500.,phi,True)
    new = d.marginal(p,i,b,v)
    assert v.isfinite().all() and not new[1].count_nonzero()
    torch.testing.assert_close(new[3],p[3])
    torch.testing.assert_close(new.sum(1),p.sum(1))
    (new*torch.randn_like(new)).sum().backward()
    assert a.grad.isfinite().all()


def test_visible_conditionals_and_real_image_gradients():
    x,r,z,p,_ = inputs()
    net = d.Student('full')
    y = torch.randint(0,18,p.shape,dtype=torch.uint8)
    y[:,10:30] = 255
    target = torch.randn(12,17).softmax(1)
    image,depth = d.objective(net,(x,r,z,p,y,target),torch.ones(17))
    (image+depth).backward()
    grad = net.net[-1].weight.grad
    assert torch.isfinite(grad).all() and grad[:17].abs().sum()>0. and grad[17:].abs().sum()>0.
    no_y = torch.full_like(y,255)
    zero = d.objective(net,(x,r,z,p,no_y,target),torch.ones(17))[1]
    torch.testing.assert_close(zero,torch.tensor(0.))


def test_sparse_and_dense_class_laws_match():
    x,r,h,p,valid = inputs()
    z,a,phi = d.Student().field(x,r,h,p)
    a = torch.randn_like(a)
    s = z.softmax(1)
    i,b,v = d.allocate(p,valid,s,a,phi,True)
    weighted = (p*valid)[:,:,None]*torch.bmm(phi,a).exp()
    ref = weighted/weighted.sum(1,keepdim=True).clamp_min(1.e-30)
    ref = ref*s[:,None,:]*(p*valid).sum(1)[:,None,None]
    torch.testing.assert_close(v,ref[i,b],rtol=1.e-5,atol=1.e-7)


def test_singleton_subnormal_surface_has_a_finite_normalized_target():
    devices = ['cpu','cuda'] if torch.cuda.is_available() else ['cpu']
    for device in devices:
        p = torch.tensor([[1.,1.e-41,0.,0.]],device=device)
        y = torch.tensor([[17,6,255,255]],device=device,dtype=torch.uint8)
        a = torch.zeros(1,4,17,device=device,requires_grad=True)
        phi = torch.eye(4,device=device)[None]
        loss = d.conditional_loss(a,phi,p,y,torch.ones(17,device=device))
        torch.testing.assert_close(loss,-p[0,1].double().log().float())
        loss.backward()
        torch.testing.assert_close(a.grad[0,:,6],torch.tensor([1.,-1.,0.,0.],device=device))
