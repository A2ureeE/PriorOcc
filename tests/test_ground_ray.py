"""Check mass identities against the complete joint table on tiny fixtures."""
import pytest
import torch

from tools.eval import audit_ground_ray as a, run_v95

b,ray = a.b,a.ray


def examples():
    torch.manual_seed(41)
    n,d,h,w = 3,7,4,2
    net = ray.GroundLifter(4,17,d,rank=2)
    s = torch.randn(n,17,h,w,requires_grad=True)
    u = torch.randn(n*d*h*w,2,requires_grad=True)
    v = torch.randn(n*h*w,2,17,requires_grad=True)
    x = torch.randn(n,d,h,w,3)
    dp = torch.randn(n,d,h,w,requires_grad=True).softmax(1)
    return net,x,dp,s,u,v


def dense(net,dp,s,u,v):
    n,d,h,w = dp.shape
    rows = torch.arange(dp.numel())
    camera,cell,depth = rows//(d*h*w),rows%(h*w),rows//(h*w)%d
    px = camera*(h*w)+cell
    q = net.compute_live_joint_q(s,None,None,u,v,camera,depth,px,cell,d,h*w)
    return dp[...,None]*q.reshape(n,d,h,w,17)


def test_ground_group_logit_matches_value_and_derivative_of_original_at_origin():
    net,x,p,s,u,v = examples()
    alpha = torch.zeros((),requires_grad=True)
    n,d,h,w = p.shape
    z = s.permute(0,2,3,1)[:,None]+alpha*net.j_scale*torch.einsum(
        'ndhwr,nhwrc->ndhwc',u.view(*p.shape,2),v.view(n,h,w,2,17))
    a,bg = ray.split(z)
    true = a.logsumexp(-1)-bg.logsumexp(-1)
    approx = ray.group_score(s,u*alpha,v,net.j_scale,d)
    torch.testing.assert_close(true,approx)
    probe = torch.randn_like(p)
    grad = lambda f: torch.autograd.grad((f*probe).sum(),alpha)[0]
    torch.testing.assert_close(grad(true),grad(approx))


@pytest.mark.parametrize('mode',['transport','rotated','label'])
def test_protected_mass_and_odds_with_mixed_groups_are_exact(mode):
    net,x,p,s,u,v = examples()
    base,uu,vv = net.condition(x,p,s,u,v,'group')
    d,l,r = net.condition(x,p,s,u,v,mode)
    b0 = dense(net,base,s,uu,vv)
    b1 = dense(net,d,s,l,r)
    a0,z0 = ray.split(b0)
    a1,z1 = ray.split(b1)
    torch.testing.assert_close(z1,z0,rtol=3e-5,atol=1e-8)
    torch.testing.assert_close(a0.sum((1,4)),a1.sum((1,4)))
    assert (a1-a0).abs().max()>1e-4
    torch.testing.assert_close(b1.sum(-1),d)
    torch.testing.assert_close(d.sum(1),torch.ones_like(d[:,0]))
    score = l[1].view_as(d)
    torch.testing.assert_close(a1.sum(-1),score.sigmoid()*d)
    # Cross-product ratios include group normalizers, even across all 3 cameras.
    pairs = torch.tensor([[4,3,1,7,11],[14,4,6,11,14],[16,1,0,0,5],[19,2,4,15,12]])
    margin = b.surface.pair_margin(l,r,net,pairs,7,8)
    t = b1.transpose(1,2).transpose(2,3).reshape(24,7,17).log()
    i,da,db,ca,cb = pairs.T
    torch.testing.assert_close(margin,t[i,da,ca]+t[i,db,cb]-t[i,da,cb]-t[i,db,ca])
    margin.sum().backward()
    for k in (s,u,v):
        assert k.grad.abs().sum()>0 and torch.isfinite(k.grad).all()


def test_fallback_off_plane_and_saturated_distributions():
    net,x,p,s,u,v = examples()
    for z in (-110.,0.,110.):
        logit = torch.full_like(p,z,requires_grad=True)
        for like in (torch.zeros_like(p),torch.ones_like(p),ray.likelihood(x)):
            q,score = ray.transport(p,logit,like)
            assert torch.isfinite(q).all() and torch.isfinite(score).all()
            torch.testing.assert_close(q.sum(1),torch.ones_like(q[:,0]))
            if like.std()==0 or z<0:
                torch.testing.assert_close(q,p)
            grad, = torch.autograd.grad((q.square()+score.square()).mean(),logit)
            assert torch.isfinite(grad).all()
    r = ray.ratio(p,ray.likelihood(x))
    torch.testing.assert_close(ray.distribute(p,s,r).sum(1),torch.ones_like(p[:,0]))
    with pytest.raises(ValueError):
        ray.likelihood(x[:,:,:1])
    with pytest.raises(ValueError):
        net.condition(x,p,s,u,v,'all')


def test_queue_and_full_model_backward(monkeypatch):
    assert tuple(run_v95.GROUPS['v115'])==b.GROUND_STUDENTS
    stages = dict(run_v95.stages('v115'))
    assert 'v115_group' in str(stages['classes'][1])
    assert 'v115_transport_b4' in stages
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    args = torch.randn(152,256,1,1)*.02, torch.zeros(152)
    feat = torch.randn(4,256,3,4)
    xyz = torch.rand(4,88,3,4,3)*3
    for name in b.GROUND_STUDENTS:
        model = b.RealV7BenchModel(name,*args).train()
        assert not model.requires_prior
        assert sum(p.numel() for p in model.parameters())==150111
        logits,dp,aux,_ = model.forward_frame(feat,None,xyz,batch_size=2,return_aux=True)
        torch.testing.assert_close(dp.sum(1),torch.ones_like(dp[:,0]))
        assert logits.shape[:4]==(2,8,8,16)
        rows = torch.tensor([[0,5,82,7,11],[31,45,25,2,3]])
        y = torch.randint(0,17,(2,8,8,16))
        mass = b.joint_support_loss(dp,xyz,aux['joint'],None,torch.ones_like(aux['s_vis_log']),
                                    y,torch.ones_like(y,dtype=torch.bool),torch.ones(18),b.GRID_CFG)
        loss = logits.square().mean()+dp.square().mean()+aux['p_vg_log'].square().mean()+mass
        (loss+b.surface.pair_loss(aux['joint'],rows,88,12)).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
