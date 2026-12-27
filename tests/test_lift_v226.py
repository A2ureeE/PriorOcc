import types
import pytest
import torch
from tools.eval import lift_v226 as lift

s,o = lift.space,lift.o


@pytest.mark.parametrize('mode',o.MODES)
def test_bounded_modulation_agrees_with_per_site_joint_and_gradient(mode):
    g = torch.Generator().manual_seed(37)
    p = torch.rand(12,3,2,2,generator=g).softmax(1)
    z = torch.randn(12,17,2,2,generator=g)
    a = torch.rand(12,3,2,2,generator=g)
    x = torch.randn(12,64,2,2,generator=g)
    xyz = torch.rand(12,3,2,2,3,generator=g)*3-1.26
    sites = s.locations(xyz)
    plan = o.factorize(p,lift.physical(xyz),a,z,mode)
    adapter = lift.Modulator()
    with torch.no_grad():
        first = adapter(sites,p,x,plan)
        torch.testing.assert_close(s.pool(sites,p,x),first,rtol=0,atol=0)
        adapter.params.normal_(generator=g)
    actual = adapter(sites,p,x,plan)
    ray = sites.ray
    depth = (sites.depth//4)%3
    exact = plan.joint(ray,depth)
    v = o.flatten(x)[ray]
    g1,g2 = adapter.params.tanh().chunk(2,-1)
    direct = v*p.flatten()[sites.depth,None]+(exact[:,:,None]*(.35*g1[None]*v[:,None,:]+1.05*g2[None])).sum(1)
    table = torch.zeros(80000,64).index_add_(0,sites.column,direct)
    expected = table.view(2,200,200,64).permute(0,3,1,2)
    torch.testing.assert_close(actual,expected)
    d1,d2 = [torch.autograd.grad(h.square().mean()*1000.,adapter.params)[0] for h in (actual,expected)]
    assert (d1!=0).any()
    torch.testing.assert_close(d1,d2)
    assert (plan.mass[~o.flatten(lift.physical(xyz))]==0).all()


def test_fixed_xy_and_height_bounds():
    xyz = torch.tensor([[-40.,-40.,-1.],[-40.1,0.,0.],[39.9,0.,5.4],[0.,0.,-1.1],[40.,0.,0.]])
    assert lift.physical(xyz).tolist()==[True,False,False,False,False]


def test_train_support_and_masked_loss():
    y = torch.tensor([4,16,17,17,255,11])
    v = torch.tensor([True,True,True,True,True,False])
    counts,weight = lift.class_weights(({5:y},{5:v}),[5])
    assert counts.tolist()==[0]*4+[1]+[0]*11+[1,2]
    assert weight[17]<weight[4]
    score = torch.randn(6,18,requires_grad=True)
    l = lift.objective(score,y,v,weight)
    l.backward()
    assert (score.grad[4:]==0.).all()
    assert (score.grad[:4]!=0.).all()


def test_one_trunk_prediction_and_role_reuse():
    p = lift.f.Prior()
    depth = torch.nn.Conv2d(256,152,1)
    model = types.SimpleNamespace(depth=depth,spatial=lambda bev:bev)
    prior = lift.Front(model,p)
    k = torch.tensor([[900.,0.,801.],[0.,980.,405.],[0.,0.,1.]]).expand(1,6,3,3)
    pose = torch.eye(4).expand(1,6,4,4).clone()
    pose[...,1,1],pose[...,2,2],pose[...,2,1],pose[...,1,2] = 0.,0.,-1.,1.
    x = torch.randn(6,256,16,44)
    with torch.no_grad():
        y = prior(x,k,pose)
        a,m = prior.lift(x,k,pose,roles=True)
        b,n = prior.lift(x,k,pose,roles=True,mode='independent')
        torch.testing.assert_close(y,a,atol=0,rtol=0)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(m.sum(-1),n.sum(-1))
        assert (m-n).abs().max()>1.e-5
        with pytest.raises(ValueError):
            prior.lift(x,k,pose,roles=True,mode='none')
