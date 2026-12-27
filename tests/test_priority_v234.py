import pytest
import torch
from tools.eval import priority_v234 as p, prior_v221 as f, space_v211 as s


def data():
    torch.manual_seed(7483)
    x = torch.randn(6,256,16,44)
    k = torch.tensor([[1300.,0.,800.],[0.,1200.,450.],[0.,0.,1.]]).expand(1,6,3,3)
    e = torch.eye(4).repeat(1,6,1,1)
    e[:,:,:3,:3] = torch.tensor([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
    e[:,:,2,3] = torch.linspace(1.,2.,6)
    xyz = s.frustum(k,e)
    w = torch.randn(6,88,16,44).softmax(1)
    valid = f.labels.cell_indices(xyz)[1]
    return x,w,k,e,xyz,valid


@pytest.mark.parametrize('kind',p.KINDS)
def test_causal_zero_and_opposite_intervention(kind):
    x,w,k,e,xyz,valid = data()
    model = p.Priority()
    prior = f.Prior() if kind in ('semantic','flat') else None
    zero = p.changes(model,prior,x,xyz,w,valid,kind)
    assert zero.abs().max()<1.e-7
    torch.nn.init.normal_(model.net[-1].weight,std=.1)
    delta = p.changes(model,prior,x,xyz,w,valid,kind)
    opposite = p.changes(model,prior,x,xyz,w,valid,kind,True)
    assert delta.abs().max()>.001 and not delta[~valid].any()
    assert delta.sum(1).abs().max()<1.e-6 and (w+delta).min()>=-1.e-8
    torch.testing.assert_close(delta,-opposite,rtol=1.e-5,atol=1.e-7)
    if kind=='semantic':
        ray = f.directions(k,e)[0]
        torch.testing.assert_close(ray,((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3),atol=1.e-6,rtol=1.e-5)
        alt = e[0,:,2,3].repeat_interleave(704)[:,None]
        features = p.o.flatten(x)
        z,l = prior.rows(features,ray)
        a = l.sigmoid()
        prob = p.o.flatten(w)
        roles = p.assign(prob,p.o.flatten(valid),a,z)
        expected = p.d.metric(roles,model(features,ray,alt,prob,z.softmax(1),a))
        torch.testing.assert_close(p.o.flatten(delta),expected,atol=1.e-6,rtol=1.e-4)


def test_gradient_at_zero_is_the_projected_true_cost():
    torch.manual_seed(863)
    total = torch.rand(13,20,dtype=torch.float64)
    total[0,:] = 0.
    roles = p.d.split(total,total*torch.rand_like(total))
    cost = torch.randn_like(total)
    target = p.d.unit_priority(cost,total>0.)
    u = torch.full_like(total,.5,requires_grad=True)
    loss,ref = p.precision_cost(roles,u,target,cost)
    torch.testing.assert_close(loss,ref)
    gradient, = torch.autograd.grad(loss,u)
    torch.testing.assert_close(gradient,2.*p.d.metric(roles,cost))
    assert torch.isfinite(gradient).all()
    assert not gradient[0].any()


def test_semantic_feature_control_has_no_access_to_roles():
    model = p.Priority()
    torch.nn.init.normal_(model.net[-1].weight)
    x,w,k,e,xyz,keep = data()
    inputs = [p.o.flatten(x),f.directions(k,e)[0],e[0,:,2,3].repeat_interleave(704)[:,None],p.o.flatten(w)]
    q,a = torch.rand(4224,17),torch.rand(4224,88)
    for kind in ('visual','position','flat'):
        observed = model(*inputs,q,a,kind)
        alternative = model(*inputs,q if kind=='flat' else 1.-q,1.-a,kind)
        torch.testing.assert_close(observed,alternative,rtol=0.,atol=0.)
