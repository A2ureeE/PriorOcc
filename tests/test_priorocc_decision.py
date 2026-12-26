import pytest
import torch

from tools.eval import fit_prior_decisions as d
from tools.eval import bench_priorocc_window as w


def test_decision_distribution_matches_routed_map_including_ties_and_missing_votes():
    torch.manual_seed(312)
    a,b = torch.rand(2,200,18)
    a[0].fill_(1.)
    b[0,9] = 10.
    a[1,17] = 20.
    b[2,:17] = 0.
    a[2,7] = 2.
    a[3].zero_()
    a[3,17] = 1.
    a,b = (t/t.sum(-1,keepdim=True) for t in (a,b))
    truth = b[:,:17].argmax(-1).masked_fill(a.argmax(-1)==17,17)
    p = d.decision_distribution(a,b)
    assert torch.equal(p.argmax(-1),truth)
    torch.testing.assert_close(p.sum(-1),torch.ones_like(p[:,0]))
    assert p[0].argmax()==9 and p[2].argmax()==0
    b[:,17] += 100.
    torch.testing.assert_close(p,d.decision_distribution(a,b/b.sum(-1,keepdim=True)))
    with pytest.raises(ValueError):
        d.decision_distribution(a,b[:,:17])


def test_fit_geometry_lock_and_route_export():
    torch.manual_seed(65)
    fitted = d.heads()
    votes = torch.rand(50,6,18)
    y = torch.randint(18,(50,))
    opt = torch.optim.Adam([p for h in fitted.values() for p in h.parameters()],lr=.03)
    d.fp.tr.objective(fitted['locked'](votes,2),y).backward()
    assert all(p.grad is None for p in fitted['dual'].parameters())
    opt.zero_grad(set_to_none=True)
    sum(d.fp.tr.objective(h(votes,2),y) for h in fitted.values()).backward()
    assert all(torch.isfinite(p.grad).all() for h in fitted.values() for p in h.parameters())
    opt.step()
    routes = d.records(fitted)
    assert routes['independent']['occupancy']==routes['locked']['occupancy']
    for method in ('locked','joint'):
        h = d.fp.PathHead.restore('fixed_flux',routes[method])
        assert torch.equal(h.decide(votes,2),fitted[method](votes,2).argmax(-1))


@pytest.mark.parametrize('mode',['independent','locked','joint'])
def test_window_objective_differentiable_and_matches_reference(mode):
    torch.manual_seed(123)
    head = d.fp.PathHead('flux')
    head.occupancy = d.fp.PathHead('dual')
    votes = torch.rand(5,24,4,18,requires_grad=True)
    targets = torch.randint(18,(2,5,12))
    loss = w.temporal_loss(head,votes,targets,objective=mode)
    if mode=='independent':
        baseline = torch.stack([d.fp.tr.objective(h(torch.cat((x,x[:,:2]),1),k),
                                                   targets[:,k].flatten())
                                for k,x in enumerate(votes) for h in (head,head.occupancy)]).mean()
        torch.testing.assert_close(loss,baseline)
    loss.backward()
    for p in [votes,*head.parameters()]:
        assert torch.isfinite(p.grad).all()
    with pytest.raises(ValueError):
        w.temporal_loss(head.occupancy,votes,targets,objective='joint')
