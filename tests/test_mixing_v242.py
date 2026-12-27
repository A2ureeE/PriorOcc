import torch
from tools.eval import mixing_v242 as m, inverse_v237 as prior, reserve_v241 as h


def test_intervals_mass_and_scale_permutation():
    torch.manual_seed(702)
    p = torch.randn(4224,88).softmax(1)
    keep = torch.rand_like(p)>.38
    keep[0,:] = False
    a = torch.rand_like(p)
    z = torch.randn(4224,17)
    z[1,h.o.MOVABLE] = 1.e5
    n,t = m.profile(p,keep,a,z)
    old,_ = prior.coarsen(p,a,z,keep,'matched_flat')
    recovered = m.mix(p*keep,n,t)
    assert (old-recovered).norm()/old.norm()<1.e-4
    for mode in ('roll','camera','permuted'):
        r,s = m.transform(n,t,mode)
        torch.testing.assert_close((r+s).flatten().sort().values,(n+t).flatten().sort().values)
    for mode in m.MODES:
        if mode in ('pixel','fixed','row'):
            r,s = m.from_moments(torch.cat([n.float().T,t.T]),mode)
        else:
            r,s = m.predicted(p,keep,a,z,mode)
        b = m.mix(p*keep,r,s)
        assert not b[~keep].any() and (b>0).sum(1).max()<=16
        torch.testing.assert_close(m.rule.moments(b),m.rule.moments(p*keep),atol=1.e-5,rtol=1.e-5)


def test_history_preserves_totals_and_unseen_support():
    torch.manual_seed(477)
    w = torch.randn(56,88).softmax(1)
    plan = h.o.assign(w,torch.rand_like(w)>.1,torch.rand_like(w),torch.randn(56,17))
    observed = torch.rand_like(w)>.3
    observed[0,:] = False
    signals = h.Evidence(observed,*(torch.rand_like(w) for _ in range(6)))
    for name in h.MODES:
        delta = h.movement(plan,signals,name)
        assert not delta[~observed].any() and not delta[plan.mass==0.].any()
        assert (delta+plan.mass).min()>=-1.e-7
        assert delta.sum(1).abs().max()<1.e-6


def test_previous_frame_address_uses_inverse_transform():
    before = torch.tensor([[0.2,0.2,.4],[2.,0.3,.2],[-60.,1.,0.]])
    a = torch.tensor([[0.,-1.,0.,1.],[1.,0.,0.,-1.],[0.,0.,1.,0.],[0.,0.,0.,1.]])
    current = before@a[:3,:3].T+a[:3,3]
    expected = h.address(before,None)
    actual = h.address(current,a)
    for first,second in zip(expected,actual):
        torch.testing.assert_close(first,second)
