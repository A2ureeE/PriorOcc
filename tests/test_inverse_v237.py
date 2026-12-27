import torch
from tools.eval import inverse_v237 as a


def test_control_arms_keep_support_and_first_moments():
    generator = torch.Generator().manual_seed(578)
    p = torch.randn(704,88,generator=generator).softmax(1)
    s = torch.rand(704,88,generator=generator)
    z = torch.randn(704,17,generator=generator)
    keep = torch.rand(704,88,generator=generator)>.32
    keep[0] = False
    keep[1,1:] = False
    z[2,a.r.o.MOVABLE] = -1.e8
    z[3,a.r.o.MOVABLE] = 1.e8
    plan = a.r.o.assign(p,keep,s,z)
    ref = a.r.coarsen(plan,a.K,'inverse')
    for arm in a.CONTROLS:
        b,slots = a.coarsen(p,s,z,keep,arm)
        assert torch.isfinite(b).all() and b.min()>=0 and (b[~keep]==0).all()
        assert (b>0).sum(1).max()<=16
        torch.testing.assert_close(a.r.moments(b),a.r.moments(plan.mass),rtol=2.e-6,atol=1.e-5)
        if arm.startswith('matched_'):
            assert torch.equal(slots,ref.slots)
        if arm=='matched_full':
            torch.testing.assert_close(b,ref.mass,rtol=0.,atol=0.)
        if arm.startswith('plain'):
            out,_ = a.coarsen(p,None,None,keep,arm)
            torch.testing.assert_close(b,out,rtol=0.,atol=0.)


def test_inverse_gives_minority_more_atoms_under_equal_spread():
    p = torch.full((1,88),1./88)
    z = torch.zeros(1,17)
    z[:,a.r.o.MOVABLE] = -5.
    s = torch.full_like(p,.5)
    keep = torch.ones_like(p,dtype=torch.bool)
    b,slots = a.coarsen(p,s,z,keep,'matched_full')
    assert int(slots[0,0])>4
    torch.testing.assert_close(b.sum(),p.sum())
