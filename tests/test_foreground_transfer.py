import pytest
import torch

from tools.eval import foreground_transfer as ft
from tools.eval import city_supervision as cs


def fixture():
    # One certain person with a missed teacher, one successful foreground,
    # one credible background, and one sky abstention.
    x = torch.zeros(6,17,1,4,requires_grad=True)
    q = torch.zeros(6,19,1,4)
    q[:,0,0,0] = q[:,0,0,2] = q[:,11,0,1] = q[:,10,0,3] = 1.
    q[1] = q[1].flip(-1)
    s = torch.zeros_like(x)
    s[0,7,0,0] = .25
    s[0,11,0,0] = .75
    s[0,4,0,1] = 1.
    return x,q,s


def test_guard_blocks_only_negative_votes_on_visible_foreground():
    x,q,s = fixture()
    baseline, = torch.autograd.grad(cs.binary_loss(x,q),x)
    guard, = torch.autograd.grad(ft.loss(x,q,s,'guard'),x)
    expected = baseline.clone()
    expected[0,:,0,0] = 0
    assert baseline[0,7,0,0]>0 and guard[0,4,0,1]<0
    torch.testing.assert_close(guard,expected)
    assert not guard[0,:,0,3].any()


@pytest.mark.parametrize('mode',['balance','both','shift'])
def test_redistribution_conserves_per_view_and_is_bounded(mode):
    x,q,s = fixture()
    q0 = q.roll(1,0) if mode=='shift' else q
    old, = torch.autograd.grad(cs.binary_loss(x,q0),x)
    new, = torch.autograd.grad(ft.loss(x,q,s,mode),x)
    assert new.norm()>0 and (new.abs()<=old.abs()+1.e-7).all()
    assert (old*new>=0).all()
    torch.testing.assert_close(new.sum((2,3)),torch.zeros_like(new[:,:,0,0]),atol=1e-7,rtol=0)
    assert torch.equal(new[:,7],new[:,4])
    if mode=='both':
        assert not new[0,:,0,0].any()
    if mode=='balance':
        assert new[0,7,0,0]>0


def test_no_teacher_or_no_foreground_signal_preserves_class_supervision():
    x,q,s = fixture()
    for value in (0.,1.):
        q.zero_()
        q[:,0] = value
        v = ft.loss(x,q,s,'both')
        assert v==0 and not torch.autograd.grad(v,x)[0].any()
    with pytest.raises(ValueError):
        ft.loss(x,q,s,'bad')


def test_real_registration_no_teacher_needed_at_test():
    from tools.eval import eval_real_nuscenes_v7 as b, run_v95
    torch.manual_seed(37)
    init = (torch.randn(152,256,1,1),torch.zeros(152))
    plain = b.RealV7BenchModel('Real_v106_plain',*init).eval()
    assert tuple(run_v95.GROUPS['v109'])==b.TRANSFER_STUDENTS
    for variant in b.TRANSFER_STUDENTS:
        candidate = b.RealV7BenchModel(variant,*init).eval()
        candidate.load_state_dict(plain.state_dict(),strict=True)
        assert not candidate.requires_prior and candidate.net.split_route=='both'
        assert variant in b.PAIR_VARIANTS and variant in b.JOINT_VARIANTS
