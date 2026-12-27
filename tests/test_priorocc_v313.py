import pytest
import torch
from tools.eval import retain_v313 as keep
from tools.eval.arrival_v293 import Update


def test_previous_class_cannot_extend_nonempty_mass():
    torch.manual_seed(313)
    a,b = torch.randn(2,25,18).softmax(-1)
    a[1] = 0.
    a[1,-1] = 1.
    b[2] = a[1]
    q = torch.randn(25,17).softmax(-1).sqrt()
    for mode in keep.MODES:
        out = keep.reference(a,b,q,mode)
        torch.testing.assert_close(out[:,-1],a[:,-1])
        torch.testing.assert_close(out[:,:17].sum(1),a[:,:17].sum(1))
        torch.testing.assert_close(out[1:3],a[1:3])
        assert torch.isfinite(out).all() and out.min()>=0.


def test_image_falls_back_to_intersection_when_missing_or_confirming():
    torch.manual_seed(314)
    a,b = torch.randn(2,51,18).softmax(-1)
    q = (a[:,:17]/a[:,:17].sum(-1,keepdim=True)).sqrt()
    ref = keep.reference(a,b,q,'root')
    for strength in (0.,.3,1.):
        out = keep.reference(a,b,q*strength,'image')
        torch.testing.assert_close(out,ref)
    assert (keep.reference(a,b,q.roll(8,-1),'image')-ref).abs().max()>.001


def test_arithmetic_motion_and_absent_class():
    a,b = torch.randn(2,10,18).softmax(-1)
    a[:,2] = 0.
    a = a/a.sum(-1,keepdim=True)
    q = torch.zeros_like(a[:,:17])
    h = keep.reference(a,b,q,'mass')
    target = (a+b)[:,:17]
    torch.testing.assert_close(h[:,:17],target/target.sum(-1,keepdim=True)*(1.-a[:,17:]))
    assert not keep.reference(a,b,q,'root')[:,2].count_nonzero()


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA needed')
def test_recurrence_matches_reference_with_and_without_motion():
    a,b = (torch.randn(2,200,200,16,18,device='cuda')*4.).softmax(-1).half()
    a[1] = 0.
    a[1,:,:,-1] = 1.
    q = torch.rand(80000,20,device='cuda').softmax(-1).sqrt().half()
    addr = torch.randint(0,40000,(40000,),device='cuda',dtype=torch.int32)
    addr[::5] = -1
    keys = torch.randint(-1,4,(5,40000),device='cuda',dtype=torch.int32)
    transport = Update(torch.randn(4,16,18,device='cuda').softmax(-1).half(),keys)
    for move in (None,transport):
        for mode in keep.MODES:
            z = keep.update(a,b,q,addr,move,mode)
            keep.check(z,a,b,q,addr,move,mode)
