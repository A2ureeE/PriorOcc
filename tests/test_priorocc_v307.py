import pytest
import torch
from tools.eval import memory_v307 as memory


def test_support_selects_observed_class_without_a_class_table():
    a,b = torch.eye(18)[[1,2,3]],torch.eye(18)[[2,1,3]]
    hint = torch.eye(17)[[1,1,5]]
    c = memory.reference(a,b,hint,'image')
    assert torch.equal(c,torch.eye(18)[[1,1,3]])
    assert torch.equal(memory.reference(a,b,hint,'reverse'),torch.eye(18)[[2,2,3]])
    torch.testing.assert_close(memory.reference(a,b,hint,'support'),(a+b)*.5)
    assert torch.equal(memory.reference(a,b,hint,'similar'),a)
    with pytest.raises(ValueError):
        memory.reference(a,b,hint,'unknown')


def test_zero_evidence_and_time_reversal():
    torch.manual_seed(14)
    a,b = [torch.randn(31,18).softmax(1) for _ in range(2)]
    q = torch.randn(31,17).softmax(1).sqrt()
    for mode in ('image','support','reverse'):
        torch.testing.assert_close(memory.reference(a,b,q*0.,mode),.5*(a+b))
        forward = memory.reference(a,b,q,mode)
        torch.testing.assert_close(forward,memory.reference(b,a,q,mode))
        assert forward.min()>=0.
        torch.testing.assert_close(forward.sum(1),torch.ones(31))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU replay')
def test_fused_update_with_missing_history_and_moved_column():
    from tools.eval.arrival_v293 import Update
    dev = 'cuda'
    torch.manual_seed(97)
    a,b = [torch.randn(200,200,16,18,device=dev).softmax(-1).half() for _ in range(2)]
    addr = torch.arange(40000,dtype=torch.int32,device=dev).flip(0)
    addr[3::7] = -1
    cue = torch.rand(80000,20,device=dev)
    cue[:,:17] = (cue[:,:17].softmax(1)*.81).sqrt()
    cue = cue.half()
    lookup = torch.full((5,40000),-1,dtype=torch.int32,device=dev)
    cols = torch.arange(0,40000,11,device=dev)
    lookup[0,cols] = torch.arange(len(cols),dtype=torch.int32,device=dev)
    field = torch.randn(len(cols),16,18,device=dev).softmax(-1).half()
    for hist in (None,Update(field,lookup)):
        for mode in memory.MODES:
            out = memory.update(a,b,cue,addr,hist,mode)
            memory.check(out,a,b,cue,addr,hist,mode)
            assert torch.equal(out.reshape(40000,16,18)[addr<0],a.reshape(40000,16,18)[addr<0])
