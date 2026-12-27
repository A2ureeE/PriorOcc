import pytest
import torch
from tools.eval import confirm_v311 as m


def test_conditional_projection_selects_correct_endpoint_and_partial_coverage():
    torch.manual_seed(311)
    a,b = torch.randn(2,15,17,dtype=torch.float64).softmax(-1)
    g = torch.rand(15,1,dtype=a.dtype)
    alpha = torch.rand_like(g)
    for w in (torch.zeros_like(g),torch.ones_like(g),alpha):
        q = ((1.-w)*a+w*b)*g
        torch.testing.assert_close(m.amount(a,b,q),w*g)
    assert not m.amount(a,a,a).count_nonzero()
    assert not m.amount(a,b,a*0.).count_nonzero()
    gap = torch.full_like(g,.35)
    adjusted = m.amount(a,b,b*g,gap)
    assert (adjusted<g).all()
    d = (a-b).square().sum(-1,keepdim=True)
    torch.testing.assert_close(adjusted,g*d/(d+gap.square()))


def test_binary_score_and_distribution_are_separate_quantities():
    torch.manual_seed(5)
    u,v = torch.randn(2,40,18).softmax(-1)
    for maximum in (False,True):
        x = m.replace(u,v,maximum)
        cond = lambda p:p[:,:17]/p[:,:17].sum(-1,keepdim=True)
        score = lambda p:(p[:,:17].amax(-1) if maximum else p[:,:17].sum(-1))/p[:,17]
        torch.testing.assert_close(x.sum(-1),torch.ones(40))
        torch.testing.assert_close(cond(x),cond(u))
        torch.testing.assert_close(score(x),score(v))
    empty = torch.zeros_like(u)
    empty[:,-1] = 1.
    torch.testing.assert_close(m.replace(empty,v,True),v)
    torch.testing.assert_close(m.replace(v,empty,False),empty)


def test_missing_observation_is_neutral():
    a,b = torch.randn(2,15,18).softmax(-1)
    q = a[:,:17]*0.
    for name in m.CASES[4:]:
        torch.testing.assert_close(m.reference(a,b,q,name),a)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA kernel')
def test_gpu_projection_matches_formula_for_extreme_and_close_inputs():
    a,b = (torch.randn(2,200,200,16,18,device='cuda')*5.).softmax(-1).half()
    b[0] = a[0]
    b[1] = torch.lerp(a[1],b[1],.001)
    a[2] = 0.
    a[2,:,:,-1] = 1.
    q = torch.randn(80000,20,device='cuda').softmax(-1).sqrt().half()
    for name in m.CASES:
        m.blend(a,b,q,name,True)
