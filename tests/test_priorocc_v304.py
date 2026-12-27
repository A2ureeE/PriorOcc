import torch
import pytest
from tools.eval import condition_v304 as layer


def probe():
    torch.manual_seed(34)
    ray = torch.tensor([0,0,0,0,2,2,2,3,3,3,3],dtype=torch.long)
    q = torch.randn(len(ray),5,dtype=torch.double).softmax(1)
    w = torch.randn(5,7,dtype=torch.double)
    p = torch.rand(len(ray),7,dtype=torch.double)
    p[7:,:] = 0.
    p[:,0] = 0.
    return ray,q,w,p


def test_small_exact_example_and_analytic_normalization():
    ray,q,w,p = probe()
    update = layer.adjust(ray,p,q,w,4)
    expected = p.clone()
    for i in ray.unique():
        take = ray==i
        part = p[take]*(q[take]@(2.*torch.tanh(.5*w)).exp())
        expected[take] = part*(p[take].sum(0)/part.sum(0).clamp_min(1.e-25))
    torch.testing.assert_close(update+p,expected)
    torch.testing.assert_close(p.new_zeros(4,7).index_add_(0,ray,update),p.new_zeros(4,7))
    assert (p+update).min()>=0 and update.abs().max()>.01


def test_no_spatial_information_recovers_the_reference():
    ray,q,w,p = probe()
    x = q[ray]
    torch.testing.assert_close(layer.adjust(ray,p,x,w,4),torch.zeros_like(p))
    assert layer.adjust(ray,p,q,torch.zeros_like(w),4).count_nonzero()==0
    with pytest.raises(ValueError):
        layer.adjust(ray,p,q[:-1],w,4)


def test_semantic_interaction_has_nonzero_gradient_with_zero_initialization():
    ray,q,w,p = probe()
    a = torch.zeros_like(w,requires_grad=True)
    probe_ = torch.randn_like(p)
    fn = lambda arg:(probe_*layer.adjust(ray,p,q,arg,4)).sum()
    g, = torch.autograd.grad(fn(a),[a])
    assert torch.isfinite(g).all() and g.abs().max()>.001
    torch.testing.assert_close(g.sum(0),torch.zeros(7,dtype=g.dtype),rtol=0.,atol=1.e-12)
    assert torch.autograd.gradcheck(fn,(a,))
