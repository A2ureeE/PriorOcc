import pytest
import torch

from tools.eval import protocol_v160 as policy


def test_allowed_is_orthogonal_projection():
    torch.manual_seed(9)
    x = torch.randn(83,17,dtype=torch.float64)
    y = policy.allowed(x)
    torch.testing.assert_close(policy.allowed(y),y)
    torch.testing.assert_close(y.sum(1),torch.zeros_like(y[:,0]))
    torch.testing.assert_close(((x-y)*y).sum(1),torch.zeros_like(y[:,0]))
    assert y[:,policy.VEHICLE].std(1).max()<1.e-12


def test_within_vehicle_and_unmapped_score_gradients_do_not_change():
    torch.manual_seed(160)
    logits = torch.randn(304,17,dtype=torch.float64,requires_grad=True)
    q = logits.softmax(1)
    teach = torch.rand(17,17,dtype=torch.float64)
    teach[:,3] = teach[:,4] = teach[:,10]
    pixels = torch.randint(17,(304,))
    task = torch.randn_like(q)
    protect = policy.protect(q.detach(),task,pixels,teach)
    g = torch.autograd.grad(q,logits,task,retain_graph=True)[0]
    new = torch.autograd.grad(q,logits,protect)[0]
    active = (new-g).norm(dim=1)>1.e-7
    assert 0<active.sum()<len(q)
    unused = sorted(set(range(17))-set(policy.rays.city.SHARED))
    torch.testing.assert_close(new[:,unused],g[:,unused],atol=1.e-12,rtol=1.e-12)
    torch.testing.assert_close(new[:,4]-new[:,10],g[:,4]-g[:,10],atol=1.e-12,rtol=1.e-12)
    torch.testing.assert_close(new[:,4]-new[:,3],g[:,4]-g[:,3],atol=1.e-12,rtol=1.e-12)
    torch.testing.assert_close(new.norm(dim=1),g.norm(dim=1),atol=1.e-12,rtol=1.e-12)
    # Equal teacher compatibilities alone do not protect vehicle margins.
    old = policy.rays.task_gradient(q.detach(),task,pixels,teach)
    delta = policy.rays.tangent(q.detach(),old)-g
    assert (delta[:,4]-delta[:,10]).abs().max()>1.e-5


def test_no_teacher_no_task_and_underflow_have_safe_fallback():
    q = torch.full((4,17),1./17)
    grad = torch.randn_like(q)
    ids = torch.arange(4)
    teacher = torch.eye(17)[:4]
    torch.testing.assert_close(policy.protect(q,grad,ids,teacher*0),grad)
    torch.testing.assert_close(policy.protect(q,grad*0,ids,teacher),grad*0)
    q[:,3] = 0
    q[:,4] *= 2
    torch.testing.assert_close(policy.protect(q,grad,ids,teacher),grad)
    with pytest.raises(ValueError):
        policy.protect(q,grad[:2],ids,teacher)
