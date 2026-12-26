import pytest
import torch

from tools.eval import ray_teacher_v148 as rt


def test_categories_ignore_unmapped_and_group_different_cars():
    p = torch.zeros(6,19,32,88)
    p[0,13],p[1,14],p[2,15],p[3,12],p[4,10],p[5,6] = 1.,1.,1.,1.,1.,1.
    t = rt.categories(p)
    assert (t[:3,(3,4,10)]==1).all() and (t[3,7]==1).all()
    assert (t[4:]==0).all() and (t[:,(5,8,9,12)]==0).all()


@pytest.mark.parametrize('shared',[False,True])
def test_teacher_rotates_existing_gradient_with_zero_change_to_logits_and_norm(shared):
    torch.manual_seed(148)
    z = torch.randn(39,17,dtype=torch.float64,requires_grad=True)
    probs = z.softmax(-1)
    pixel = torch.randint(9,(39,))
    teacher = torch.rand(9,17,dtype=z.dtype)
    grad = torch.randn_like(z)
    hook = rt.task_gradient(probs.detach(),grad,pixel,teacher,shared)
    new = torch.autograd.grad(probs,z,hook,retain_graph=True)[0]
    g = torch.autograd.grad(probs,z,grad,retain_graph=True)[0]
    valid = torch.zeros(17,dtype=z.dtype)
    valid[rt.city.SHARED] = 1.
    q = probs.detach()
    field = teacher[pixel]*valid
    avg = (q*field).sum(-1,keepdim=True)/(q*valid).sum(-1,keepdim=True)
    d = q*valid*(avg-field)
    unit = pixel if shared else torch.arange(len(pixel))
    changed = 0
    for j in unit.unique():
        s = unit==j
        torch.testing.assert_close(g[s].norm(),new[s].norm(),rtol=1.e-9,atol=1.e-12)
        dot = (g[s]*d[s]).sum()
        new_dot = (new[s]*d[s]).sum()
        if dot<=0:
            torch.testing.assert_close(new[s],g[s])
        else:
            assert new_dot>=dot-1.e-10
            changed += int(new_dot>dot)
    assert changed>0


def test_no_teacher_no_gradient_change_and_no_effect_at_deployment():
    z = torch.randn(11,17,requires_grad=True)
    p = z.softmax(1)
    pixel = torch.arange(11)
    e = rt.Feedback(torch.zeros(6,17,16,44),'local')
    assert e(p,None,pixel,4224,None,None) is p and e.live==11
    grad = torch.randn_like(z)
    (p*grad).sum().backward()
    torch.testing.assert_close(z.grad,rt.tangent(p.detach(),grad))
    e = rt.Feedback(torch.rand(6,17,16,44),'shift')
    assert torch.equal(e(p.detach(),None,pixel,4224,None,None),p) and not e.live
    assert torch.isfinite(rt.task_gradient(p.detach(),torch.zeros_like(z),pixel,e.targets)).all()


def test_shift_does_not_mix_cameras_rows_or_windows():
    raw = torch.randn(12,17,16,44)
    flat = rt.support(raw,'shift')
    view = flat.view(12,16,44,17).permute(0,3,1,2)
    torch.testing.assert_close(view.roll(22,3),raw)
