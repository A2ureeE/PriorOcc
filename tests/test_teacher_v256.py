from types import SimpleNamespace
import numpy as np
import pytest
import torch
from tools.eval import folds_v255 as logs, teacher_v253 as teacher, warm_v256 as warm


def test_endpoint_crop_and_class_order():
    # A soft color gradient on the original vertical coordinate. Only the
    # full area includes the top of the camera image.
    p = torch.zeros((6,19,900,4))+1.e-10
    u = torch.linspace(.001,.999,900).view(1,-1,1)
    p[:,0] = u
    p[:,1] = 1.-u
    scaled = teacher.sample(p.log(),'endpoint').view(6,16,44,19)
    expected = .001+.998*(torch.linspace(0,255,16)+140.)/.44/899.
    torch.testing.assert_close(scaled[0,:,17,0],expected,atol=2.e-6,rtol=1.e-6)
    stretched = teacher.sample(p.log(),'stretch')
    assert stretched[0,0]<.04 and scaled[0,0,0,0]>.35
    assert teacher.city.TABLE[10]==teacher.city.TABLE[16]==255
    fake = torch.eye(19)
    mapped = warm.city.mapped(fake)
    torch.testing.assert_close(mapped.sum(1),torch.ones(19))
    assert mapped[10,17]==mapped[16,17]==mapped[11,7]==mapped[12,7]==1


def test_supported_teacher_only_moves_mass_between_existing_labels():
    q = torch.zeros(4,17)
    q[:,4],q[:,7] = .25,.75
    ext = torch.zeros_like(q)
    ext[0,11] = 1
    ext[1,4] = .8
    ext[1,11] = .2
    ext[2,7] = 1
    first = torch.tensor([7,4,-1,4])
    revised = warm.revise(q,ext,'supported',first)
    assert not revised[q==0].count_nonzero()
    torch.testing.assert_close(revised.sum(1),q.sum(1))
    torch.testing.assert_close(revised[:,4],torch.tensor([.25,.55,.125,.25]))
    torch.testing.assert_close(warm.revise(q,ext,'nearest',first)[2],q[2])
    assert warm.revise(q,ext,'direct',first)[0,11]==.5
    for mode in warm.MODES:
        with pytest.raises(ValueError):
            warm.revise(q,ext[:2],mode,first)


def test_same_class_gradient_as_explicit_distribution_and_same_order_gradient():
    g = torch.Generator().manual_seed(82)
    z = torch.randn(13,17,generator=g,requires_grad=True)
    a = torch.randn(13,88,generator=g,requires_grad=True)
    teacher = torch.randn(13,18,generator=g).softmax(-1)[:,:17]
    first = torch.randint(-1,17,(13,),generator=g)
    y = torch.randint(0,17,(13,88),generator=g)
    p = torch.randn(13,88,generator=g).softmax(-1)
    q,_ = warm.f.labels.marginals(y,p)
    original = torch.autograd.grad(warm.f.objective(z,a,y,p),a)[0]
    for mode in warm.MODES:
        loss = warm.loss(z,a,y,p,teacher,mode,first)
        dz,da = torch.autograd.grad(loss,(z,a))
        torch.testing.assert_close(da,original)
        new = warm.revise(q,teacher,mode,first)
        torch.testing.assert_close(dz,(z.softmax(-1)-new)/len(q))


def test_no_adjacent_frames_leak_through_fold_choice():
    split = np.repeat(np.arange(4),[41,41,39,121])
    data = SimpleNamespace(name='train',ids=list(range(242)),anchors={3,46,90,135},scenes=split.tolist())
    fit,held = logs.split(data,split,1)
    assert len(fit)==201 and len(held)==41
    split[50] = 2
    with pytest.raises(ValueError):
        logs.split(data,split,1)
