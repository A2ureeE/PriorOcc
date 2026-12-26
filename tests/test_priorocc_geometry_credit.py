import pytest
import torch
from tools.eval import eval_real_nuscenes_v7 as b


@pytest.mark.parametrize('mode',b.GEOMETRY_STUDENTS)
def test_direct_gradient_only_trains_free_and_matches_explicit_overlap(mode):
    torch.manual_seed(61)
    x = torch.cat([torch.randn(23,17).log_softmax(1),torch.randn(23,1)],1).requires_grad_()
    y = torch.tensor([1,2,4,4,7,11,13,7,9]+[17]*13+[255])
    loss = b.geometry_log_iou(x,y,mode)
    valid = y!=255
    target = y[valid]
    p = x[valid,:17].detach().exp()
    gate = (p.max(1).values.log()-x[valid,17]).sigmoid()
    if mode=='Real_v95_binary':
        pred = gate[:,None]
        cls = (target!=17)[:,None].float()
    else:
        pred = gate[:,None]*p
        cls = torch.nn.functional.one_hot(target,18)[:,:17].float()
    active = cls.sum(0)>0
    tp = (pred*cls).sum(0)[active]
    union = (pred+cls-pred*cls).sum(0)[active]
    ref = -(tp/union).log().mean()
    torch.testing.assert_close(loss,ref)
    g,oracle = (torch.autograd.grad(v,x)[0] for v in (loss,ref))
    torch.testing.assert_close(g,oracle)
    assert not g[:,:17].any() and not g[-1].any()
    assert (g[y==17,17]<0).all() and g[y!=17,17].sum()>0


@pytest.mark.parametrize('mode',b.GEOMETRY_STUDENTS)
def test_empty_scene_and_all_ignored_do_not_invent_supervision(mode):
    for label in (17,255):
        x = torch.zeros(4,18,requires_grad=True)
        loss = b.geometry_log_iou(x,torch.full((4,),label),mode)
        loss.backward()
        assert loss.item()==0 and not x.grad.any()


def test_exact_class_predictions_agree_for_a_single_class():
    x = torch.full((4,18),-100.)
    x[:,4] = 0.
    x[:,17] = torch.tensor([-2.,-1.,0.,1.])
    y = torch.tensor([4,4,17,17])
    torch.testing.assert_close(*(b.geometry_log_iou(x,y,m) for m in b.GEOMETRY_STUDENTS))
