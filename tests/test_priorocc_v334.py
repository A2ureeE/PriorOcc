import numpy as np
import torch
from projects.priorocc31 import assignment as a


def test_shared_semantic_logit_and_its_gradient_cancel():
    torch.manual_seed(8)
    z = torch.randn(2,12,2,18,requires_grad=True)
    common = torch.randn(2,12,1,18,requires_grad=True)
    ids = torch.arange(24).view(1,12,2).expand(2,-1,-1)
    labels = torch.tensor([7,17]).expand_as(ids)
    x,y = a.scores(z,ids,labels)
    u,v = a.scores(z+common,ids,labels)
    torch.testing.assert_close(x+y,u+v)
    ratio = a.conditional(u,v,'local',None)
    ratio.sum().backward()
    torch.testing.assert_close(z.grad.sum(2),torch.zeros_like(z.grad.sum(2)))
    torch.testing.assert_close(common.grad,torch.zeros_like(common.grad))
    assert z.grad.abs().sum()>0.


def test_swapping_reuses_labels_but_breaks_sibling_match():
    ids = np.arange(a.sampling.NATIVE)
    y = np.where(ids%2,17,7)
    idx,c,other,keep = a.pairs(y,ids<2000,30)
    assert keep.sum()==1000 and torch.equal(c,c[other])
    first = a.camera.compact(idx[:,0])
    second = a.camera.compact(idx[:,1])
    assert (first==second).all()
    assert (first[keep]!=second[other][keep]).float().mean()>.95


def test_displacement_does_not_shift_ray_direction_or_camera_number():
    x = torch.randn(4224,259)
    y, = a.shifted(None,(x,))
    torch.testing.assert_close(x[:,256:],y[:,256:])
    torch.testing.assert_close(x[:22,:256],y[22:44,:256])
    z, = a.shifted(None,(y,))
    torch.testing.assert_close(x,z)
