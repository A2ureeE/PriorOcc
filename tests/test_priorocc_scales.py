import numpy as np
import pytest
import torch
from torchvision.models.resnet import Bottleneck

from tools.eval import prepare_prior_scales as prepare

b = prepare.b
sc = b.subcell


def test_stride8_teacher_keeps_subpixel_locations_without_inventing_labels():
    y = np.full((256,704),255,np.uint8)
    y[:8,:8] = 7
    y[8:16,8:16] = 4
    c = torch.from_numpy(prepare.counts(y))
    assert c.shape==(17,32,88) and c[7,0,0]==64 and c[4,1,1]==64 and c.sum()==128
    target = torch.zeros(6,17,16,44)
    target[:,[4,7],0,0] = .5
    prepare.verify_counts(c.expand(6,-1,-1,-1),target)
    y[-1,-1] = 19
    with pytest.raises(ValueError):
        prepare.counts(y)


def test_bottleneck_readout_preserves_forward_and_gradients():
    torch.manual_seed(2)
    stage = torch.nn.Sequential(
        Bottleneck(8,4,stride=2,downsample=torch.nn.Conv2d(8,16,1,2)),
        Bottleneck(16,4)).eval()
    x = torch.randn(2,8,10,12,requires_grad=True)
    base = stage(x)
    y,tap = prepare.images.source.FrozenFlashOccBackbone._tapped(stage,x)
    torch.testing.assert_close(y,base,rtol=0,atol=0)
    assert tap.shape==(2,4,10,12)
    grad, = torch.autograd.grad(y.sum(),x,retain_graph=True)
    ref, = torch.autograd.grad(base.sum(),x)
    torch.testing.assert_close(grad,ref,rtol=0,atol=0)
    (y.mean()+tap.square().mean()).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum()>0


def test_ray_factors_preserve_signed_joint_and_gradients():
    # The order must match surface.quadrant_hits: top-left, bottom-left,
    # top-right, bottom-right. Verify with a non-square input.
    x = torch.arange(24).view(1,1,4,6)
    assert sc.quadrants(x)[0,:,0,0,1].tolist()==[2,8,3,9]
    torch.manual_seed(13)
    c = torch.randn(2,4,17,2,3,requires_grad=True)
    r = torch.randn(2,4,5,2,3,requires_grad=True)
    u,v = sc.factors(c,r)
    out = torch.einsum('ndhwr,nhwrc->ndhwc',u.view(2,5,2,3,3),v.view(2,2,3,3,17))
    expected = torch.einsum('nqdhw,nqchw->ndhwc',r.softmax(1)-.25,c)
    torch.testing.assert_close(out,expected,rtol=2.e-5,atol=3.e-7)
    grad = torch.autograd.grad(out.square().mean(),(c,r))
    ref = torch.autograd.grad(expected.square().mean(),(c,r))
    for a,d in zip(grad,ref):
        torch.testing.assert_close(a,d)
    assert sc.factors(c,r*0)[0].count_nonzero()==0
    assert sc.factors(c[:,0:1].expand_as(c),r)[1].count_nonzero()==0


def test_scale_integrity_and_no_cross_sample_camera_permutation():
    import hashlib
    x = torch.arange(24).view(12,2)
    assert sc.shift_views(x,2)[:,0].tolist()==[10,0,2,4,6,8,22,12,14,16,18,20]
    expected = hashlib.sha256(memoryview(x.to(torch.int16).numpy())).hexdigest()
    package = dict(scales=x.to(torch.int16),scale_sha256=expected)
    b.verify_scales(package)
    with pytest.raises(ValueError):
        b.verify_scales(dict(scales=x.flip(0).to(torch.int16),scale_sha256=expected))


def test_depth_component_recombination_and_constant_class_intercept():
    torch.manual_seed(42)
    p = torch.rand(2,9,3,4).softmax(1)
    u = torch.randn(p.numel(),3)
    mean,centered = (sc.depth_component(u,p,key) for key in ('mean_match','centered_match'))
    torch.testing.assert_close(mean+centered,u)
    avg = (centered.reshape(*p.shape,3)*p[...,None]).sum(1)
    torch.testing.assert_close(avg,torch.zeros_like(avg),atol=5.e-7,rtol=0)
    y = mean.reshape(*p.shape,3)
    torch.testing.assert_close(y,y[:,:1].expand_as(y))
    torch.testing.assert_close(sc.depth_component(mean,p,'centered_match'),torch.zeros_like(mean),
                               atol=5.e-7,rtol=0)


def test_quadrant_pairing_changes_without_changing_the_average_class_map():
    c = torch.zeros(1,4,17,1,1)
    c[:,0,7] = c[:,3,11] = 4.
    r = torch.zeros(1,4,2,1,1)
    r[:,0,0] = r[:,3,1] = 4.
    u,v = sc.factors(c,r)
    _,back = sc.factors(c.flip(1),r)
    joint = u @ v[0]
    crossed = u @ back[0]
    assert joint.argmax(1).tolist()==[7,11]
    assert crossed.argmax(1).tolist()==[11,7]
    torch.testing.assert_close(c.softmax(2).mean(1),c.flip(1).softmax(2).mean(1))


def test_prior_targets_ignore_incompatible_teacher_and_invalid_rays():
    c = torch.randn(1,4,17,1,1,requires_grad=True)
    r = torch.randn(1,4,5,1,1,requires_grad=True)
    d = torch.arange(4).view(4,1)
    y = torch.full_like(d,7)
    teacher = torch.zeros(1,17,2,2,dtype=torch.uint8)
    teacher[:,11] = 64
    plain = sc.supervision(c,r,(d,y))
    teach = sc.supervision(c,r,(d,y),teacher)
    torch.testing.assert_close(plain,teach)
    empty = sc.supervision(c,r,(d,y*0-1))
    assert sum(empty)==0
    full = sc.supervision(c,r,(d,y*0-1),teacher)
    assert full[0]>0 and full[1]==0
    sum(plain).backward()
    assert all(torch.isfinite(t.grad).all() and t.grad.abs().sum()>0 for t in (c,r))


@pytest.mark.parametrize('name',b.SCALE_STUDENTS)
def test_real_lift_and_aux_receive_finite_gradients(monkeypatch,name):
    monkeypatch.setattr(b,'GRID_CFG',dict(x=(-4.,4.,1.),y=(-4.,4.,1.),z=(-1.,5.4,.4)))
    torch.manual_seed(116)
    top = torch.randn(6,256,3,4)
    features = (top,torch.randn(6,256,6,8),torch.randn(6,512,3,4))
    init = torch.randn(152,256,1,1)*.02,torch.zeros(152)
    xyz = torch.rand(6,88,3,4,3)*3
    torch.manual_seed(4)
    model = b.RealV7BenchModel(name,*init)
    torch.manual_seed(4)
    control = b.RealV7BenchModel('Real_v90_early',*init)
    model.eval()
    model.subcell_probe = 'sem_off'
    assert not model.requires_prior
    with torch.no_grad():
        torch.testing.assert_close(model(features,xyz),control.eval()(top,xyz),rtol=0,atol=0)
    model.subcell_probe = 'clean'
    model.train()
    out,_,aux,_ = model.forward_frame(features,None,xyz,return_aux=True)
    assert aux['joint'][2].size(1)==(2 if name.endswith('pooled') else 5)
    d = torch.randint(88,(4,72))
    y = torch.randint(17,(4,72))
    ce,assignment = sc.supervision(*aux['subcell'],(d,y))
    out.square().mean().backward(retain_graph=True)
    assert model.subcell.labels.weight.grad.abs().sum()>0
    if name.endswith('pooled'):
        assert model.subcell.depth.weight.grad is None
    else:
        assert model.subcell.depth.weight.grad.abs().sum()>0
    (ce+assignment).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.subcell.parameters())
