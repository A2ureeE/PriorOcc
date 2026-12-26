import numpy as np
import pytest
import torch
from torchvision.models.resnet import Bottleneck

from tools.eval import prepare_prior_scales as prepare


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
