import pytest
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, Bottleneck
from projects.priorocc31 import inference


def test_merged_normalization_matches_all_residual_and_shortcut_paths():
    torch.manual_seed(341)
    model = nn.Sequential(nn.Conv2d(3,4,3,padding=1),nn.BatchNorm2d(4),nn.ReLU(),
                          BasicBlock(4,4),Bottleneck(4,2,downsample=nn.Sequential(
                              nn.Conv2d(4,8,1,bias=False),nn.BatchNorm2d(8)))).eval()
    for layer in model.modules():
        if isinstance(layer,nn.BatchNorm2d):
            layer.running_mean.normal_()
            layer.running_var.uniform_(.5,1.5)
    with torch.inference_mode():
        x = torch.randn((5,3,31,19))
        original = model(x)
        assert inference.fold(model)==7
        torch.testing.assert_close(model(x),original,atol=5.e-6,rtol=5.e-6)
    with pytest.raises(ValueError):
        inference.fold(model)


def test_unsafe_training_and_preconverted_inputs_are_rejected():
    model = nn.Sequential(nn.Conv2d(1,1,1),nn.BatchNorm2d(1))
    with pytest.raises(ValueError):
        inference.fold(model)
    model.eval().half()
    with pytest.raises(ValueError):
        inference.fold(model)
    with pytest.raises(ValueError):
        inference.Capture(model)(torch.ones(1,1,1,1))
