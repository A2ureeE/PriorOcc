import torch
from projects.priorocc31 import camera
from tools.eval import cross_v344 as study


def test_matched_control_cannot_access_a_segmentation_or_movement_network():
    model = study.Baseline().initialize(study.experiment.model.Network(False),'blind')
    assert set(model._modules)=={'body'} and isinstance(model.body,camera.Camera)
    assert not hasattr(model.body,'projection')
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==19820192
    assert all(name.startswith('body.') for name,_ in model.named_parameters())


def test_matched_control_reuses_the_identical_visible_dataset():
    assert study.Baseline.clips is study.trial.Study.clips
