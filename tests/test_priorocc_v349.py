import pytest
import torch
from projects.priorocc31 import deploy
from tools import export_priorocc34 as export


def test_cannot_read_changed_or_incomplete(tmp_path):
    path = tmp_path/'empty.pt'
    torch.save({},path)
    with pytest.raises(ValueError,match='Changed'):
        deploy.read(path,'wrong')
    with pytest.raises(ValueError):
        deploy.restore('prior',{})
    with pytest.raises(ValueError):
        deploy.skeleton('unrecognized')


def test_model_families_and_refit():
    for family,expected in [('m1',44744312+156),('native',44779396-64),('prior',44779396)]:
        net = deploy.skeleton(family)
        count = sum(p.numel() for p in net.parameters())+(4 if family!='m1' else 0)
        assert count==expected
        assert not net.training and not any(p.requires_grad for p in net.parameters())
        weights = {k:torch.ones_like(p) for k,p in net.clock.named_parameters()}
        export.select(net,weights)
        assert all((v==1.).all() for v in net.clock.parameters())
        weights['bias'] = torch.full((18,),float('nan'))
        with pytest.raises(ValueError):
            export.select(net,weights)
        if family=='native':
            assert 'body.projection.channel' not in net.additional()
        del net
