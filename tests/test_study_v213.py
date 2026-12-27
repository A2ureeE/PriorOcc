import torch
import pytest
from tools.eval import compare_v223 as c


def head():
    h = c.t.fp.PathHead('flux')
    h.occupancy = c.t.fp.PathHead('dual')
    with torch.no_grad():
        for v in h.parameters():
            v.fill_(.5)
    return h


@pytest.mark.parametrize('name',c.ablate.CONTROLS)
def test_interventions_do_not_mutate_frozen_heads(name):
    old = head()
    new = c.ablate.variant(old,name)
    for p in old.parameters():
        assert (p==.5).all()
    for k,p in new.named_parameters():
        expected = .5
        if name=='no_bias' and k in ('bias','occupancy.bias'):
            expected = 0.
        if name=='semantic_bias_only' and k=='occupancy.bias':
            expected = 0.
        if name=='occupied_bias_only' and k=='bias':
            expected = 0.
        if name=='no_change' and k in ('agreement','direction'):
            expected = 0.
        if name=='no_direction' and k=='direction':
            expected = 0.
        if name=='opposite' and k=='direction':
            expected = -.5
        assert (p==expected).all()


def test_calibration_splits_class_and_free():
    h = head()
    p = torch.zeros(3,18)
    p[:,4] = .8
    p[:,1] = .1
    p[:,17] = torch.tensor([0.,.01,.1])
    with torch.no_grad():
        h.bias[1] += 3.
        h.occupancy.bias[17] += 3.
    assert c.ablate.calibrated(p,h).tolist()==[1,1,17]
    assert c.ablate.calibrated(p,c.ablate.variant(h,'no_bias')).tolist()==[4,4,4]
    assert c.ablate.calibrated(p,c.ablate.variant(h,'occupied_bias_only')).tolist()==[4,4,17]


def test_geometry_front_batched_interfaces():
    from types import SimpleNamespace
    m = SimpleNamespace(depth=torch.nn.Conv2d(256,152,1),spatial=lambda x:x)
    g = torch.Generator().manual_seed(30)
    x = torch.randn(6,256,16,44,generator=g)
    k = torch.tensor([[1000.,0.,795.],[0.,995.,463.],[0.,0.,1.]]).expand(1,6,3,3)
    e = torch.eye(4).expand(1,6,4,4)
    w = torch.zeros(257)
    with torch.no_grad():
        native = c.Spatial(m,'native',w)(x,k,e)
        torch.testing.assert_close(native,c.t.space.lift(m,x,k,e)[0])
        torch.testing.assert_close(c.Spatial(m,'other',w)(x,k,e),native)
        w[-1] = 1.
        torch.testing.assert_close(c.Spatial(m,'trim_ground',w)(x,k,e),c.Spatial(m,'top2',w)(x,k,e))
        torch.testing.assert_close(c.Spatial(m,'drop',w)(x,k,e),c.Spatial(m,'other',w)(x,k,e))
