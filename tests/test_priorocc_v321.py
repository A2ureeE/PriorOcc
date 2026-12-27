import torch
import pytest
from projects.priorocc31 import model
from tools.eval import path_kernel, forecast_paths, credit_v297


def test_compact_parameters():
    net = model.Network()
    assert sum(p.numel() for p in net.additional().values()) == 35084
    assert sum(p.numel() for p in net.parameters()) == 44779392
    assert not net.motion.requires_grad
    with pytest.raises(ValueError):
        net.load_bundle(None,None,42)


def test_dense_and_sparse_decision_formulas():
    torch.manual_seed(321)
    compact = model.Time()
    old = forecast_paths.PathHead('flux')
    old.occupancy = forecast_paths.PathHead('dual')
    with torch.no_grad():
        for k,p in compact.named_parameters():
            p.normal_()
            dict(old.named_parameters())[k].copy_(p)
    expected = path_kernel.prepare(old)
    torch.testing.assert_close(compact.tables(), expected, atol=0., rtol=0.)
    steps = torch.randint(5, (512,), dtype=torch.long)
    data = torch.rand(512,4,18)
    data[0::3,0] = 0.
    data[1::3,1] = 0.
    data.requires_grad_()
    a, b = compact(data, steps)
    torch.testing.assert_close((a, b), credit_v297.scores(data, steps, expected))
    (a.square().mean()+b.square().mean()).backward()
    for p in (data,*compact.parameters()):
        assert p.grad.isfinite().all() and p.grad.norm() > 0
