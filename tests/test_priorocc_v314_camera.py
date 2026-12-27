"""CPU checks for differentiable RGB and the reduced semantic adjustment."""
import torch
import pytest

from projects.priorocc31.camera import Camera, Observation, compact, normalize
from tools.eval.trace_v245 import Evidence, compact as previous


def test_channel_order_and_layout():
    rgb = torch.tensor([1, 9, 23], dtype=torch.uint8).expand(2, 6, 256, 704, 3)
    x = normalize(rgb)
    assert x.shape == (12, 3, 256, 704)
    expected = (torch.tensor([23., 9., 1.]) - torch.tensor([123.675, 116.28, 103.53]))
    torch.testing.assert_close(x[11, :, -1, 4], expected / torch.tensor([58.395, 57.12, 57.375]))
    with pytest.raises(ValueError):
        normalize(rgb[:, :4])


def test_no_replay_side_effects():
    net = Camera().train()
    assert net.encoder.training
    assert all(not mod.training for mod in net.modules() if isinstance(mod, torch.nn.BatchNorm2d))
    assert all(p.requires_grad for p in net.parameters())
    assert sum(p.numel() for p in net.parameters()) == 44744312 + 34918


def test_reduced_weights_and_geometry():
    torch.manual_seed(314)
    obs, legacy = Observation(), Evidence('only_prior')
    with torch.no_grad():
        legacy.weight.normal_()
        obs.weight.copy_(legacy.weight[-2:, :3])
    sites = torch.arange(640000)
    torch.testing.assert_close(compact(sites), previous(sites, 2))
    logits = torch.randn(5000, 18, requires_grad=True)
    q = torch.rand(5000, 17)
    q[:10] = 0.
    q[:20, [2, 6, 7]] = 0.
    q.requires_grad_()
    out = obs(logits, q)
    expected = legacy(logits.softmax(-1), torch.nn.functional.pad(q, (0, 3)))
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(out[:10], logits[:10].softmax(-1))
    out.square().sum().backward()
    for w in (obs.weight, logits, q):
        assert w.grad.isfinite().all() and w.grad.norm() > 0.
    assert obs.weight.grad.count_nonzero() == 6
