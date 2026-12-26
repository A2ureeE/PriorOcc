"""Matched class-column routing controls, including the shared geometry branch."""
import torch
import pytest
from tools.eval import eval_real_nuscenes_v7 as bench


@pytest.mark.parametrize('name', bench.SPLIT_STUDENTS)
def test_route_controls_have_matched_weights_and_distinct_geometry_paths(monkeypatch, name):
    monkeypatch.setattr(bench, 'GRID_CFG', dict(x=(-4.,4.,1.), y=(-4.,4.,1.), z=(-1.,5.4,.4)))
    torch.manual_seed(22)
    init = torch.randn(152, 256, 1, 1) * .02, torch.zeros(152)
    torch.manual_seed(11)
    base = bench.RealV7BenchModel('Real_v90_early', *init)
    torch.manual_seed(11)
    m = bench.RealV7BenchModel(name, *init)
    torch.testing.assert_close(dict(base.named_parameters()), dict(m.named_parameters()), rtol=0, atol=0)
    x = torch.randn(2, 256, 3, 4)
    xyz = torch.rand(2, 88, 3, 4, 3) * 3
    m.eval()
    emb = m.net.sem_embed[0]
    y = m(x, xyz)
    g, = torch.autograd.grad(y[..., 17].square().mean(), emb.weight, retain_graph=True)
    assert bool(g[:, :34].abs().sum()) == (name != 'Real_v96_peak')
    assert bool(g[:, 34:].abs().sum()) == (name != 'Real_v96_rows')
    s, = torch.autograd.grad(y[..., :17].square().mean(), emb.weight)
    assert s[:, :34].abs().sum() > 0 and s[:, 34:].abs().sum() > 0
    m.train()
    y, d, aux, _ = m.forward_frame(x, None, xyz, return_aux=True)
    (y.square().mean() + d.square().mean() + aux['p_vg_log'].square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    assert m.net.peak_norm.num_batches_tracked.item() == 1
    assert m.net.sem_embed[1].num_batches_tracked.item() == 1
    with pytest.raises(ValueError):
        m.net.split_semantics('typo')
