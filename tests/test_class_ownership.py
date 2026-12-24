"""Keep class ownership separate from a change of projection coordinates."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
def load(name):
    return SimpleNamespace(**runpy.run_path(str(ROOT/f'tools/eval/{name}.py')))


audit = load('audit_class_ownership')
probe = audit.probe
sites = load('probe_quadrant_sites')
ray = probe.r


def joint(p, q, pair):
    return p[:, :, None]*q[:, None]*(1 + pair.rank[:, :, None]*pair.tilt[:, None])


def test_same_marginals_same_coordinates_opposite_semantic_ownership():
    p = torch.tensor([[[[1., .5, 0.]], [[0., .5, 1.]]]])
    q = torch.zeros(1, 17, 1, 3)
    q[:, [7, 15]] = p
    a, xy = probe.split(p, q, 'directional')
    b, shifted = probe.split(p, q.flip(-1), 'directional')
    assert joint(p, q, a)[0, 0, 7, 0, 1] > .49
    assert joint(p, q.flip(-1), b)[0, 0, 7, 0, 1] < .01
    for one, two in zip(xy, shifted):
        assert torch.equal(one, two)
    with pytest.raises(ValueError):
        ray.ownership_split(p, q, 'invalid')


@pytest.mark.parametrize('scale', [1., 7.])
def test_exact_shared_xyz_marginals_and_backward(scale):
    gen = torch.Generator().manual_seed(108)
    d = (scale*torch.randn(2, 88, 5, 7, generator=gen)).requires_grad_()
    c = (scale*torch.randn(2, 17, 5, 7, generator=gen)).requires_grad_()
    p, q = d.softmax(1), c.softmax(1)
    expected = ray.neighbor_offsets(p)
    for mode in ('independent', 'reverse', 'ordered', 'directional'):
        a, offsets = probe.split(p, q, mode)
        for x, target in zip(offsets, expected):
            assert torch.equal(x, target)
            assert not x.requires_grad and x.abs().amax() <= .500001
            assert (p*x).sum(1).abs().max() < 1e-6
        j = joint(p, q, a)
        assert j.min() >= 0
        torch.testing.assert_close(j.sum(1), q)
        torch.testing.assert_close(j.sum(2), p)
        if mode == 'independent':
            torch.testing.assert_close(j, p[:, :, None]*q[:, None])
        if mode == 'directional':
            j[0].square().sum().backward()
            for x in (d, c):
                assert torch.isfinite(x.grad).all() and x.grad[0].abs().sum() > 0
                assert not x.grad[1].any()


def test_quadrant_inputs_ignore_held_out_pixels_and_preserve_measured_distributions():
    seed = 284047
    layout = sites.g.bend
    scene = sites.sim.scene(seed, layout=layout)
    p, q, _ = sites.s.perturb(scene.p[None], scene.q[None], seed)
    p = .90*p + .05*p.mean((-2, -1), keepdim=True) + .05/sites.sim.D
    q = .95*q + .05/17
    z, y = sites.sim.render(seed, layout=layout)
    ds, cs = sites.observations(seed, 'bend', layout, p, q)
    z[scene.test_pixels] = 500.
    y[scene.test_pixels] = -1
    again = sites.observations(seed, 'bend', layout, p, q, (z, y))
    torch.testing.assert_close((ds, cs), again)
    for x in (ds, cs):
        torch.testing.assert_close(x.sum(1), torch.ones_like(x[:, 0]))
    a, xy = ray.spatial_split(p, q, ds, cs)
    _, reverse_xy = ray.spatial_split(p, q, ds, cs, flip=True)
    assert all(torch.equal(u,v) for u, v in zip(xy, reverse_xy))
    h = joint(p, q, a)
    assert h.min() >= 0
    torch.testing.assert_close(h.sum(1), q)
    torch.testing.assert_close(h.sum(2), p)
    assert max((t*p).sum(1).abs().amax() for t in xy) < 1e-6


def test_selected_pairs_have_two_distinct_depths_labels_and_voxels():
    x = audit.examples(289000, 'bend')
    assert x.cell.size(0) > 0
    assert torch.equal(x.cell[:, 0], x.cell[:, 1])
    assert len(x.cell[:, 0].unique()) == len(x.cell)
    assert (x.depth[:, 0] < x.depth[:, 1]).all()
    assert (x.position[:, 0] != x.position[:, 1]).all()
    assert (x.label[:, 0] != x.label[:, 1]).all()
    # A constant per-cell posterior cannot get two different classes right.
    pred = audit.conditional(x, 'independent')
    assert (pred == x.label).all(1).sum() == 0
