"""CPU non-integration checks for physical projection and direct depth gradients."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.eval import depth_event_v209 as ev, protocol_v209 as proposal


def test_projection_reduces_to_the_exact_raw_zbuffer():
    random = np.random.default_rng(1)
    pts = random.uniform([-25.,-25.,-1.], [25.,25.,50.], (40000,3)).astype(np.float32)
    poses = np.tile(np.eye(4,dtype=np.float32), (6,1,1))
    poses[:, :3, 3] = random.normal(size=(6,3))
    k = np.tile(np.array([[960.,0.,800.],[0.,960.,450.],[0.,0.,1.]], np.float32), (6,1,1))
    args = pts, np.eye(4,dtype=np.float32), poses, k, np.tile([900,1600],(6,1))
    expected = ev.windows.adapter['project_depth'](*args)
    z = ev.project(*args)
    nearest, bins = ev.unpack(z)
    assert np.array_equal(nearest.numpy(), expected)
    assert bins.shape == (4,6*704)
    assert (bins < 88).all() and (bins == -1).any()
    assert (bins >= 0).all(0).any()


def test_projector_refuses_eval_and_unknown_frame():
    ds = object.__new__(ev.windows.StudentWindows)
    ds.split, ds.training = 'val', False
    with pytest.raises(ValueError, match='training'):
        ev.Projector(ds)
    ds.split, ds.training, ds._lookup = 'train', True, {}
    with pytest.raises(ValueError, match='anchor'):
        ev.Projector(ds).frame('not-train', None, None, None)


def test_routes_respect_quadrant_order():
    z = torch.tensor([[3, 2],[1, 0],[9,-1],[6,-1]])
    assert ev.candidates(z, 'horizontal').tolist() == [[1,0],[1,0],[6,99],[6,99]]
    assert ev.candidates(z, 'opposite').tolist() == [[6,99],[6,99],[1,0],[1,0]]
    assert ev.candidates(z, 'vertical').tolist() == [[3,2],[1,0],[3,2],[1,0]]
    with pytest.raises(ValueError):
        ev.candidates(z, 'guess')


def test_all_near_movable_classes_are_protected_and_unknown_not_treated_as_ground():
    cls = torch.arange(18)
    y = torch.stack([cls,cls*0-1,cls*0+7,cls*0-1])
    d = torch.zeros_like(y)
    d[0] = 3
    d[2] = 7
    z = torch.full_like(y, -1)
    z[0] = 2
    z[2] = 8
    _, selected = ev.selection(z, (d,y), 'horizontal')
    assert selected[2].tolist() == [k not in ev.MOVABLE for k in range(18)]
    _, unguarded = ev.selection(z, (d,y), 'horizontal', guard=False)
    assert unguarded[2].all()
    z.fill_(-1)
    for key in ev.MODES:
        assert not ev.selection(z,(d,y),key)[1].any()


def test_extra_bin_requires_a_real_correspondence():
    z = torch.tensor([[2],[4],[11],[8]])
    y = torch.tensor([[-1],[11],[7],[4]])
    d = torch.tensor([[0],[4],[11],[8]])
    tests = dict(horizontal=[3], vertical=[], own=[2,3], opposite=[], any=[2,3], occupancy=[2,3])
    for key, expected in tests.items():
        _, selected = ev.selection(z, (d, y), key)
        assert selected[:,0].nonzero().flatten().tolist() == expected


def explicit(p, z, hits, mode):
    anchor, selected = ev.selection(z,hits,mode)
    rows = p.movedim(1,-1).reshape(-1,88)
    losses = []
    for i in range(len(anchor)):
        if anchor[i] == 99:
            continue
        bins = sorted(set([int(anchor[i]), *hits[0][selected[:,i],i].tolist()]))
        losses.append(-rows[i,bins].sum().clamp_min(1.e-6).log())
    return torch.stack(losses).mean()


@pytest.mark.parametrize('mode',ev.MODES)
def test_event_matches_explicit_probability_and_gradient_even_with_repeated_bins(mode):
    torch.manual_seed(19)
    logits = torch.randn(2,88,1,3,dtype=torch.double,requires_grad=True)
    p = logits.softmax(1)
    z = torch.tensor([[2,2,2,2,2,-1],[5,8,4,3,8,-1],[5,7,4,6,7,-1],[5,7,5,7,6,-1]])
    y = torch.tensor([[-1,4,-1,-1,-1,-1],[4,4,7,7,4,-1],[7,7,4,11,7,4],[4,4,7,7,7,7]])
    d = z.clone().clamp_min(0)
    hits = d, y
    anchor, selected = ev.selection(z,hits,mode)
    valid = anchor < 88
    rows = p.movedim(1,-1).reshape(-1,88)
    old = -rows[valid,anchor[valid]].clamp_min(1.e-6).log().mean()
    new = old+ev.event_delta(p,hits,z,mode)
    exact = explicit(p,z,hits,mode)
    assert torch.allclose(new,exact,rtol=1.e-12,atol=1.e-12)
    def grad(v):
        return torch.autograd.grad(v,logits,retain_graph=True)[0].movedim(1,-1).reshape(-1,88)
    g, h = grad(old), grad(new)
    assert torch.allclose(h,grad(exact),rtol=1.e-12,atol=1.e-12)
    assert torch.allclose(h[~selected.any(0)],g[~selected.any(0)])
    assert (h[valid,anchor[valid]] <= 0).all()
    for i in range(len(anchor)):
        keep = torch.ones(88,dtype=torch.bool)
        if valid[i]:
            keep[anchor[i]] = False
        extra = d[selected[:,i],i]
        keep[extra] = False
        assert (h[i,extra] <= 0).all()
        assert torch.allclose(h[i,keep],g[i,keep],rtol=1.e-12,atol=1.e-12)


def test_clamp_and_absent_targets_are_finite():
    raw = torch.full((1,88,1,1),-23.,dtype=torch.double,requires_grad=True)
    logits = raw + (torch.arange(88)[None,:,None,None] == 3).double()*23.
    p = logits.softmax(1)
    z = torch.tensor([[0],[-1],[3],[-1]])
    y = torch.tensor([[-1],[-1],[7],[-1]])
    hits = z.clamp_min(0), y
    delta = ev.event_delta(p,hits,z,'own')
    assert torch.isfinite(delta) and delta < 0
    assert torch.isfinite(torch.autograd.grad(delta,raw)[0]).all()
    assert float(ev.event_delta(p.detach(),hits,torch.full_like(z,-1),'own')) == 0.


def test_protocol_restores_dataset_after_exception(monkeypatch):
    ds = object.__new__(ev.windows.StudentWindows)
    ds.split, ds.training = 'train', True
    student = SimpleNamespace(projector=ds,event_mode='horizontal')
    # Use the actual subclass so super() enters the v150 implementation.
    net = proposal.Student.__new__(proposal.Student)
    torch.nn.Module.__init__(net)
    net.projector, net.event_mode = student.projector, student.event_mode

    def fail(self, *args, **kw):
        assert isinstance(self.projector,ev.Projector)
        raise RuntimeError('simulated failure')
    monkeypatch.setattr(proposal.views.Student, 'train_step', fail)
    with pytest.raises(RuntimeError, match='simulated'):
        net.train_step({})
    assert net.projector is ds


def test_training_adapter_changes_only_lidar_nll_on_a_full_batch(monkeypatch):
    from collections import namedtuple
    target = namedtuple('Target', 'lidar_depth gt mask')
    n = 24
    z = torch.zeros(n,4,16,44)
    z[:,0] = 2.25
    z[:,3] = 6.25
    t = target(z,torch.empty(4,5,1),torch.empty(4,5,1))
    bins = torch.tensor([2,0,0,10])[:,None].expand(-1,n*704)
    labels = torch.tensor([11,-1,-1,4])[:,None].expand_as(bins)
    b = proposal.views.train.b
    x = torch.randn(n,88,16,44,requires_grad=True)
    p = x.softmax(1)
    sentinel = torch.tensor(1.25)

    def base(self, inputs, old, y, dp, aux, previous):
        assert old.lidar_depth.shape == (n,16,44)
        assert (old.lidar_depth == 2.25).all()
        return dict(loss_depth=.5*b._depth_loss(dp,old.lidar_depth),loss_temporal=sentinel)

    monkeypatch.setattr(proposal.views.Student, '_losses', base)
    monkeypatch.setattr(b.surface, 'quadrant_hits', lambda *args:(bins,labels))
    net = proposal.Student.__new__(proposal.Student)
    torch.nn.Module.__init__(net)
    net.event_mode = 'own'
    inputs = SimpleNamespace(current=SimpleNamespace(points=None))
    losses = net._losses(inputs,t,None,p,None,None)
    assert losses['loss_temporal'] is sentinel
    direct = -.5*(p[:,2]+p[:,10]).log().mean()
    assert torch.allclose(losses['loss_depth'],direct,rtol=1.e-6)
    a, = torch.autograd.grad(losses['loss_depth'],x,retain_graph=True)
    ref, = torch.autograd.grad(direct,x)
    assert torch.allclose(a,ref,rtol=1.e-5,atol=1.e-9)
