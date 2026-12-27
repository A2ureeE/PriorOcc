"""Small independent controls for the current-image assignment objective."""
from types import SimpleNamespace
from unittest.mock import patch
import pytest
import torch

from tools.eval import assignment_v214 as a


def fixture():
    torch.manual_seed(214)
    pixel = torch.tensor([2, 2, 1, 1, 2, 4, 0, 0, 0, 0])
    q = (2*torch.randn(len(pixel), 17, dtype=torch.double)).softmax(-1)
    r = (4*torch.randn(len(pixel), 18, dtype=torch.double)).softmax(-1)[:, :17]
    w = torch.rand(len(pixel), 1, dtype=torch.double)
    w = w/a.summed(w, pixel, 5)[pixel]
    return pixel, q, r, w


def test_weighted_control_and_repair_match_pointwise_hand_calculation():
    pixel, q, r, w = fixture()
    pair, flat = [a.mix(q, r, w, pixel, 5, x) for x in (False, True)]
    for i in pixel.unique():
        m = i == pixel
        gate = r[m].sum(1, keepdim=True)
        average = (w[m]*r[m]).sum(0)/(w[m]*gate).sum()
        torch.testing.assert_close((flat[m]-q[m])/0.5, gate*(average-q[m]))
        torch.testing.assert_close((w[m]*(pair[m]-flat[m])).sum(0), torch.zeros_like(q[0]))
    for start in (pair, flat):
        for rounds in (0, 4):
            target, repair = a.project(start, q, w, pixel, 5, rounds)
            assert (target >= 0).all() and repair > 0
            torch.testing.assert_close(target.sum(1), torch.ones_like(q[:, 0]))
            torch.testing.assert_close(target[pixel == 4], q[pixel == 4])
            torch.testing.assert_close(a.summed(w*target, pixel, 5), a.summed(w*q, pixel, 5))
            if rounds == 0:
                torch.testing.assert_close(.5*(w*(target-start).abs()).sum()/5, repair)
        order = torch.randperm(len(q))
        perm, _ = a.project(start[order], q[order], w[order], pixel[order], 5)
        torch.testing.assert_close(perm, target[order])
        empty = a.mix(q, torch.zeros_like(r), w, pixel, 5, True)
        torch.testing.assert_close(empty, q)


def test_double_center_derivatives_against_frozen_bias_finite_difference():
    pixel, q, r, w = fixture()
    u = torch.randn(len(q), 2, requires_grad=True, dtype=torch.double)
    v = torch.randn(5, 2, 17, requires_grad=True, dtype=torch.double)
    gain = torch.tensor(1.3, requires_grad=True, dtype=torch.double)
    q.requires_grad_()
    b = a.mix(q, r, w, pixel, 5)
    target, _ = a.project(b, q, w, pixel, 5)
    out = a.centered(q, u, v, gain, w, pixel, 5)
    torch.testing.assert_close(out.exp(), q)
    loss = -(w*target*out).sum()
    du, dv, dg, dq = torch.autograd.grad(loss, (u, v, gain, q), allow_unused=True)
    assert dq is None
    torch.testing.assert_close(a.summed(du, pixel, 5), torch.zeros_like(v[:, :, 0]))
    torch.testing.assert_close(dv.sum(-1), torch.zeros_like(dv[:, :, 0]))
    # Deliberately use loops, freezing the reference at the original inputs.
    def interaction(x, y, z):
        scores = []
        for p in range(len(q)):
            active = pixel == pixel[p]
            row = x[p]-(w[active]*x[active]).sum(0)
            cls = y[pixel[p]]
            scores.append(z*row@(cls-cls.mean(1, keepdim=True)))
        return torch.stack(scores)

    fixed = (q.log()-interaction(u, v, gain)).detach()
    def value(x, y, z):
        return -(w*target*(fixed+interaction(x, y, z)).log_softmax(-1)).sum()
    for i, grad in enumerate((du, dv, dg)):
        args = [u.detach().clone(), v.detach().clone(), gain.detach().clone()]
        direction = torch.randn_like(grad)
        args[i] += 1.e-5*direction
        hi = value(*args)
        args[i] -= 2.e-5*direction
        lo = value(*args)
        torch.testing.assert_close((grad*direction).sum(), (hi-lo)/2.e-5, rtol=1.e-6, atol=1.e-8)


def test_sparse_lookup_batch_four_never_aliases_voxels_or_tokens():
    pix = torch.tensor([0, 6*a.HW-1, a.COUNT, 2*a.COUNT+2*a.HW, 4*a.COUNT-1])
    xyz = torch.tensor([[-40., -40., -1.], [39.99, 39.99, 5.39], [-.25, .21, .21],
                        [0., .41, -.2], [1., 2., 3.]])
    points = a.Points(torch.zeros(5, 17), torch.ones(5), pix, 4*a.COUNT, pix*0, xyz)
    # Drop unneeded cells only in this synthetic archive. Keep full physical
    # addresses, inspecting them directly without allocating the full table.
    archive = a.Archive.__new__(a.Archive)
    archive.index = dict(a=3, b=0, c=2, d=1)
    class Table:
        def index_select(self, dim, index):
            assert dim == 0
            self.index = index
            if (index < 0).any():
                raise IndexError
            return torch.ones(len(index), 18, dtype=torch.float16)
    archive.table = Table()
    teacher, slot = archive.lookup('abcd', points)
    loc = torch.tensor([0, a.CELLS-1, (99*200+100)*16+3, (100*200+101)*16+2,
                        (102*200+105)*16+10])
    torch.testing.assert_close(slot, loc+torch.tensor([0, 0, 1, 2, 3])*a.CELLS)
    torch.testing.assert_close(archive.table.index, loc+torch.tensor([3, 3, 0, 2, 1])*a.CELLS)
    torch.testing.assert_close(teacher, torch.ones_like(teacher)/18)
    for invalid in ('aaab', 'abc', 'abce'):
        with pytest.raises(ValueError):
            archive.lookup(invalid, points)
    xyz[1, 2] = 5.5
    with pytest.raises(IndexError):
        archive.lookup('abcd', points)


def test_training_modes_gradient_paths_and_singleton():
    # A smaller image only in this synthetic loss check.
    with patch.object(a, 'COUNT', 5), patch.object(a, 'HW', 5), patch.object(a, 'D', 10):
        pixel, q, r, w = fixture()
        q = q.float().requires_grad_()
        mass = w.float().flatten().requires_grad_()
        depth = torch.arange(len(q))
        points = a.Points(q, mass, pixel, 5, depth, torch.zeros(len(q), 3))
        teacher = torch.cat((r, 1.-r.sum(1, keepdim=True)), 1).float()
        u = torch.randn(50, 2, requires_grad=True)
        v = torch.randn(5, 2, 17, requires_grad=True)
        gain = torch.tensor(1.2, requires_grad=True)
        joint = None, None, u, v, SimpleNamespace(j_scale=gain)
        y = torch.empty(1, 1)
        for arm in ('paired', 'flat', 'joint'):
            value, stats = a.loss(points, joint, y, teacher, depth, arm)
            gradients = torch.autograd.grad(value, (u, v, gain, q, mass), allow_unused=True)
            assert (value > 0 and stats['v214_moved'] > 0
                    and (stats['v214_max_shift'] < 1.e-6) == (arm != 'joint'))
            assert [g is not None for g in gradients] == [arm != 'joint']*3+[arm == 'joint', False]
            if arm != 'joint':
                assert not gradients[1][4].any()

def test_spatial_direct_score_and_split_protection():
    from tools.eval import protocol_v214 as p
    with patch.object(a, 'COUNT', 5):
        pixel, q, r, w = fixture()
        points = a.Points(q.float(), w.float().flatten(), pixel, 5, pixel, torch.zeros(len(q), 3))
        teacher = torch.cat((r, 1.-r.sum(1, keepdim=True)), 1).float()
        # Stride-zero spatial expansion exercises reused voxels with one gradient.
        row = torch.randn(18, requires_grad=True)
        y = row.expand(1, 200, 200, 16, 18)
        loss, stats = a.loss(points, None, y, teacher, pixel, 'spatial')
        grad, = torch.autograd.grad(loss, row)
        expected = .5*(w*(row.detach().softmax(-1)-teacher)).sum(0)/5
        torch.testing.assert_close(grad, expected.float())
        assert stats['v214_repair'] == 0
    spec = SimpleNamespace(use_history=True, temporal_objective='independent', projector=None,
                           spatial=SimpleNamespace(variant=p.views.train.BASE_MODEL, requires_prior=False))
    h = '2'*64
    marker = dict(teacher=h, model=spec.spatial.variant, mode='paired', epochs=6, use_history=True,
                  temporal_objective='independent', details=dict(experiment='v214', protocol=p.PROTOCOL,
                                                                teacher_sha256=h))
    row = dict(v214_arm_paired=1., v214_repair=.001, v214_max_shift=1.e-7, v214_row_error=1.e-7,
               v214_gate=.2, v214_sites=3., v214_moved=.02, loss_occ=1., loss_pair=.1, loss_visible=.2,
               loss_depth=.1, loss_distill=.05, loss_temporal=.3)
    marker['training'] = [dict(row, epoch=i+1) for i in range(6)]
    with patch.object(p.Path, 'open', side_effect=AssertionError):
        p.restore(spec, marker)
        for error in (dict(mode='flat'), dict(teacher=None), dict(epochs=5)):
            with pytest.raises(ValueError):
                p.restore(spec, {**marker, **error})
        with pytest.raises(ValueError):
            p.attach(SimpleNamespace(split='test'), {})
        marker['training'][2]['v214_max_shift'] = .2
        with pytest.raises(ValueError):
            p.restore(spec, marker)
