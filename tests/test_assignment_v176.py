from types import SimpleNamespace

import pytest
import torch

from tools.eval import assignment_v176 as a, protocol_v176 as spec


def solve(z, s):
    """Independent scalar gauge by bisection. s stays fixed across perturbations."""
    lo, hi = z.amin(-1, keepdim=True)-4., z.amax(-1, keepdim=True)+4.
    for _ in range(72):
        mid = .5*(lo+hi)
        high = (s*torch.sigmoid(z-mid)).sum(-1, keepdim=True) > .5
        lo, hi = torch.where(high, mid, lo), torch.where(high, hi, mid)
    return z-.5*(lo+hi)


def test_implicit_derivative_against_solving_fixed_margins():
    g = torch.Generator().manual_seed(681)
    raw = torch.randn(19, 2, 17, generator=g, dtype=torch.float64)*2
    p = raw.softmax(-1)
    s = p.mean(1)
    ca, cb = torch.arange(len(p)) % 17, (torch.arange(len(p))+2) % 17
    local = a.state(raw.log_softmax(-1))
    z = (raw[:, 0]-raw[:, 1]).requires_grad_()
    target = solve(z.detach(), s)
    torch.testing.assert_close(local.logit, target, rtol=0., atol=1.e-13)
    scores = a.local_logits(z, local, True)
    grad, = torch.autograd.grad(a.objective(scores, ca, cb), z)
    assert grad.sum(-1).abs().max() < 1.e-14
    for _ in range(12):
        dz = torch.randn(z.shape, generator=g, dtype=z.dtype)
        ep = 1.e-5
        plus = solve(z.detach()+ep*dz, s)
        minus = solve(z.detach()-ep*dz, s)
        num = (a.objective(plus, ca, cb)-a.objective(minus, ca, cb))/(2.*ep)
        torch.testing.assert_close(num, (grad*dz).sum(), rtol=1.e-7, atol=1.e-9)
        torch.testing.assert_close((s*plus.sigmoid()).sum(-1), torch.full((19,), .5, dtype=z.dtype))
        # Reconstruct both distributions. Every class and each row is conserved.
        qa, qb = 2.*s*plus.sigmoid(), 2.*s*(-plus).sigmoid()
        torch.testing.assert_close(.5*(qa+qb), s)
        torch.testing.assert_close(qa.sum(-1), torch.ones(19, dtype=z.dtype))
        torch.testing.assert_close(qb.sum(-1), torch.ones(19, dtype=z.dtype))


def fixture(dtype=torch.float32):
    g = torch.Generator().manual_seed(176)
    views, bins, hw, r = 12, 9, 6, 2
    def rand(*shape):
        return torch.randn(shape, generator=g, dtype=dtype, requires_grad=True)
    s = rand(views, 17, 2, 3)
    u, v = rand(views*bins*hw, r), rand(views*hw, r, 17)
    pairs = torch.tensor([[0, 1, 3, 4, 7], [8, 4, 2, 1, 15], [36, 2, 3, 4, 9], [71, 8, 4, 5, 3]])
    return (s, None, u, v, SimpleNamespace(j_scale=torch.tensor(1.4, requires_grad=True))), pairs, bins, hw


def test_paired_offsets_index_every_batch_camera_and_depth():
    pack, pairs, bins, hw = fixture(torch.float64)
    z, local, ca, cb = a.contrast(pack, pairs, bins, hw)
    anchor, _, u, v, gain = pack
    for i, (pid, da, db, _, _) in enumerate(pairs):
        cam, rem = int(pid)//hw, int(pid)%hw
        logits = torch.stack([anchor[cam].view(17, hw)[:, rem]+gain.j_scale.double()*
                              (u[(cam*bins+d)*hw+rem]@v[pid]) for d in (da, db)])
        actual = logits.log_softmax(-1)
        torch.testing.assert_close(actual[0]-actual[1], local.logit[i])
        torch.testing.assert_close(logits[0]-logits[1], z[i])
    rows = torch.arange(len(ca))
    predicted = z[rows, ca]-z[rows, cb]
    reference = spec.b.surface.assignment_margin(u, v, gain.j_scale, pairs, bins, hw)
    torch.testing.assert_close(predicted, reference)


def test_local_intercept_correction_changes_derivatives_only():
    pack, pairs, bins, hw = fixture(torch.float64)
    z, local, ca, cb = a.contrast(pack, pairs, bins, hw)
    vals = [a.objective(a.local_logits(z, local, flag), ca, cb) for flag in (True, False)]
    assert torch.equal(*vals)
    grads = [torch.autograd.grad(value, z)[0] for value in vals]
    assert grads[0].sum(-1).abs().max() < 1.e-15
    assert grads[1].sum(-1).abs().max() > 1.e-4
    coeff = grads[1].sum(-1, keepdim=True)
    torch.testing.assert_close(grads[0], grads[1]-coeff*local.weight)
    assert torch.isfinite(local.weight).all()


def test_equal_rows_match_old_pair_gradient():
    pack, pairs, bins, hw = fixture(torch.float64)
    _, _, u, v, layer = pack
    with torch.no_grad():
        v.zero_()
    old = spec.b.surface.pair_loss(pack, pairs, bins, hw)
    new, _ = a.loss(pack, pairs, bins, hw)
    torch.testing.assert_close(2*old, new)
    tensors = (u, v, layer.j_scale)
    for x, y in zip(torch.autograd.grad(old, tensors), torch.autograd.grad(new, tensors)):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize('projected', [True, False])
def test_interchanging_the_two_quadrants_preserves_loss_and_gradient(projected):
    pack, pairs, bins, hw = fixture(torch.float64)
    tensors = pack[2], pack[3], pack[4].j_scale
    normal, _ = a.loss(pack, pairs, bins, hw, projected=projected)
    swapped, _ = a.loss(pack, pairs[:, [0, 2, 1, 4, 3]], bins, hw, projected=projected)
    torch.testing.assert_close(normal, swapped)
    for x, y in zip(torch.autograd.grad(normal, tensors), torch.autograd.grad(swapped, tensors)):
        torch.testing.assert_close(x, y)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_finite_gradients_and_no_direct_class_or_camera_leak(dtype):
    pack, pairs, bins, hw = fixture(dtype)
    anchor, _, u, v, layer = pack
    value, stats = a.loss(pack, pairs[:2], bins, hw)
    assert value.dtype == torch.float32
    value.backward()
    assert anchor.grad is None
    assert all(torch.isfinite(item) and not item.requires_grad for item in stats.values())
    for x in (u, v):
        grad = x.grad.float()
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert not grad[len(grad)//2:].count_nonzero()
    assert torch.isfinite(layer.j_scale.grad)


def test_empty_and_extreme_pairs():
    pack, pairs, bins, hw = fixture()
    value, stats = a.loss(pack, pairs[:0], bins, hw)
    assert value.item() == 0. and all(x.item() == 0. for x in stats.values())
    value.backward()
    assert pack[2].grad.count_nonzero() == pack[3].grad.count_nonzero() == 0
    with torch.no_grad():
        pack[0].mul_(1000.)
        pack[2].mul_(50.)
    value, stats = a.loss(pack, pairs, bins, hw)
    assert torch.isfinite(value) and all(torch.isfinite(x) for x in stats.values())


def test_restore_has_no_deployment_transform():
    model = SimpleNamespace(spatial=SimpleNamespace(variant=spec.views.train.BASE_MODEL, requires_prior=False),
                            temporal_objective='independent', use_history=True, projector=None)
    records = [dict(epoch=i+1, v176_projected=1., loss_pair=.3, v176_pairs=8, v176_original=.1,
                    v176_win=.6, v176_positive=.5, v176_shift=.1) for i in range(6)]
    meta = dict(model=model.spatial.variant, use_history=True, temporal_objective='independent',
                mode='projected_pair', epochs=6, training=records,
                details=dict(experiment='v176', protocol=spec.PROTOCOL), teacher=None)
    spec.restore(model, meta)
    assert not hasattr(model.spatial, 'live_transform')
    for corrupt in [dict(mode='uncentered_pair'), dict(training=records[:5]), dict(teacher='teacher'),
                    dict(details=dict(experiment='v176', protocol='none'))]:
        with pytest.raises(ValueError):
            spec.restore(model, dict(meta, **corrupt))


def test_shared_head_response_agrees_with_ordinary_parameter_perturbations():
    from tools.eval import probe_v176 as probe
    g = torch.Generator().manual_seed(180)
    def rand(*shape):
        return torch.randn(shape, dtype=torch.float64, generator=g)
    ctx, anchor = rand(1, 2, 16, 44), rand(1, 17, 16, 44)
    wu, bu, wv, bv = rand(176, 2, 1, 1), rand(176), rand(34, 2, 1, 1), rand(34)
    initial = (wu, bu, wv, bv, torch.tensor(1.5, dtype=torch.float64))
    direction = [rand(*x.shape) for x in initial]
    magnitude = sum(x.square().sum() for x in direction).sqrt()
    pairs = torch.tensor([[2, 0, 1, 6, 3], [351, 27, 1, 0, 3], [703, 87, 15, 1, 3]])

    def recompute(t):
        w, b, w2, b2, gain = [x-t*v/magnitude for x, v in zip(initial, direction)]
        u = torch.nn.functional.conv2d(ctx, w, b).tanh().view(2, 88, 704).permute(1, 2, 0)
        v = torch.nn.functional.conv2d(ctx, w2, b2).tanh().view(2, 17, 704).permute(2, 0, 1)
        pack = (anchor, None, u.reshape(-1, 2), v, SimpleNamespace(j_scale=gain))
        prob = []
        for pid, da, db, ca, cb in pairs:
            logits = anchor.reshape(17, 704)[:, pid]+gain*u[[da, db], pid]@v[pid]
            x, y = logits.log_softmax(-1)
            prob.append(torch.stack([x[ca]+y[cb], x[cb]+y[ca]]))
        return pack, torch.stack(prob).mean(0)

    _, diag, *_ = probe.head_response(recompute(0.)[0], ctx, pairs, direction, False)
    eps = 1.e-5
    numeric = (recompute(eps)[1]-recompute(-eps)[1])/(2.*eps)
    assert diag['derivative_true_log_product'] == pytest.approx(float(numeric[0]), abs=1.e-9)
    assert diag['derivative_cross_log_product'] == pytest.approx(float(numeric[1]), abs=1.e-9)
