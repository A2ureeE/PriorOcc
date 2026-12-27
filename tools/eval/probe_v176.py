"""Preflight the v176 training derivative on one real train window per seed.

Checks include the gradient of the low-rank heads, its effect at fixed RGB
features, and a finite difference through a solved constrained distribution.
No actual parameter update, held-out label, teacher or inference intervention.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import protocol_v176 as spec, train_causal_camera as driver
from tools.eval.probe_v166 import digest

train, assign = driver.train, spec.assignment
HW, D = train.b.FH*train.b.FW, train.b.D_BINS


def solved(z, s):
    """Numerical reference for the local problem, independent of the surrogate."""
    lo, hi = z.amin(-1, keepdim=True)-2., z.amax(-1, keepdim=True)+2.
    for _ in range(64):
        mid = (lo+hi)*.5
        move = (s*torch.sigmoid(z-mid)).sum(-1, keepdim=True) > .5
        lo, hi = torch.where(move, mid, lo), torch.where(move, hi, mid)
    return z-.5*(lo+hi)


def check_derivative(energy, ca, cb):
    """Use actual 17-way logits, hold current s fixed in both perturbations."""
    scores = energy[:96].detach().double()
    ca, cb = ca[:len(scores)], cb[:len(scores)]
    s = scores.softmax(-1).mean(1)
    z = (scores[:, 0]-scores[:, 1]).requires_grad_()
    state = assign.state(scores.log_softmax(-1))
    current = assign.local_logits(z, state, True)
    with torch.no_grad():
        ref = solved(z, s)
    torch.testing.assert_close(current, ref, rtol=0., atol=1.e-12)
    gradient, = torch.autograd.grad(assign.objective(current, ca, cb), z)
    rng = torch.Generator().manual_seed(1176)
    errors = []
    with torch.no_grad():
        for _ in range(10):
            shift = torch.randn(z.shape, dtype=z.dtype, generator=rng)
            eps = 1.e-5
            y, w = [solved(z+t*eps*shift, s) for t in (1., -1.)]
            finite = (assign.objective(y, ca, cb)-assign.objective(w, ca, cb))/(2.*eps)
            analytic = (gradient*shift).sum()
            errors.append(float(abs(finite-analytic)))
            torch.testing.assert_close(finite, analytic, rtol=1.e-6, atol=1.e-9)
    return dict(max_intercept_error=float((current.detach()-ref).abs().max()),
                directions=len(errors), max_abs_error=max(errors), pairs=len(scores))


def score_at(rows, ca, cb):
    j = torch.arange(len(rows))
    p, q = rows[:, 0], rows[:, 1]
    return torch.stack([p[j, ca], q[j, cb], p[j, cb], q[j, ca]], 1)


def head_response(pack, ctx, pairs, grads, do_fd):
    """One infinitesimal, L2-normalized descent step on u, v and gain only.

    The current camera features, semantic anchor and the two target depths
    are held fixed. This is the true head response, not the constrained
    surrogate's ideal tangent and not an AdamW or network update.
    """
    anchor, _, u, v, layer = pack
    p, da, db, ca, cb = pairs.unbind(1)
    idx = (p//HW)*(D*HW)+p%HW
    sites = idx[:, None]+torch.stack([da, db], 1)*HW
    with torch.no_grad():
        g = torch.cat([x.detach().double().flatten() for x in grads])
        if not torch.isfinite(g).all() or float(g.norm()) <= 0:
            raise ValueError('Invalid assignment gradient')
        wu, bu, wv, bv, ds = [-x.double()/g.norm() for x in grads]
        gain = layer.j_scale.double()
        rank = u.size(1)
        a, b = u[sites].double(), v[p].double()
        du = F.conv2d(ctx.double(), wu, bu)
        du = du.view(len(ctx), rank, D, HW).permute(0, 2, 3, 1).reshape(-1, rank)
        da_head = du[sites]*(1.-a.square())
        dv = F.conv2d(ctx.double(), wv, bv)
        dv = dv.view(len(ctx), rank, 17, HW).permute(0, 3, 1, 2).reshape(-1, rank, 17)
        db_head = dv[p]*(1.-b.square())
        interaction = torch.bmm(a, b)
        dz = ds*interaction+gain*(torch.bmm(da_head, b)+torch.bmm(a, db_head))
        base = anchor.movedim(1, -1).reshape(-1, 17)[p].double()
        energy = base[:, None]+gain*interaction
        q = energy.softmax(-1)
        logq = energy.log_softmax(-1)
        dlog = dz-(q*dz).sum(-1, keepdim=True)
        endpoint = score_at(dlog, ca, cb)
        correct, crossed = endpoint[:, :2].sum(1), endpoint[:, 2:].sum(1)
        z = (energy[:, 0]-energy[:, 1]).requires_grad_()
        state = assign.state(logq)
        # Pair loss at ordinary logits must match the low-rank evaluation.
        ref = score_at(logq, ca, cb)
        odds = ref[:, :2].sum(1)-ref[:, 2:].sum(1)
        old = spec.b.surface.assignment_margin(u, v, layer.j_scale, pairs, D, HW)
        torch.testing.assert_close(old.double(), odds, atol=3.e-6, rtol=1.e-6)
        original_dnll = (-(-odds).sigmoid()*(correct-crossed)).mean()
        t = state.logit.sigmoid()
        # Actual per-pair column mass drift induced by parameter sharing.
        ds_actual = (q*dlog).mean(1)
        diag = dict(head_norm=float(g.norm()), derivative_true_log_product=float(correct.mean()),
                    derivative_cross_log_product=float(crossed.mean()),
                    derivative_log_odds=float((correct-crossed).mean()),
                    derivative_old_nll=float(original_dnll),
                    both_true_rise=float((endpoint[:, :2].amin(1) > 0.).double().mean()),
                    both_true_fall=float((endpoint[:, :2].amax(1) < 0.).double().mean()),
                    true_product_rise=float((correct > 0.).double().mean()),
                    class_marginal_l1=float(ds_actual.abs().sum(1).mean()))
    if do_fd:
        diag['finite_difference'] = check_derivative(energy, ca, cb)
    return g, diag, z, state, t


def derivative(value, pack, pairs, ctx, mode):
    lifter = pack[-1]
    params = (*lifter.u_head.parameters(), *lifter.v_head.parameters(), lifter.j_scale)
    no_direct = (*lifter.s_vis.parameters(), pack[0])
    grads = torch.autograd.grad(.2*value, (*params, *no_direct), retain_graph=True, allow_unused=True)
    if any(g is not None for g in grads[len(params):]):
        raise ValueError('Pair term has a direct semantic-anchor derivative')
    g, diag, z, state, t = head_response(pack, ctx, pairs, grads[:len(params)], mode == 'projected_pair')
    ca, cb = pairs[:, 3], pairs[:, 4]
    if mode == 'reflect':
        j = torch.arange(len(z))
        scalar = F.softplus(z[j, cb]-z[j, ca]).mean()
    else:
        scalar = assign.objective(assign.local_logits(z, state, mode == 'projected_pair'), ca, cb)
    torch.testing.assert_close(scalar.detach(), value.detach().double(), atol=2.e-6, rtol=1.e-6)
    local_grad, = torch.autograd.grad(scalar, z)
    local_grad *= len(local_grad)
    shift = local_grad.sum(1).abs()
    if (mode == 'uncentered_pair') != (float(shift.max()) > 1.e-9):
        raise ValueError('Invalid common-shift derivative')
    diag.update(pair_nll=float(scalar.detach()), max_sum_gradient=float(shift.max()),
                mean_abs_sum_gradient=float(shift.mean()),
                near_extreme=int(((t < .01) | (t > .99)).sum()))
    return g, diag


def build(seed, origin, data, arm):
    ckpt, _, meta = origin
    torch.manual_seed(seed)
    cls = spec.views.Student if arm == 'reflect' else spec.Student
    student = cls(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    student.spatial.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
    prior = train.fp.PathHead.restore('fixed_flux', meta['routes']['fixed_flux'])
    student.head.load_state_dict(prior.state_dict(), strict=True)
    student.weights.copy_(data.weights)
    student.projector = data
    student.configure(arm, seed)
    return student.train()


def window(seed, origin, data, idx, arm):
    model = build(seed, origin, data, arm)
    torch.manual_seed(631+seed)
    info = dict(seed=seed, mode=arm, index=idx, token=data.rows[idx]['token'])
    ctx, gradients = [], {}
    old_loss, new_loss = spec.b.surface.pair_loss, assign.loss

    def record(_module, args):
        if torch.is_grad_enabled():
            ctx.append(args[0].detach())

    def inspect(v, pack, pairs):
        if len(ctx) != 1 or len(pairs) == 0 or gradients:
            raise ValueError('Missing or repeated current feature')
        gradients['pair'], info['diagnosis'] = derivative(v, pack, pairs, ctx[0], arm)

    def legacy(pack, pairs, bins, hw):
        info.update(pairs=digest(pairs), n=len(pairs), anchor=digest(pack[0]),
                    u=digest(pack[2]), v=digest(pack[3]))
        value = old_loss(pack, pairs, bins, hw)
        if arm == 'reflect':
            inspect(value, pack, pairs)
        return value

    def revised(pack, pairs, bins, hw, *, projected):
        if digest(pairs) != info['pairs'] or projected != (arm == 'projected_pair'):
            raise ValueError('Training pairs or protocol changed')
        value, log = new_loss(pack, pairs, bins, hw, projected=projected)
        inspect(value, pack, pairs)
        return value, log

    reader = model.spatial.lifter.u_head.register_forward_pre_hook(record)
    try:
        with patch.object(spec.b.surface, 'pair_loss', legacy), patch.object(assign, 'loss', revised):
            result = model.train_step(data.batch([idx]))
            result['loss'].backward()
    finally:
        reader.remove()
    if getattr(model, 'pair_stats', None) is not None or not gradients:
        raise ValueError('Uncleared state or skipped diagnosis')
    norms = train.norms(model)
    if (min(norms) <= 0 or not torch.isfinite(torch.tensor(norms)).all()
            or any(not torch.isfinite(t.grad).all() for t in model.parameters() if t.grad is not None)):
        raise ValueError('Invalid branch gradient')
    layer = model.spatial.lifter
    joint = (*layer.u_head.parameters(), *layer.v_head.parameters(), layer.j_scale)
    gradients['joint'] = torch.cat([t.grad.double().flatten() for t in joint])
    info.update(norms=norms, log=result['log_vars'], final_rng=digest(torch.get_rng_state()),
                temporal=digest(model.head.direction.grad), classifier=digest(layer.s_vis.weight.grad))
    return info, gradients


def compare(records, vectors):
    base = records['reflect']
    out = {}
    for arm, record in records.items():
        if any(record[k] != base[k] for k in ('seed', 'index', 'token', 'pairs', 'n', 'anchor', 'u', 'v',
                                                'final_rng', 'temporal', 'classifier')):
            raise ValueError('Unexpected change outside the assignment term')
        if any(record['log'][k] != v for k, v in base['log'].items() if k not in ('loss', 'loss_pair')):
            raise ValueError('Other forward losses changed')
        diff = record['log']['loss']-base['log']['loss']
        expected = record['log']['loss_pair']-base['log']['loss_pair']
        if abs(diff-expected) > 3.e-6:
            raise ValueError('Total loss mismatch')
        if arm != 'reflect' and record['log']['v176_original'] != base['log']['loss_pair']:
            raise ValueError('Invalid original objective measurement')
        r = vectors[arm]
        torch.testing.assert_close(r['joint']-r['pair'], vectors['reflect']['joint']-vectors['reflect']['pair'],
                                   atol=2.e-6, rtol=1.e-5)
        for j, other in vectors.items():
            out[arm+'__'+j] = {k: float(F.cosine_similarity(r[k], other[k], dim=0)) for k in r}
    if (records['projected_pair']['log']['loss_pair'] != records['uncentered_pair']['log']['loss_pair']
            or out['projected_pair__uncentered_pair']['pair'] > 1.-1.e-8):
        raise ValueError('The two derivative controls must agree forward and differ backward')
    return out


def run(out):
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Use a fresh CPU-only report path')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = datetime.now(timezone.utc).isoformat()
    _, origins, data, _ = driver.base.load_data()
    driver.check_reference(origins, data)
    _, details = driver.identity('v176')
    all_rows, cosines = [], {}
    for seed in (0, 1):
        idx = train.batches(data.ids, seed, 0)[0][0]
        rows, gradients = {}, {}
        for arm in ('reflect', *spec.ARMS):
            rows[arm], gradients[arm] = window(seed, origins[seed], data, idx, arm)
            print(seed, arm, idx, rows[arm]['diagnosis'], flush=True)
            gc.collect()
        cosines[seed] = compare(rows, gradients)
        all_rows.extend(rows.values())
    info = dict(start=start, end=datetime.now(timezone.utc).isoformat(), argv=sys.argv, protocol=details,
                probe=driver.digest(Path(__file__)), torch=str(torch.__version__), device='cpu', threads=1,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, rows=all_rows, cosines=cosines)
    with out.open('x') as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v176_audit.json'))
    run(parser.parse_args().out)
