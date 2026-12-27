"""Train-only log-ratio controls for the v214 class/depth target."""
import torch
from torch.nn import functional as F

from tools.eval import assignment_v214 as a

MODES = ('paired', 'flat', 'contrast', 'reverse')
TRUTH = ('surface', 'pair', 'depth')


@torch.no_grad()
def targets(points, teacher):
    q, mass, pixel, count, depth, xyz = points
    w = a.weights(points)
    b, f = [a.mix(q, teacher[:, :17], w, pixel, count, flat) for flat in (False, True)]
    if (b <= 0).any() or (f <= 0).any() or q.min() <= 0:
        raise ValueError('Expected positive soft conditional distributions')
    # With depth-invariant conditional teacher classes, B equals F even
    # for different occupancy gates. The contrast then reproduces q.
    modes = dict(paired=b, flat=f, contrast=q*(b/f), reverse=q*(f/b))
    results, meta = {}, {}
    for name, raw in modes.items():
        out, correction = a.project(raw, q, w, pixel, count)
        err = a.summed(w*(out-q), pixel, count).abs().max()
        if (not out.isfinite().all() or (out <= 0).any() or err > 2.e-6
                or (out.sum(-1)-1.).abs().max() > 1.e-6):
            raise ValueError('Marginal change or unrepresentable conditional')
        results[name] = out
        meta[name] = dict(correction=float(correction), shift=float(err),
                          changed=float(.5*(w*(out-q).abs()).sum()/count))
    return results, meta


def gradient(loss, params):
    values = torch.autograd.grad(loss, params, retain_graph=True)
    vector = torch.cat([v.detach().flatten().double() for v in values])
    if not vector.isfinite().all() or vector.norm() == 0.:
        raise ValueError('Inactive or invalid gradient')
    return vector


def cosine(x, y):
    return float((x@y)/(x.norm()*y.norm()).clamp_min(1.e-30))


def parameters(layer):
    if not layer.visual_marginal or layer.rank != 2:
        raise ValueError('Expected the original two-factor visual depth update')
    return (*layer.u_head.parameters(), *layer.v_head.parameters(), layer.j_scale)


def project_gradient(pack, points, target, params):
    _, _, u, v, layer = pack
    q, _, pixel, count, depth, _ = points
    w = a.weights(points)
    pos = ((pixel//a.HW)*a.D+depth)*a.HW+pixel%a.HW
    pred = a.centered(q, u[pos], v, layer.j_scale, w, pixel, count)
    value = (w*target*(target.log()-pred)).sum()/count
    return gradient(value, params), float(value.detach())


@torch.no_grad()
def marginal_response(pack, points, dp, raw, vector, gt):
    """Differentiate the actual heads at frozen features and retained support.

    Normalize each candidate descent direction in parameter L2, perturb the
    *pre-tanh* convolutions in float64, and central-difference the resulting
    probabilities. Raw logits and features are not altered on the model.
    """
    anchor, _, _, _, layer = pack
    params = parameters(layer)
    v = -vector/vector.norm()
    dw = [x.double().reshape_as(p) for x, p in zip(v.split([p.numel() for p in params]), params)]
    u, ub, h, hb, gain = [p.double() for p in params]
    base, ctx = raw[:, :a.D].double(), raw[:, a.D:].double()
    q, _, pixel, count, depth, _ = points
    active, _, labels, pa, pb, ca, cb = gt
    fixed = anchor.detach().double().permute(0, 2, 3, 1).reshape(-1, 17)
    pos = ((pixel//a.HW)*a.D+depth)*a.HW+pixel%a.HW
    def measure(t):
        du = F.conv2d(ctx, u+t*dw[0], ub+t*dw[1]).view(6, 2, a.D, a.HW)
        dv = F.conv2d(ctx, h+t*dw[2], hb+t*dw[3]).view(6, 2, 17, a.HW)
        left = du.tanh().permute(0, 2, 3, 1).reshape(-1, 2)
        right = dv.tanh().permute(0, 3, 1, 2).reshape(-1, 2, 17)
        joint = torch.bmm(left[pos, None], right[pixel]).squeeze(1)
        lq = (fixed[pixel]+(gain+t*dw[4])*joint).log_softmax(-1)
        avg = (right*fixed.softmax(-1)[:, None]).sum(-1)
        scale = layer.scale_d.detach().double()
        adjust = (left.view(6, a.D, a.HW, 2)*avg.view(6, 1, a.HW, 2)).sum(-1)
        d = (base+scale*adjust.reshape_as(base)).softmax(1)
        m = d.flatten()[pos, None]
        w = m/a.summed(m, pixel, count)[pixel]
        odds = lq[pa, ca]+lq[pb, cb]-lq[pa, cb]-lq[pb, ca]
        return d, lq, w, a.summed(w*lq.exp(), pixel, count), odds
    eps = 1.e-5
    left, right = measure(-eps), measure(eps)
    base_dp, logq, w0, _, _ = measure(0.)
    torch.testing.assert_close(dp.double(), base_dp, rtol=2.e-5, atol=1.e-6)
    torch.testing.assert_close(q.double(), logq.exp(), rtol=2.e-5, atol=1.e-6)
    dd, dlog, _, dm, odds = [(hi-lo)/(2.*eps) for lo, hi in zip(left, right)]
    dm_q = a.summed(w0*logq.exp()*dlog, pixel, count)
    dw_effect = dm-dm_q
    values = dlog[active, labels]
    return dict(surface_log=float(values.mean()), pair_margin=float(odds.mean()),
                depth_tv=float(.5*dd.abs().sum()/count),
                marginal_frozen_weights=float(.5*dm_q.abs().sum()/count),
                marginal_depth_only=float(.5*dw_effect.abs().sum()/count),
                marginal_total=float(.5*dm.abs().sum()/count))
