"""Depth/class association with fixed marginals, used before temporal fusion."""
from typing import NamedTuple

import torch
import torch.nn.functional as F


class Assignment(NamedTuple):
    rank: torch.Tensor   # [BN,D,h,w] centred ordinal depth
    tilt: torch.Tensor   # [BN,C,h,w] centred class preference


def next_surface(x, bins=4):
    """Sum bins d+1 through d+bins, zero outside the measured range.

    Strict exclusion of d matters at sharp first returns. No D x C tensor.
    """
    if bins < 1:
        raise ValueError('Positive window required')
    width = min(bins, x.size(1))
    prefix = x.float().cumsum(1)
    last = prefix[:, -1:].expand(-1, width, -1, -1)
    return torch.cat((prefix[:, width:], last), 1) - prefix


def surface_sides(depth):
    """Positive before the return, negative behind it. Neither is a label."""
    return next_surface(depth) - next_surface(depth.flip(1)).flip(1)


@torch.no_grad()
def ray_support(depth, assignment, sides=None, *, mode='bounded'):
    """Select pooling positions after computing full-resolution ray weights.

    depth and unscaled signed sides are [BN,D,H,W]. Drop only small terms.
    In bounded mode keep the entire ray if more than a tenth of any conditional
    class mass or absolute side mass would be lost. The bound is before grid
    clipping and does not imply a bound on predictions or voxel error.
    """
    p = depth.float()
    if mode == 'depth12':
        # Same point set for the image, hit and direction terms.
        idx = p.topk(min(12, p.size(1)), dim=1, sorted=False).indices
        return torch.zeros_like(p, dtype=torch.bool).scatter_(1, idx, True)
    if mode not in ('joint', 'bounded'):
        raise ValueError('Unknown projection selection')
    side = None if sides is None else sides.abs()
    score = p if side is None else p + .25 * side
    drop = score < 1. / p.size(1)
    if mode == 'bounded':
        # sum_d (drop_d - eps) J(d,c) / q_c = a + b * tilt_c.
        # Evaluate all C inequalities without forming a [BN,D,C,H,W] volume.
        delta = drop.float() - .1
        weight = delta * p
        a = weight.sum(1, keepdim=True)
        b = (weight * assignment.rank).sum(1, keepdim=True)
        safe = (a + b * assignment.tilt).amax(1, keepdim=True) <= 0
        if side is not None:
            safe = safe & ((delta * side).sum(1, keepdim=True) <= 0)
        drop = drop & safe
    return ~drop


def ground_odds(pair, window=21, width=None):
    """Local road vs sidewalk log odds from projected 2D support [B,2,Y,X].

    Equal unit pseudocounts give exactly zero correction with no evidence.
    The input contains unscaled hits, not side codes or class-normalized maps.
    """
    width = window if width is None else width
    if (pair.ndim != 4 or pair.size(1) != 2 or min(window, width) < 1
            or window % 2 == 0 or width % 2 == 0):
        raise ValueError('Expected two ground maps and an odd positive window')
    # Two separable sums, with zero outside the BEV.
    sums = F.avg_pool2d(pair.float(), (1, width), 1, (0, width//2), divisor_override=1)
    sums = F.avg_pool2d(sums, (window, 1), 1, (window//2, 0), divisor_override=1)
    return torch.log1p(sums[:, 0]) - torch.log1p(sums[:, 1])


def ground_context(pair, policy, forward_x=True):
    """nuScenes ego X is forward. The single-camera simulator uses forward Y."""
    if policy == 'context':
        return ground_odds(pair)
    if policy == 'local':
        return ground_odds(pair, 3)
    if policy not in ('along', 'across', 'reverse'):
        raise ValueError('Unknown ground policy')
    along_x = forward_x != (policy == 'across')
    result = ground_odds(pair, 7, 21) if along_x else ground_odds(pair, 21, 7)
    return -result if policy == 'reverse' else result


def ground_labels(labels, margin, odds):
    """Reconsider only the 11/13 decision, leaving every other winner intact."""
    ground = (labels == 11) | (labels == 13)
    winner = 11 + 2 * ((margin.float() + odds) < 0).to(labels.dtype)
    return torch.where(ground, winner, labels)


def compare_ground(logits, labels, odds, grid=None):
    """Apply projected evidence to ground winners without changing forecast inputs."""
    if grid is not None:
        # Use the forecast's static source map, never the vehicle tracks.
        prior = F.grid_sample(odds[:, None], grid.float(), align_corners=False)[:, 0]
        odds = prior.masked_fill((grid.abs() > 1).any(-1), 0.)
    if odds.shape != (logits.size(0), logits.size(2), logits.size(1)):
        raise ValueError('Ground evidence must be [B,Y,X] for [B,X,Y,Z,C] scores')
    margin = logits[..., 11].float() - logits[..., 13].float()
    return ground_labels(labels, margin, odds.transpose(1, 2).unsqueeze(-1))


def surface_amplitude(prior):
    """Smooth square root for the classifier only. Empty stays zero."""
    return (prior.float().clamp_min(0) + 1e-4).sqrt() - .01


def class_surface(prior, *, reference=None):
    """Balance channels over XY while keeping the shape of each hit map.

    The floor bounds the gain at eight for very rare or absent classes.
    Neither the signed side context nor temporal probabilities are scaled.
    """
    p = prior.float()
    # Fixed-gain counterfactuals use the unedited frame as reference.
    source = p if reference is None else reference.float()
    power = source.square().mean((-2, -1), keepdim=True)
    return p * (.08 * torch.rsqrt(power + 1e-4))


def surface_context(prior, passage):
    """Keep hits in one group and directional neighbourhood context in the other.

    Only the auxiliary group can fill a missing column. Preserve the signed
    difference of the two original groups at identical local hit evidence.
    The input prior, matching path and physical hit map are not modified.
    """
    nearby = F.avg_pool2d(prior.float(), 3, stride=1, padding=1, count_include_pad=False)
    context = class_surface(nearby)
    if passage is not None:
        context = context - 2. * passage
    return torch.cat((class_surface(prior), context), 1)


def history_surface(prior, previous, passage=None):
    """Let history suggest a class only in proportion to current ray support.

    The first half is unchanged. The second looks up last frame's nearby class
    mass, but can never introduce a hit at a column with zero current mass.
    Both priors are ego aligned and normalized before sampling.
    """
    hit = class_surface(prior)
    past = F.avg_pool2d(previous.float(), 5, 1, 2, count_include_pad=False)
    support = prior.float().sum(1, keepdim=True).clamp(0., 1.)
    alternative = class_surface(prior + support * past)
    if passage is None:
        return torch.cat((hit, alternative), 1)
    return torch.cat((hit + passage, alternative - passage), 1)


def recover_prior(current, previous, *, limit_drop=True, preserve_mass=True, local=False,
                  source_gain=False):
    """Transfer old class identity, conditioned on current support.

    Both inputs are ego-aligned, nonnegative C-channel BEV hits with column
    sums <= 1. A class that still has an equally strong witness in the
    current scene requests no transfer. A disappearing class may be absent
    for good reason, so past hits cannot create new geometric support.
    With source_gain=True return the balanced classifier feature instead
    of the prior. Conservation holds before applying these class gains.
    """
    if current.shape != previous.shape or current.ndim != 4:
        raise ValueError('Expected aligned B,C,Y,X priors')
    now, old = current.float(), previous.float()
    if local:
        # Each old hit competes with all current witnesses within two BEV cells.
        strongest = F.max_pool2d(now, 5, 1, 2)
        old = (old - strongest).clamp_min(0)
    elif limit_drop:
        peak = old.amax((-2, -1), keepdim=True)
        drop = (peak - now.amax((-2, -1), keepdim=True)).clamp_min(0)
        old = old * (drop / peak.clamp_min(1e-6))
    offered = old.sum(1, keepdim=True).clamp(0., 1.)
    support = now.sum(1, keepdim=True) if preserve_mass else 1.
    if source_gain:
        now, old = class_surface(now), class_surface(old, reference=previous)
    return now * (1. - offered) + support * old


def passage_code(mass, geometry_only=False):
    """Replace 'others' by the total. The omitted value is recoverable."""
    rest = torch.zeros_like(mass[:, 1:]) if geometry_only else mass[:, 1:]
    return torch.cat((mass.sum(1, keepdim=True), rest), 1) / 4.


@torch.no_grad()
def semantic_lag(depth, semantic, regional=False):
    """Estimate distributions over 3x3 source offsets within each camera.

    Depth is ordered, so compare neighbouring CDFs. Class IDs are nominal,
    so compare probability vectors directly. Only common interior edges vote.
    Stop gradients through the shift estimate, never through the observations
    being resampled. A uniform or unsupported signal leaves the prior alone.
    """
    n, _, h, w = depth.shape
    identity = depth.new_zeros(n, 9, dtype=torch.float32)
    identity[:, 4] = 1.
    if min(h, w) < 5:
        return identity[:, :, None, None].expand(-1, -1, h, w) if regional else identity

    def jumps(x):
        corner = x[..., :-1, :-1]
        return torch.stack([(corner - t).square().sum(1)
                            for t in (x[..., 1:, :-1], x[..., :-1, 1:])], dim=1)

    def unit(x):
        return F.normalize(x - x.mean(-1, keepdim=True), dim=-1, eps=1e-6)

    geometry = jumps(depth.float().cumsum(1))[..., 1:-1, 1:-1].flatten(2)
    # unfold only two scalar edge maps, never the depth or class channels.
    classes = F.unfold(jumps(semantic.float()), 3).view(n, 2, 9, -1)
    corr = (unit(geometry)[:, :, None] * unit(classes)).sum(-1).mean(1)
    if regional:
        local = _window_correlation(geometry, classes, h-3, w-3)
        # Shrink the noisy local estimate toward the whole-camera correlation.
        corr = .5 * (corr[:, :, None, None] + F.pad(local, (1, 2, 1, 2), mode='replicate'))
        identity = identity[:, :, None, None]
    weights = (32. * (corr + .05 * identity)).softmax(1)
    return torch.where(corr.amax(1, keepdim=True) > .15, weights, identity)


def _window_correlation(a, b, h, w):
    """Same centered edge statistic in overlapping 17x17 windows."""
    n = a.size(0)
    stats = torch.cat((a, a.square(), b.flatten(1, 2), b.square().flatten(1, 2),
                       (a[:, :, None] * b).flatten(1, 2)), 1).view(n, -1, h, w)
    # Separable box means avoid materialising patches of depth distributions.
    x = F.avg_pool2d(stats, (1, 17), 1, (0, 8), count_include_pad=False)
    x = F.avg_pool2d(x, (17, 1), 1, (8, 0), count_include_pad=False)
    ma, aa, mb, bb, ab = x.split((2, 2, 18, 18, 18), 1)
    def pair(t):
        return t.reshape(n, 2, 9, h, w)
    cov = pair(ab) - ma[:, :, None] * pair(mb)
    var = (aa - ma.square()).clamp_min(0)[:, :, None] * pair((bb - mb.square()).clamp_min(0))
    corr = torch.where(var > 1e-10, cov / var.clamp_min(1e-10).sqrt(), 0.)
    return corr.clamp(-1., 1.).mean(1)


def register_semantics(depth, semantic, mode='register'):
    """Resample each prior before lifting. Return a class distribution per ray."""
    if mode not in ('register', 'regional', 'spatial', 'adaptive', 'align', 'sharpen'):
        raise ValueError('Unknown semantic registration mode')
    q = semantic.float()
    if mode != 'sharpen':
        regional = mode in ('regional', 'spatial', 'adaptive')
        lag = semantic_lag(depth, q, regional=regional)
        n, c, h, w = q.shape
        padded = F.pad(q, (1, 1, 1, 1), mode='replicate')
        if regional:
            tiles = padded.unfold(2, 3, 1).unfold(3, 3, 1)
            kernel = lag.reshape(n, 1, 3, 3, h, w).permute(0, 1, 4, 5, 2, 3)
            q = (tiles * kernel).sum((-1, -2))
        else:
            # Share a kernel across classes, independently for each camera.
            q = F.conv2d(padded.transpose(0, 1), lag.view(n, 1, 3, 3), groups=n).transpose(0, 1)
        # Some convolution backends introduce tiny negative values even
        # with nonnegative inputs. Remove them before computing local means.
        q = q.float().contiguous().clamp_min(0.)
        if mode in ('align', 'spatial'):
            return q / q.sum(1, keepdim=True).clamp_min(1e-12)
    # Invert one local averaging step. Use the positive continuation q^2/m
    # when m > q. It matches 2q-m in value and derivative at m=q and keeps
    # low-probability classes trainable instead of clipping them to zero.
    mean = F.avg_pool2d(q, 3, 1, 1, count_include_pad=False)
    restored = torch.where(q >= mean, 2*q - mean, q.square() / mean.clamp_min(1e-12))
    if mode == 'adaptive':
        # Compare within-ray class variance with squared inter-ray contrast
        # averaged over the two image axes. Only extrapolate excess ambiguity.
        with torch.no_grad():
            def total(x):
                return x.sum((1, 2, 3), keepdim=True)
            uncertainty = total(q * (1 - q))
            contrast = .5 * (total((q[..., 1:] - q[..., :-1]).square()) +
                             total((q[..., 1:, :] - q[..., :-1, :]).square()))
            amount = (uncertainty / contrast.clamp_min(1e-6) - 1.).clamp(0., 1.)
        restored = torch.lerp(q, restored, amount)
    return restored / restored.sum(1, keepdim=True).clamp_min(1e-12)


def _local_moments(depth, semantic, positions):
    """Infer signed class ownership from four adjacent rays in one view.

    a_ij = P(D_j > D_i) - P(D_j < D_i), b_ijc = q_jc - q_ic.
    With two disjoint layers mixed in different proportions, a_ij is
    exactly the change in far mass. Then b_ijc = +/- a_ij for the two
    classes. Their normalized agreement is bounded by 2|ab| <= a²+b².
    No padding votes, hard depth selection or D x C intermediate.
    """
    p, q = depth.float(), semantic.float()
    rank = 2 * p.cumsum(1) - p - 1
    # A pair shares one contribution at both endpoints. Antisymmetry
    # removes the self-comparisons in the difference of depth maps.
    cross = energy = 0.
    slopes = []
    for axis in (-2, -1):
        left, right = (slice(None, -1), slice(1, None))
        i = (..., left, slice(None)) if axis == -2 else (..., left)
        j = (..., right, slice(None)) if axis == -2 else (..., right)
        dp = p[j] - p[i]
        a = ((rank[i] + rank[j]) * dp).sum(1, keepdim=True) * .5
        b = q[j] - q[i]
        # Both signs reverse at the other endpoint, so both sums agree.
        def both(edge):
            pads = (0, 0) if axis == -2 else ()
            return F.pad(edge, pads + (0, 1)) + F.pad(edge, pads + (1, 0))
        cross = cross + both(2 * a * b)
        energy = energy + both(a.square() + b.square())
        if positions:
            # Neighbour comparison changes sign when looking left/up.
            # The corresponding spatial derivative changes sign too.
            slopes.append(both(a.detach()))
    # Near-uniform predictions must not give a strong order to tiny noise.
    # One uniform class share per difference, two differences on four edges.
    preference = cross / (energy + 8. / q.size(1)**2)
    if not positions:
        return preference, None
    # The mean displacement under p is zero. One point per original bin.
    scale = .25 * rank.detach()
    gy, gx = slopes
    return preference, (scale * gx, scale * gy)


def local_order(depth, semantic):
    return _local_moments(depth, semantic, False)[0]


def subcell_preference(depth, semantic):
    """Farther minus nearer probability for a class vs the rest of its cell.

    Inputs [..., sites, bins] and [..., sites, classes] are nonnegative.
    Semantic mass weights sites. Ignore sites with no depth. Within one
    site use the product distribution. The antisymmetric comparison of
    a class with itself vanishes, so one pooled depth CDF suffices.
    """
    if depth.shape[:-1] != semantic.shape[:-1] or depth.ndim < 2:
        raise ValueError('Expected aligned spatial sites for depth and semantics')
    p, q = depth.float(), semantic.float()
    mass = p.sum(-1, keepdim=True)
    p = p / mass.clamp_min(1e-12)
    q = q * (mass > 0)
    q = q / q.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    pooled = (p * q.sum(-1, keepdim=True)).sum(-2)
    rank = 2*pooled.cumsum(-1) - pooled - pooled.sum(-1, keepdim=True)
    site = (p * rank.unsqueeze(-2)).sum(-1, keepdim=True)
    cross = (q * site).sum(-2)
    freq = q.sum(-2)
    denom = freq * (freq.sum(-1, keepdim=True) - freq)
    return torch.where(denom > 1e-7, cross / denom.clamp_min(1e-7), 0.).clamp(-1., 1.)


def spatial_split(depth, semantic, depth_sites, class_sites, *, flip=False):
    """Each site table is [B,4,C,H,W] in raster order, conditioned on its bin.

    Keep the actual coarse predictions unchanged. Estimate which class is
    near from the four sites and place one centroid for each depth bin.
    Reversing only the semantic sites is an inference-time control.
    """
    p, q = depth.float(), semantic.float()
    if (depth_sites.shape != (len(p), 4, *p.shape[1:]) or
            class_sites.shape != (len(q), 4, *q.shape[1:])):
        raise ValueError('Need four spatial probabilities for every depth and class')
    dp, cq = depth_sites.float(), class_sites.float()
    if flip:
        cq = cq.flip(1)

    def sites(x, distribution):
        return (x[:, None] * distribution).permute(0, 3, 4, 1, 2)

    pref = subcell_preference(sites(p, dp), sites(q, cq)).permute(0, 3, 1, 2)
    # At most half a cell of movement; a depth-independent site bias cancels.
    def center(t):
        return .25 * (t - (p*t).sum(1, keepdim=True) / p.sum(1, keepdim=True).clamp_min(1e-12))
    u = dp[:, 1] + dp[:, 3] - dp[:, 0] - dp[:, 2]
    v = dp[:, 2] + dp[:, 3] - dp[:, 0] - dp[:, 1]
    return _split(p, q, pref), (center(u), center(v))


def _side_contrast(x):
    """A probability-weighted zero-mean direction per channel, in image XY."""
    total = x.sum(1, keepdim=True).clamp_min(1e-12)

    def axis(a, b):
        signed = (b-a)/(b+a+1e-6)
        return signed - (x*signed).sum(1, keepdim=True)/total

    # A single shared halo for both axes, without a transposed copy.
    v = F.pad(x, (1, 1, 1, 1), mode='replicate')
    return axis(v[..., 1:-1, :-2], v[..., 1:-1, 2:]), axis(v[..., :-2, 1:-1], v[..., 2:, 1:-1])


@torch.no_grad()
def neighbor_offsets(depth):
    """No fine inputs. Estimate each depth's side from opposing neighbours."""
    return tuple(.25*t for t in _side_contrast(depth.float()))


def directional_split(depth, semantic, sign=1.):
    """Use one common image direction for placement and depth/class ownership.

    The dominant depth contribution to angular spread selects an axis.
    Projecting both sets of centered directions onto it costs O(D+C).
    Rescale the most negative outer product analytically so that the two
    original BEVPool terms describe a nonnegative joint distribution.
    """
    p, q = depth.float(), semantic.float()
    dx, dy = _side_contrast(p)
    sx, sy = _side_contrast(q)
    index = (p*(dx.square()+dy.square())).max(1, keepdim=True).indices
    ax, ay = dx.gather(1, index), dy.gather(1, index)
    inv = torch.rsqrt(ax.square()+ay.square()+1e-5)
    rank = (dx*ax+dy*ay)*inv
    tilt = sign*(sx*ax+sy*ay)*inv
    bound = torch.maximum(-rank.amax(1, True)*tilt.amin(1, True),
                          -rank.amin(1, True)*tilt.amax(1, True))
    # The floor prevents amplification of almost uniform neighbourhoods.
    tilt = (1.-2e-4)*tilt/bound.clamp_min(.15)
    return Assignment(rank, tilt), (.25*dx.detach(), .25*dy.detach())


def ownership_split(depth, semantic, policy, sign=1.):
    """Hold every projected point fixed when changing the class/depth pairing."""
    if policy == 'directional':
        return directional_split(depth, semantic, sign)
    if policy == 'ordered':
        return local_split(depth, semantic, sign), neighbor_offsets(depth)
    raise ValueError('Unknown ownership rule')


def subcell_split(depth, semantic, sign=1.):
    """Share one neighbourhood comparison for class and angular assignment."""
    preference, offsets = _local_moments(depth, semantic, True)
    return _split(depth, semantic, sign * preference), offsets


@torch.no_grad()
def place_within_cell(points, offsets):
    """Shift along the calibrated image axes in fractions of one feature cell.

    A pinhole frustum is affine in (u,v) at each depth, also after BDA.
    The downstream floor operation has no useful coordinate derivative.
    """
    b, n, d, h, w, _ = points.shape
    dx, dy = (x.reshape(b, n, d, h, w, 1).to(points) for x in offsets)
    origin = points[..., 0, 0, :]
    du = (points[..., 0, -1, :] - origin) / max(1, w - 1)
    dv = (points[..., -1, 0, :] - origin) / max(1, h - 1)
    moved = torch.addcmul(points, dx, du[..., None, None, :])
    return moved.addcmul_(dy, dv[..., None, None, :])


def ordered_split(depth, semantic, order):
    """Match near/far semantic mass to ordered depth bins in O(C + D).

    Let s[c] be the probability that class c belongs on the far side,
    b = E_q[s] the far mass, and f[d] the far share of depth bin d.
    The conditional class probabilities are
        q[c] * (f[d] s[c]/b + (1-f[d]) (1-s[c])/(1-b)).
    Subtracting q[c] leaves one separable correction, so the original
    two pooling calls and all consumers of Assignment can be reused.
    """
    return _split(depth, semantic, order.float().tanh())


def local_split(depth, semantic, sign=1.):
    """No learned order head. Preserve the existing separable pooling API."""
    return _split(depth, semantic, sign * local_order(depth, semantic))


def _split(depth, semantic, preference):
    p, q = depth.float(), semantic.float()
    # Normalize in fp32 even when the softmax was computed in mixed precision.
    p = p / p.sum(1, keepdim=True).clamp_min(1e-12)
    # Signed coordinates u = 2s-1, m = 2b-1. Keep both sides nonempty.
    u = (1 - 2e-4) * preference
    m = (q * u).sum(1, keepdim=True) / q.sum(1, keepdim=True).clamp_min(1e-12)
    var = 1 - m.square()
    # Plackett copula of depth CDF and near mass (1-b), odds ratio 100.
    # Rationalize its secant across a bin to get 2f-1 without dividing
    # by tiny bin probabilities or taking a hard quantile's gradient.
    e = 1. / (100. - 1.)
    hi = p.cumsum(1) - .5 + (.5 + e) * m
    lo = hi - p
    z = e * (1 + e) * var
    signed = (hi + lo) / ((hi.square() + z).sqrt() + (lo.square() + z).sqrt())
    return Assignment(signed - m, (u - m) / var)


def couple(depth, semantic, order):
    """J(d,c) = p(d) q(c) (1 + rank(d) tilt(c)), without a D x C volume.

    The expected sign of comparing d with a second draw from p is centred
    under p. Centre the bounded preference under q too. Both factors have
    absolute value <= 1. This preserves each marginal *before* grid clipping.
    """
    p = depth.float()
    rank = (2 * p.cumsum(1) - p - 1).clamp(-1, 1)
    bounded = order.float().tanh()
    mean = (semantic.float() * bounded).sum(1, keepdim=True)
    return Assignment(rank, (bounded - mean) / (1 + mean.abs()))


def conditional_logits(seg, assignment, bins):
    """Read only the labelled depths. Unknown bins retain the image prior."""
    ranks = assignment.rank
    bins = bins.reshape(len(seg), 1, *seg.shape[-2:]).long()
    valid = (bins >= 0) & (bins < ranks.size(1))
    rank = ranks.gather(1, bins.masked_fill(~valid, 0)) * valid
    return seg.float() + (1 + rank * assignment.tilt).clamp_min(1e-6).log()


def mixed_depth(target, pairs):
    """Each annotated endpoint receives one vote in a mixed feature patch."""
    near, far, _, _ = pairs.reshape(-1, 4).long().unbind(-1)
    valid = (near >= 0) & (far > near) & (far < target.size(1))
    # Retain the original depth target if the z-buffer does not agree.
    valid &= target.gather(1, near.clamp(0, target.size(1)-1)[:, None])[:, 0] > 0
    vote = .5 * valid.to(target.dtype)[:, None]
    return (target * (1 - vote)).scatter_add(1, far.masked_fill(~valid, 0)[:, None], vote)


def surface_depth_targets(counts, pairs, mode='regions'):
    """Distribute the two semantic votes over actual returns on either side.

    Each patch contains one nearest hit per observed pixel. The first
    different class at a farther depth starts the second interval. Unknown
    primary labels keep the original nearest hit. Empty patches stay empty.
    """
    counts = counts.float()
    near, far, cls, _ = pairs.reshape(-1, 4).long().unbind(1)
    if counts.ndim != 2 or len(counts) != len(near):
        raise ValueError('Expected one pair per depth histogram')
    present = counts > 0
    first = present.long().argmax(1)
    nearest = torch.zeros_like(counts).scatter_(1, first[:, None], 1.) * present.any(1, keepdim=True)
    if mode == 'pairs':
        return mixed_depth(nearest, pairs)
    if mode not in ('regions', 'returns'):
        raise ValueError('Unknown depth target')
    valid = (near == first) & present.any(1)
    def normalized(x):
        return x / x.sum(1, keepdim=True).clamp_min(1)
    target = normalized(counts)
    if mode == 'regions':
        two = (far > near) & (far < counts.size(1)) & (cls >= 0) & (cls < 17)
        two &= present.gather(1, far.clamp(0, counts.size(1)-1)[:, None])[:, 0]
        left = counts * (torch.arange(counts.size(1), device=counts.device) < far[:, None])
        split = .5 * (normalized(left) + normalized(counts-left))
        target = torch.where(two[:, None], split, target)
    return torch.where(valid[:, None], target, nearest)


def patch_depth_counts(depth, stride, bounds, bins):
    """Histogram the existing z-buffer without a pixel x depth tensor."""
    lo, hi, step = bounds
    b, n, h, w = depth.shape
    if h % stride or w % stride:
        raise ValueError('Stride must divide the depth image')
    rows = depth.reshape(b*n, h//stride, stride, w//stride, stride).transpose(2, 3)
    z = rows.reshape(-1, stride*stride).float()
    d = ((z-lo)/step).floor().long()
    valid = (z >= lo) & (z < hi) & (d >= 0) & (d < bins)
    return z.new_zeros(len(d), bins).scatter_add_(1, d.clamp(0, bins-1), valid.float())


def gather_voxels(logits, index):
    flat = logits.flatten(1, 3)
    ids = index.long().reshape(len(logits), -1).clamp(0, flat.size(1)-1)
    return flat.gather(1, ids[..., None].expand(-1, -1, flat.size(-1))).float()


def _margin(scores, label, other):
    y = label.clamp(0, 17).long()[..., None]
    alt = other.clamp(0, 17).long()[..., None]
    return (scores.gather(-1, y) - scores.gather(-1, alt)).squeeze(-1)


def boundary_objective(near_logits, far_logits, volume, surface, index, pairs, free):
    """Test the measured assignment against swapping its labels.

    Each pair compares the same two classes and locations. Class frequency
    and a class-independent depth bias cancel in the odds. A second,
    geometric comparison uses GT-confirmed free probes before the hit.
    """
    b = len(volume)
    y = surface.reshape(b, -1).long()
    far_bin, other, far_idx = pairs.reshape(b, -1, 4).long()[..., 1:].unbind(-1)
    valid = (index.reshape(b, -1) >= 0) & (y >= 0) & (y < 17)
    mask = valid & (far_bin >= 0) & (far_idx >= 0) & (other >= 0) & (other < 17) & (y != other)
    # Unknown labels are never indexed as classes.
    y = y.masked_fill(~valid, 0)
    other = other.masked_fill(~mask, 0)
    def patches(t):
        return t.permute(0, 2, 3, 1).reshape(b, -1, 17)
    a = gather_voxels(volume, index)
    z = gather_voxels(volume, far_idx)
    m2 = _margin(patches(near_logits), y, other) + _margin(patches(far_logits), other, y)
    m3 = _margin(a, y, other) + _margin(z, other, y)
    pair_count = mask.sum().float()
    order = ((F.softplus(-m2) + F.softplus(-m3)) * mask).sum() * .5
    # The current surface should be more occupied than measured empty
    # points, even when both locations have the same category prior.
    free = free.reshape(b, y.size(1), -1)
    valid_free = (free >= 0) & valid[..., None]
    empty = gather_voxels(volume, free).reshape(*free.shape, 18)
    free_label = torch.full_like(y, 17)
    pos = _margin(a, y, free_label)
    neg = _margin(empty, y[..., None], free_label[..., None])
    geometry = (F.softplus(neg - pos[..., None]) * valid_free).sum()
    n = valid_free.sum().float()
    # A singleton pair has the same denominator floor as one image.
    loss = (order / pair_count.clamp_min(b) + geometry / n.clamp_min(b))
    loss = loss / ((pair_count > 0).float() + (n > 0).float()).clamp_min(1)
    metrics = dict(surface_pairs=pair_count.detach(), free_pairs=n.detach(),
                   ray_order_correct=((m2.detach() > 0) & mask).sum().float(),
                   voxel_order_correct=((m3.detach() > 0) & mask).sum().float())
    return loss, metrics


def project_future(grad, ids, labels):
    """Minimum local change enforcing g_true <= g_free for gradient descent.

    ids are unique flattened [B,X,Y,Z] indices. Preserve the gradient sum,
    other classes and all unprotected sites. Never mutate the caller's grad.
    """
    fg = ids * 18 + labels
    bg = ids * 18 + 17
    g = grad.reshape(-1)
    excess = .5 * (g[fg] - g[bg]).clamp_min(0)
    out = g.clone()
    out[fg] = g[fg] - excess
    out[bg] = g[bg] + excess
    return out.reshape_as(grad)


def forecast_source(logits, image_scores, labels, indices, gt, visible, audit=None):
    """Protect only confirmed, currently correct image/voxel surface hits.

    This view is consumed solely by the future classifier. Current losses
    and gradients into the trajectory and residual paths are unchanged.
    """
    b = len(logits)
    with torch.no_grad():
        index = indices.reshape(b, -1).long()
        y = labels.reshape(b, -1).long()
        count = gt[0].numel()
        valid = (index >= 0) & (index < count) & (y >= 0) & (y < 17)
        ids = index.clamp(0, count-1) + torch.arange(b, device=index.device)[:, None] * count
        valid &= visible.reshape(-1).bool()[ids] & (gt.reshape(-1)[ids] == y)
        top = image_scores.detach().topk(2, dim=1).values
        valid &= (top[:, 0] > top[:, 1]).reshape(b, -1)
        valid &= image_scores.argmax(1).reshape(b, -1) == y
        valid &= gather_voxels(logits, index).argmax(-1) == y
        ids = ids[valid].unique()
        y = gt.reshape(-1)[ids].long()
    source = logits.view_as(logits)
    if source.requires_grad:
        def protect(g):
            if audit is not None:
                rows = g.reshape(-1, 18)[ids]
                conflict = rows.gather(1, y[:, None]).squeeze(-1) > rows[:, 17]
                audit.update(protected=ids.numel(), conflicts=conflict.sum().detach())
            return project_future(g, ids, y)
        source.register_hook(protect)
    return source, ids.numel()
