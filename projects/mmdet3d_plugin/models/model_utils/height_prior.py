"""Per-frame, leave-one-camera-out semantic height evidence before BEVPool."""
import torch
import torch.nn.functional as F


def other_views(depth, semantic, indices, valid, levels):
    """Estimate conditional class height profiles from OTHER views of the frame.

    Collapse depth -> height first. The largest intermediate is one scalar
    per frustum point, never a depth x pixel x class volume. Stop gradients
    only through reference statistics, not through the query distribution.
    """
    b, n, d, h, w = depth.shape
    with torch.no_grad():
        mass = depth.new_zeros((b, n, levels, h, w))
        mass.scatter_add_(2, indices, depth * valid)
        support = semantic.square().flatten(3) @ mass.flatten(3).transpose(-1, -2)
        support = (support.sum(1, keepdim=True) - support).clamp_min(0.)
        # Smooth one height level on either side. A feature cell covers
        # several physical heights, particularly for distant observations.
        hist = F.avg_pool1d(support.reshape(-1, 1, levels), 3, stride=1,
                            padding=1, count_include_pad=False).reshape_as(support)
        peak = hist.amax(-1, keepdim=True)
        # Empty, low-support or height-independent classes contribute little.
        # Normalize by a peak plus one effective observation for shrinkage.
        # A road supplies a narrow vertical reference, a facade may span
        # the entire scene. Only trust a class if more than half its mass
        # fits into a three-level band. Suppress boundary padding bias.
        band = 3 * F.avg_pool1d(support.reshape(-1, 1, levels), 3, stride=1,
                                 padding=1).reshape_as(support)
        concentration = band.amax(-1, keepdim=True) / support.sum(-1, keepdim=True).clamp_min(1.)
        reliability = (2 * concentration - 1).clamp(0., 1.)
        return reliability * (hist - hist.mean(-1, keepdim=True)) / (peak + 1.)


def height_posterior(depth, sem_prob, z, bounds, strength, levels=16, anonymous=False, all_classes=False):
    """Calibrate P(depth | pixel) by how plausible its height is for that class.

    All cameras in a batch item must share an ego reference. Bounds are in
    metres. Probabilities outside the measured height interval are neutral.
    """
    b, n, d, h, w = z.shape
    if n == 1 or not strength:
        return depth
    if sem_prob.size(1) != 17:
        raise ValueError('Expected the nuScenes 17 non-free prior classes')
    prior = depth.float().reshape(b, n, d, h, w)
    selected = sem_prob if all_classes else sem_prob[:, 11:17]
    static = selected.float().reshape(b, n, -1, h, w)
    if anonymous:
        # Same static foreground probability but no class distinctions.
        static = static.sum(2, keepdim=True)
    index = ((z.float() - bounds[0]) * (levels / (bounds[1] - bounds[0]))).floor().long()
    valid = (index >= 0) & (index < levels)
    index = index.clamp(0, levels - 1)
    profiles = other_views(prior, static, index, valid, levels)
    # Per-query semantic probabilities select a blend, no hard class argmax.
    scores = profiles.transpose(-1, -2) @ static.flatten(3)
    votes = scores.reshape(b, n, levels, h, w).gather(2, index)
    # Multiplicative update preserves zeros, the categorical sum, and the
    # original ranking among depths that fall into the same height level.
    weighted = prior * (strength * votes * valid).exp()
    posterior = weighted / weighted.sum(2, keepdim=True).clamp_min(1.e-12)
    return posterior.reshape_as(depth).to(depth)
