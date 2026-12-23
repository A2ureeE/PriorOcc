"""Recover class information lost by collapsing height into a BEV column."""
import torch


def sparse_height_mass(points, depth, semantic, column, grid, levels, association=None):
    """Gather a bounded number of high-mass samples from each key-frame ray.

    points: [B,N,D,h,w,3] in augmented ego metres, before BEV pooling.
    Output indices flatten [B,X,Y,Z]; column is [B,C,Y,X]. Keep posterior
    mass unnormalised after selection. Diffuse ray tails cannot vote as a
    full surface. Only integer bin membership and top-k indices are discrete.
    """
    b, n, d, h, w, _ = points.shape
    _, classes, ny, nx = column.shape
    if classes != 17 or semantic.shape != (b*n, classes, h, w):
        raise ValueError('Expected one 17-class distribution per camera ray')
    k = min(4, d)
    prob, idx = depth.float().reshape(b, n, d, h, w).topk(k, dim=2)
    xyz = points.gather(2, idx[..., None].expand(-1, -1, -1, -1, -1, 3))
    lower = xyz.new_tensor([grid[t][0] for t in 'xyz'])
    step = xyz.new_tensor([grid['x'][2], grid['y'][2],
                           (grid['z'][1] - grid['z'][0]) / levels])
    x, y, z = ((xyz - lower) / step).floor().long().unbind(-1)
    valid = (x >= 0) & (x < nx) & (y >= 0) & (y < ny) & (z >= 0) & (z < levels)
    batch = torch.arange(b, device=points.device).view(b, 1, 1, 1, 1)
    ids = (((batch * nx + x) * ny + y) * levels + z).masked_fill(~valid, 0)
    ids, inverse = torch.unique(ids.flatten(), return_inverse=True)
    rays = semantic.float().permute(0, 2, 3, 1).reshape(b, n, 1, h, w, classes)
    if association is not None:
        rank = association.rank.reshape(b, n, d, h, w).gather(2, idx)
        tilt = association.tilt.permute(0, 2, 3, 1).reshape(b, n, 1, h, w, classes)
        rays = rays * (1 + rank[..., None] * tilt)
    # Remove the depth noise floor. A uniform ray has no resolved surface.
    weights = (prob - 1. / d).clamp_min(0) * valid
    evidence = (rays * weights[..., None]).reshape(-1, classes)
    pooled = evidence.new_zeros(ids.numel(), classes).index_add(0, inverse, evidence)
    return ids, pooled


def height_contrast(points, depth, semantic, column, grid, levels, association=None):
    """Contrast each supported height with its pooled semantic column."""
    ids, pooled = sparse_height_mass(points, depth, semantic, column, grid, levels, association)
    classes = pooled.size(1)
    total = pooled.sum(1, keepdim=True)
    local = pooled / total.clamp_min(1e-6)
    col = ids // levels
    base = column.permute(0, 3, 2, 1).reshape(-1, classes).index_select(0, col).float()
    mass = base.sum(1, keepdim=True)
    base = base / mass.clamp_min(1e-6)
    # Smoothed log likelihood ratio. If class and height are independent,
    # the contribution vanishes. Shrink weak, ambiguous or unobserved votes.
    contrast = torch.log1p(classes * local) - torch.log1p(classes * base)
    peaks = local.topk(2, dim=1).values
    trust = (peaks[:, :1] - peaks[:, 1:]) * total / (1 + total)
    return ids, contrast * trust * (mass > 0)


def swap_heights(evidence, levels):
    """Evaluation control: reverse supported heights within each XY column.

    Singletons, per-column class totals and support locations are preserved.
    Indices are sorted and unique as returned by height_contrast.
    """
    ids, value = evidence
    _, count = torch.unique_consecutive(ids // levels, return_counts=True)
    stop = count.cumsum(0)
    reverse = (2 * stop - count - 1).repeat_interleave(count) - torch.arange(
        ids.numel(), device=ids.device)
    return ids, value.index_select(0, reverse)


def reclassify(logits, evidence, gain, labels_only=None):
    """Re-rank occupied classes without moving the occupied/free decision."""
    if evidence is None:
        return logits
    ids, contrast = evidence
    flat = logits.reshape(-1, 18)
    selected = flat.index_select(0, ids)
    occupied = selected[:, :-1].float()
    delta = contrast * gain.tanh()
    candidate = occupied + delta
    # Anchor the winning score, even when its class changes. At zero gain
    # the original logits are bitwise preserved at initialization.
    peak = occupied.amax(1, keepdim=True)
    best = candidate.amax(1, keepdim=True)
    adjusted = torch.where(candidate == best, peak, candidate + (peak - best))
    updated = torch.cat((adjusted.to(logits), selected[:, -1:]), dim=1)
    if labels_only is not None:
        labels = updated.argmax(-1).to(labels_only)
        return labels_only.flatten().index_copy(0, ids, labels).view_as(labels_only)
    return flat.index_copy(0, ids, updated).view_as(logits)


def semantic_overlap(logits, labels, visible):
    """Macro log soft-IoU for present non-free classes, current frame only.

    Free voxels count towards predicted mass. Unknown / invisible voxels
    contribute nothing. Avoid a full one-hot 3D target and per-class scans.
    """
    scores = logits.reshape(-1, 18).float()
    gt = labels.reshape(-1).long()
    seen = visible.reshape(-1).bool() & (gt >= 0) & (gt < 18)
    gt = gt.masked_fill(~seen, 17)
    prob = scores.softmax(-1)
    hit = prob.gather(1, gt[:, None]).squeeze(1)
    inter = prob.new_zeros(18).scatter_add(0, gt, hit * seen)
    count = prob.new_zeros(18).scatter_add(0, gt, seen.float())
    predicted = seen.float() @ prob
    union = (predicted + count - inter).clamp_min(0)
    active = count[:17] > 0
    terms = (torch.log1p(union) - torch.log1p(inter))[:17]
    return (terms * active).sum() / active.sum().clamp_min(1)
