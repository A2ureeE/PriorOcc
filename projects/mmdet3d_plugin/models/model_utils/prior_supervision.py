"""Training constraints on existing PriorOcc projections, no learned heads."""
import torch
import torch.nn.functional as F


MOBILE = (2, 3, 4, 5, 6, 7, 9, 10)
STATIC = (11, 12, 13, 14, 15, 16)


def correspondence_weights(patch, depth, label, patches, bins, classes=17):
    """Empirical P(c|d,patch) / P(c|patch), normalized per patch.

    Only occupied keys are counted. There is no patches x bins x classes
    tensor. A class occupying one distinct layer can earn a full vote even
    when it has very few pixels. Coincident classes retain their proportions.
    """
    def multiplicity(key):
        _, inverse, count = torch.unique(key, return_inverse=True, return_counts=True)
        return count[inverse].float()
    depth_key = patch * bins + depth
    w = multiplicity(depth_key * classes + label) / (
        multiplicity(depth_key) * multiplicity(patch * classes + label))
    norm = w.new_zeros(patches).scatter_add_(0, patch, w)
    return w / norm[patch].clamp_min(1e-12)


def focus_nll(nll):
    """Focal modulation in fp32, including gradients through confidence."""
    return nll * torch.expm1(-nll).square()


def linked_surfaces(seg, assignment, volume, labels, visible, links, uniform=False):
    """Sparse training correspondence from individual camera pixels to XYZ.

    Return the within-patch image losses and the class-balanced joint loss
    at the very same measured points. The weaker view receives the larger
    derivative through the harmonic mean. This does not alter inference.
    """
    b, n, ih, iw = links.shape
    bn, classes, h, w = seg.shape
    bins = assignment.rank.size(1)
    if bn != b*n or ih % h or iw % w or classes != 17 or len(volume) != b:
        raise ValueError('Unaligned pixel, view or class dimensions')
    camera, y, x = torch.where(links.reshape(bn, ih, iw) >= 0)
    code = links.reshape(bn, ih, iw)[camera, y, x].long()
    scene, xyz = camera // n, code // bins
    target = labels.reshape(b, -1)[scene, xyz].long()
    valid = visible.reshape(b, -1)[scene, xyz].bool() & (target >= 0) & (target < classes)
    camera, y, x, scene, xyz, target, d = [a[valid] for a in (camera, y, x, scene, xyz, target, code % bins)]
    y, x = y // (ih//h), x // (iw//w)
    cell = (camera*h + y)*w + x
    if uniform:
        weight = torch.bincount(cell, minlength=bn*h*w)[cell].float().reciprocal()
    else:
        weight = correspondence_weights(cell, d, target, bn*h*w, bins, classes)
    rank = assignment.rank[camera, d, y, x]
    tilt = assignment.tilt.permute(0, 2, 3, 1)[camera, y, x]
    image = seg.permute(0, 2, 3, 1)[camera, y, x].float()
    conditional = image + (1 + rank[:, None] * tilt).clamp_min(1e-6).log()
    im = F.cross_entropy(conditional.float(), target, reduction='none')
    voxel = volume.flatten(1, 3)[scene, xyz].float()
    vol = F.cross_entropy(voxel, target, reduction='none')
    joint = focus_nll(torch.logaddexp(im, vol) - 0.6931471805599453)
    total = weight.new_zeros(classes).scatter_add_(0, target, weight)
    loss = joint.new_zeros(classes).scatter_add_(0, target, weight * joint)
    joint_loss = (loss / total.clamp_min(1e-8)).sum() / (total > 0).sum().clamp_min(1)
    values = im.new_zeros(bn*h*w).scatter_add_(0, cell, weight * focus_nll(im))
    active = torch.zeros_like(values, dtype=torch.bool)
    active[cell] = True
    return (values.view(bn, h, w), active.view(bn, h, w)), joint_loss


def surface_ce(seg, surface, pseudo, pseudo_weight=0.25, second=None, linked=None):
    """Use the nearest measured label, falling back to a weak teacher.

    Average pseudo-label CE inside each unanchored patch. Work at feature
    resolution so a nearby foreground return cannot be overruled by a large
    background region. The legacy PNGs conflate signs/lights with cones and
    trains with trailers. Only measured labels can supervise classes 8/9.
    """
    n, c, h, w = seg.shape
    surface = surface.reshape(n, h, w).long()
    target = pseudo.reshape(n, *pseudo.shape[-2:]).long()
    ih, iw = target.shape[-2:]
    if ih % h or iw % w:
        raise ValueError('Expected an integer number of pixels per patch')
    target = target.view(n, h, ih // h, w, iw // w).permute(
        0, 1, 3, 2, 4).reshape(n, h, w, -1)
    valid = (target >= 0) & (target < c) & (target != 8) & (target != 9)
    logp = seg.float().log_softmax(1).permute(0, 2, 3, 1)
    measured = surface != 255
    gt_ce = -logp.gather(-1, surface.masked_fill(~measured, 0)[..., None])[..., 0]
    if second is not None:
        farther, label = second
        label = label.reshape_as(surface).long()
        paired = measured & (label >= 0) & (label < c)
        far_logp = farther.float().log_softmax(1).permute(0, 2, 3, 1)
        far_ce = -far_logp.gather(-1, label.masked_fill(~paired, 0)[..., None])[..., 0]
        gt_ce = torch.where(paired, .5 * (gt_ce + far_ce), gt_ce)
    if linked is not None:
        value, active = linked
        measured = measured | active
        gt_ce = torch.where(active, value, gt_ce)
    weak_ce = -logp.gather(-1, target.masked_fill(~valid, 0))
    # Normalize by patch area, so one valid pseudo pixel is not a full vote.
    weak_ce = (weak_ce * valid).mean(-1)
    supported = measured | valid.any(-1)
    loss = torch.where(measured, gt_ce, pseudo_weight * weak_ce)
    return loss.sum() / supported.sum().clamp_min(1)


@torch.no_grad()
def mobile_columns(labels, mask, categories=MOBILE):
    """XYZ labels -> class presence at any visible Z in each YX column."""
    mask = mask.bool() & (labels >= 0) & (labels < 18)
    safe = labels.long().masked_fill(~mask, 17)
    columns = torch.zeros((*safe.shape[:3], 18), device=labels.device)
    columns.scatter_(-1, safe, 1.)
    return columns[..., list(categories)].permute(0, 3, 2, 1), mask.bool().any(-1).transpose(1, 2)


def alignment_loss(evidence, target, visible, present, scales=(2, 8)):
    """Class-balanced soft Dice at two scales, masking invisible columns."""
    # A class must be annotated in both frames to supervise transport.
    active = present & target.bool().flatten(2).any(-1)
    evidence = evidence * visible[:, None]
    total = 0.
    for scale in scales:
        a = F.max_pool2d(evidence, scale, ceil_mode=True).flatten(2)
        b = F.max_pool2d(target, scale, ceil_mode=True).flatten(2)
        score = 2 * (a * b).sum(-1) / (
            a.square().sum(-1) + b.square().sum(-1)).clamp_min(1e-6)
        total = total + ((1 - score) * active).sum()
    return total / (len(scales) * active.sum().clamp_min(1))


def soft_support(x):
    """A triangular window extends small-object support 16 cells in each axis.

    Two separable box filters. Apply *before* sampling: blurring after a
    missed lookup cannot restore the gradient of a locally empty source.
    """
    for _ in range(2):
        x = F.avg_pool2d(x, (1, 17), stride=1, padding=(0, 8))
        x = F.avg_pool2d(x, (17, 1), stride=1, padding=(8, 0))
    return x


def transport_loss(key, grid, labels, mask, present, categories=MOBILE):
    """Only the backward grid can improve alignment via this loss.

    The normal future CE still updates the entire model. Detaching this one
    copy prevents the auxiliary objective painting future objects into t=0.
    """
    def warp(x):
        if grid.ndim == 5:
            return F.grid_sample(x.flatten(0, 1)[:, None], grid.flatten(0, 1).float(),
                                 align_corners=False, padding_mode='zeros').reshape_as(x)
        return F.grid_sample(x, grid.float(), align_corners=False,
                             padding_mode='zeros')

    target, visible = mobile_columns(labels, mask, categories)
    source = key.detach()
    fine = alignment_loss(warp(source), target, visible, present, scales=(2,))
    broad = alignment_loss(warp(soft_support(source)), soft_support(target) * visible[:, None],
                           visible, present, scales=(2,))
    return (fine + broad) * .5


def static_surface_loss(seg, logits, surface, indices, categories=STATIC):
    """Class-balanced joint supervision at sparse measured XYZ anchors.

    Use log-mean-exp of the two negative log probabilities. This is minus
    log of the harmonic mean of the probabilities assigned to the true label.
    Its gradient favors the less accurate view, without treating either as GT.
    """
    b = logits.size(0)
    img = seg.permute(0, 2, 3, 1).reshape(b, -1, seg.size(1))
    labels = surface.reshape(b, -1).long()
    idx = indices.reshape(b, -1).long()
    if img.shape[:2] != labels.shape or labels.shape != idx.shape:
        raise ValueError('Each feature patch needs one surface label and one XYZ index')
    valid = (idx >= 0) & (labels >= categories[0]) & (labels <= categories[-1])
    xyz = logits.flatten(1, 3)
    safe = idx.masked_fill(~valid, 0)
    voxel = xyz.gather(1, safe[..., None].expand(-1, -1, logits.size(-1)))
    label = labels.masked_fill(~valid, 0)[..., None]
    im = -img.float().log_softmax(-1).gather(-1, label)
    vol = -voxel.float().log_softmax(-1).gather(-1, label)
    joint = torch.logaddexp(im, vol).squeeze(-1) - 0.6931471805599453
    membership = (labels[..., None] == labels.new_tensor(categories)) & valid[..., None]
    counts = membership.sum((0, 1))
    losses = (joint[..., None] * membership).sum((0, 1)) / counts.clamp_min(1)
    return losses.sum() / (counts > 0).sum().clamp_min(1)


def surface_guards(seg, logits, labels, visible, surface, indices, free_indices,
                   hole_weight, free_weight):
    """Train only on visible, GT-confirmed errors near measured surfaces.

    The 2D top-two margin gates supervision without receiving a gradient.
    Count candidate sites before weighting so weak evidence remains weak.
    No gradient reaches adjacent voxels via the discrete mining decisions.
    """
    b, x, y, z, c = logits.shape
    if c != 18 or seg.size(1) != 17 or labels.shape != logits.shape[:-1]:
        raise ValueError('Expected Occ3D XYZ labels and 17 non-free prior channels')
    vol = logits.flatten(1, 3)
    gt = labels.reshape(b, -1).long()
    seen = visible.reshape(b, -1).bool()
    cls = surface.reshape(b, -1).long()
    anchor = indices.reshape(b, -1).long()
    img = seg.detach().permute(0, 2, 3, 1).reshape(b, -1, 17)
    if cls.shape != anchor.shape or img.shape[:2] != cls.shape:
        raise ValueError('Measured surfaces must match the feature grid')
    with torch.no_grad():
        prob, ids = img.float().softmax(-1).topk(2, dim=-1)
        margin = prob[..., 0] - prob[..., 1]
        valid = (anchor >= 0) & (anchor < gt.size(1)) & (cls == ids[..., 0]) & (margin > 0)
        a = anchor.masked_fill(~valid, 0)
        valid &= seen.gather(1, a) & (gt.gather(1, a) == cls)

    results = {}

    def penalize(key, index, mask, weight):
        # Gather only sparse candidates. No second dense softmax over XYZ.
        target = gt.gather(1, index).masked_fill(~mask, 0)
        pred = vol.gather(1, index[..., None].expand(-1, -1, c))
        loss = F.cross_entropy(pred.float().transpose(1, 2), target, reduction='none')
        count = mask.sum().float()
        results[key + '_support'] = count
        results['loss_' + key] = weight * (loss * mask * margin.repeat_interleave(
            index.size(1) // a.size(1), dim=1)).sum() / count.clamp_min(16.)

    if hole_weight:
        # At least one side is anchored to a measured point. Check each axis
        # explicitly so a flattened row or height boundary cannot wrap around.
        with torch.no_grad():
            step = a.new_tensor([y*z, -y*z, z, -z, 1, -1])
            i, j, k = a // (y*z), (a // z) % y, a % z
            inside = torch.stack([i+2 < x, i >= 2, j+2 < y, j >= 2,
                                  k+2 < z, k >= 2], -1)
            mid = (a[..., None] + step).masked_fill(~inside, 0).flatten(1)
            end = (a[..., None] + 2*step).masked_fill(~inside, 0).flatten(1)
            pred = vol.detach().argmax(-1)
            start = valid & (cls >= STATIC[0]) & (cls <= STATIC[-1]) & (
                pred.gather(1, a) == cls)
            mask = (inside & start[..., None]).flatten(1)
            target = cls.repeat_interleave(6, dim=1)
            for idx in (mid, end):
                mask &= seen.gather(1, idx) & (gt.gather(1, idx) == target)
            mask &= (pred.gather(1, end) == target) & (pred.gather(1, mid) == 17)
        penalize('hole', mid, mask, hole_weight)
    if free_weight:
        if free_indices is None or free_indices.shape[:-1] != indices.shape:
            raise ValueError('Free-space training needs gt_free_index from the LiDAR pipeline')
        probes = free_indices.flatten(1).long()
        mask = (probes >= 0) & (probes < gt.size(1))
        idx = probes.masked_fill(~mask, 0)
        mask &= valid.repeat_interleave(free_indices.size(-1), dim=1)
        mask &= seen.gather(1, idx) & (gt.gather(1, idx) == 17)
        penalize('free', idx, mask, free_weight)
    return results
