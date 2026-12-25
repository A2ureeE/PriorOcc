"""Ground-class queries for an existing depth distribution and image classifier."""
import torch
import torch.nn.functional as F


def query_ground(semantic, depth, contrast, grid, *, use_depth=True, saturate=True):
    """Read ground evidence at projected BEV points in normalized (u, v, depth).

    semantic and depth are probabilities in [N,C,H,W]. contrast has one
    signed score per image subrow in [N,R,H,W], positive for sidewalk.
    grid uses align_corners=False, with depth coordinates at bin centres.
    Returns four classifier features, never physical occupancy probabilities.
    """
    n, rows, h, w = contrast.shape
    if semantic.shape != (n, 17, h, w) or depth.shape[0] != n or depth.shape[2:] != (h, w):
        raise ValueError('Incompatible camera grids')
    if grid.ndim != 4 or grid.shape[-1] != 3 or grid.shape[0] != n:
        raise ValueError('Expected a grid of projected points per camera')
    grid = grid.float()
    phase = contrast.float().permute(0, 2, 1, 3).reshape(n, 1, h*rows, w)
    def sample(z):
        return F.grid_sample(z.float(), grid[..., :2], align_corners=False)
    ground = sample(semantic[:, 11:15])
    fraction = .5 + .5*sample(phase).clamp(-1., 1.)
    pair = ground[:, 0:1]+ground[:, 2:3]
    votes = torch.cat((pair*(1-fraction), ground[:, 1:2], pair*fraction, ground[:, 3:4]), 1)
    if use_depth:
        mass = F.grid_sample(depth.float().unsqueeze(1), grid.unsqueeze(1), align_corners=False)
        votes = votes * mass.squeeze(2)
    if saturate:
        votes = votes / (votes.sum(1, keepdim=True)+.01)
    return votes


def grouped_logits(hidden, weight, bias, rows=8):
    """Factor a pointwise 17-class classifier without changing its parameters.

    The two ground logits are sums of partial dot products. Their per-group
    difference times R, with the original bias, is a vertical row margin.
    Its mean is exactly the original sidewalk minus road logit (up to roundoff).
    """
    if (rows <= 0 or hidden.size(1) % rows or weight.shape != (17, hidden.size(1), 1, 1)
            or bias is None or bias.shape != (17,)):
        raise ValueError('Expected a biased 17-way 1x1 classifier and equal channel groups')
    selected = torch.stack((weight[11], weight[13]))
    packed = selected.reshape(2, rows, -1, 1, 1).transpose(0, 1).flatten(0, 1)
    partial = F.conv2d(hidden, packed, groups=rows)
    dots = partial.reshape(hidden.size(0), rows, 2, *hidden.shape[2:]).float()
    road = dots[:, :, 0].sum(1, keepdim=True) + bias[11].float()
    walk = dots[:, :, 1].sum(1, keepdim=True) + bias[13].float()
    margin = rows*(dots[:, :, 1]-dots[:, :, 0]) + (bias[13].float()-bias[11].float())
    def others(x):
        return torch.cat((x[:11], x[12:13], x[14:]), 0)
    rest = F.conv2d(hidden, others(weight), others(bias))
    full = torch.cat((rest[:, :11], road.to(rest), rest[:, 11:12], walk.to(rest), rest[:, 12:]), 1)
    return full, margin


def row_targets(labels, cells, rows=8):
    """Use aligned 2D labels only. Unknown pixels carry no votes or gradient."""
    n, ih, iw = labels.shape
    h, w = cells
    if ih % (h*rows) or iw % w:
        raise ValueError('Label grid is not divisible into the requested subrows')
    valid = (labels >= 0) & (labels < 17)
    votes = (labels == 13).float() - (labels == 11).float()
    def count(x):
        return x.reshape(n, h, rows, ih//(h*rows), w, iw//w).sum((3, 5)).transpose(1, 2)
    size = count(valid)
    return count(votes)/size.clamp_min(1), size


def subrow_contrast(margin):
    """Four centered partial logits. The common class bias has no effect."""
    score = margin.float()
    return .5*(score-score.mean(1, keepdim=True))


def subrow_loss(contrast, labels):
    """Fit variation only between observed rows in the same ground patch."""
    target, n = row_targets(labels, contrast.shape[-2:], rows=4)
    if target.shape != contrast.shape:
        raise ValueError('Expected four subrows for each camera')
    present = n > 0
    ground = F.adaptive_max_pool2d(
        ((labels == 11) | (labels == 13)).float(), contrast.shape[-2:]).bool()
    valid = present & ground[:, None] & (present.sum(1, keepdim=True) > 1)
    error = contrast.float()-target
    offset = (error*valid).sum(1, keepdim=True)/valid.sum(1, keepdim=True).clamp_min(1)
    loss = F.smooth_l1_loss(error, offset.expand_as(error), reduction='none')
    return (loss*valid).sum()/valid.sum().clamp_min(1)


def estimate_height(semantic, depth, slope, bins, fallback, *, fit_offset=False):
    """Estimate one ground distance along the vertical axis in a level view.

    slope is vertical ray slope (positive below horizon). Use only the
    concentrated part of the depth PMF, with a uniform PMF as the floor.
    """
    mass = (depth.float()-1./depth.shape[1]).relu()
    den = mass.sum(1, keepdim=True)
    mean = (mass*bins).sum(1, keepdim=True)/den.clamp_min(1e-6)
    weight = semantic[:, 11:15].float().sum(1, keepdim=True).square()
    weight = weight*(slope > 0)*(den > 1.e-6)
    pooled = weight.sum((1, 2, 3))
    height = (weight*mean*slope).sum((1, 2, 3))/pooled.clamp_min(1e-6)
    if fit_offset:
        # For a level plane and an additive range bias b, d*s = H + b*s.
        # Use pure ground rays to fit the intercept; the slope is a nuisance.
        w = weight.square()
        total = w.sum((1, 2, 3), keepdim=True).clamp_min(1.e-6)
        w = w/total
        xbar = (w*slope).sum((1, 2, 3), keepdim=True)
        y = mean*slope
        var = (w*(slope-xbar).square()).sum((1, 2, 3))
        cov = (w*(slope-xbar)*y).sum((1, 2, 3))
        intercept = (w*y).sum((1, 2, 3)) - xbar.flatten()*cov/var.clamp_min(1.e-6)
        height = torch.where((var > 1.e-6) & (intercept > 0.), intercept, height)
    return torch.where(pooled > 1.e-4, height, torch.full_like(height, fallback))


def ground_margin(labels, gap, votes, road_gain, walk_gain):
    """Apply calibrated evidence only to road/sidewalk decisions.

    No other label, including free, may enter or leave the candidate set.
    gap is the road minus sidewalk logit, votes holds matching *unsaturated*
    driveable surface and sidewalk evidence. Gains are fit off the test set.
    """
    eligible = (labels == 11) | (labels == 13)
    preference = gap.float()
    preference = preference + road_gain*torch.log1p(100*votes[..., 0].float())
    preference = preference - walk_gain*torch.log1p(100*votes[..., 1].float())
    candidate = torch.where(preference >= 0, 11, 13).to(labels)
    return torch.where(eligible, candidate, labels)


def grouped_anisotropic_logits(hidden, weight, bias, rows=4, cols=4, col_classes=(6, 7)):
    """Zero-parameter anisotropic factorization of a 17-class 1x1 classifier.

    Ground classes (11, 13) produce `rows` vertical sub-row margins (sidewalk
    minus road), while upright thin classes in `col_classes` produce `cols`
    horizontal sub-column centered logits. Summing partial dot products
    recovers the original 17 logits identically with zero extra parameters.
    """
    c_in = hidden.size(1)
    if (rows <= 0 or cols <= 0 or c_in % rows or c_in % cols
            or weight.shape != (17, c_in, 1, 1) or bias is None or bias.shape != (17,)):
        raise ValueError('Expected a biased 17-way 1x1 classifier divisible by rows and cols')
    col_set = set(col_classes)
    if 11 in col_set or 13 in col_set or any(k < 0 or k >= 17 for k in col_set):
        raise ValueError('col_classes must be non-ground class IDs in [0, 16]')
    n, _, h, w = hidden.shape
    # Ground vertical sub-row factorization (identical to grouped_logits).
    selected = torch.stack((weight[11], weight[13]))
    packed = selected.reshape(2, rows, -1, 1, 1).transpose(0, 1).flatten(0, 1)
    partial = F.conv2d(hidden, packed, groups=rows).reshape(n, rows, 2, h, w).float()
    road = partial[:, :, 0].sum(1, keepdim=True) + bias[11].float()
    walk = partial[:, :, 1].sum(1, keepdim=True) + bias[13].float()
    row_margin = rows * (partial[:, :, 1] - partial[:, :, 0]) + (bias[13].float() - bias[11].float())

    # Upright class horizontal sub-column factorization.
    col_list = list(col_classes)
    col_logits = {}
    col_scores = []
    if col_list:
        cw = weight[col_list]  # [K, C, 1, 1]
        k = len(col_list)
        c_packed = cw.reshape(k, cols, -1, 1, 1).transpose(0, 1).flatten(0, 1)
        c_part = F.conv2d(hidden, c_packed, groups=cols).reshape(n, cols, k, h, w).float()
        c_part = c_part.transpose(1, 2)  # [N, K, cols, H, W]
        for idx, cls_id in enumerate(col_list):
            col_logits[cls_id] = c_part[:, idx].sum(1, keepdim=True) + bias[cls_id].float()
        raw_sub = cols * c_part + bias[col_list].float().view(1, k, 1, 1, 1)
        col_scores = raw_sub - raw_sub.mean(2, keepdim=True)
    else:
        col_scores = hidden.new_zeros((n, 0, cols, h, w), dtype=torch.float32)

    special = {11, 13, *col_set}
    rest_ids = [i for i in range(17) if i not in special]
    rest = F.conv2d(hidden, weight[rest_ids], bias[rest_ids])
    rest_map = {cls_id: rest[:, j:j + 1] for j, cls_id in enumerate(rest_ids)}
    pieces = []
    for cls_id in range(17):
        if cls_id == 11:
            pieces.append(road.to(rest))
        elif cls_id == 13:
            pieces.append(walk.to(rest))
        elif cls_id in col_logits:
            pieces.append(col_logits[cls_id].to(rest))
        else:
            pieces.append(rest_map[cls_id])
    return torch.cat(pieces, 1), row_margin, col_scores


def col_targets(labels, cells, class_id, cols=4):
    """Sub-column presence fraction for a single class from aligned 2D labels."""
    n, ih, iw = labels.shape
    h, w = cells
    if ih % h or iw % (w * cols):
        raise ValueError('Label grid is not divisible into the requested subcolumns')
    valid = (labels >= 0) & (labels < 17)
    hit = (labels == class_id).float()

    def count(x):
        return x.reshape(n, h, ih // h, w, cols, iw // (w * cols)).sum((2, 5)).permute(0, 3, 1, 2)

    size = count(valid.float())
    return count(hit) / size.clamp_min(1.), size


def subcol_loss(col_contrast, labels, class_ids=(6, 7)):
    """Centered Smooth L1 loss supervising within-cell horizontal sub-column contrast."""
    if col_contrast.ndim != 5 or col_contrast.size(1) != len(class_ids):
        raise ValueError('Expected [N, K, cols, H, W] matching class_ids')
    cols = col_contrast.size(2)
    cells = col_contrast.shape[-2:]
    total = col_contrast.sum() * 0.
    active_classes = 0
    for j, cls_id in enumerate(class_ids):
        frac, n = col_targets(labels, cells, cls_id, cols=cols)
        present = n > 0
        has_cls = frac.amax(1, keepdim=True) > 0
        valid = present & has_cls & (present.sum(1, keepdim=True) > 1)
        if not valid.any():
            continue
        # Center the target distribution across observed columns in [-1, 1]
        mean = (frac * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        target = frac - mean
        err = col_contrast[:, j].float() - target
        offset = (err * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        loss = F.smooth_l1_loss(err, offset.expand_as(err), reduction='none')
        total = total + (loss * valid).sum() / valid.sum().clamp_min(1)
        active_classes += 1
    return total / max(active_classes, 1)


def subcol_offsets(col_contrast, temperature=2.0, max_shift=.375):
    """Expected horizontal sub-cell offset in cell units from [N, K, cols, H, W].

    Returns [N, K, H, W] bounded in [-max_shift, +max_shift]. Uniform/zero
    contrast yields identically zero offset. Flipping columns negates output.
    """
    cols = col_contrast.size(2)
    centers = (torch.arange(cols, device=col_contrast.device, dtype=torch.float32)
               - (cols - 1) / 2.) / cols
    pi = (col_contrast.float() * temperature).softmax(2)
    offset = (pi * centers.view(1, 1, cols, 1, 1)).sum(2)
    return offset.clamp(-max_shift, max_shift)
