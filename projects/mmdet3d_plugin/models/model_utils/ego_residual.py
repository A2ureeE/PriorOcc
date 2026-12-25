"""Direct forecasts on the future ego grids. Only past poses are inputs."""
import torch
from torch import nn
import torch.nn.functional as F


def half_increment(rotation, shift):
    """Principal SE(2) square root of a one-second body-frame increment.

    If (Q, u)^2 = (R, t), then Q rotates by half the yaw and
    (I + Q) u = t. Halving t alone drifts on turns.
    """
    angle = 0.5 * torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    c, s = torch.cos(angle), torch.sin(angle)
    half_rot = torch.stack((c, -s, s, c), 1).reshape(-1, 2, 2)
    k = torch.tan(0.5 * angle)
    x, y = shift[:, 0, 0], shift[:, 1, 0]
    half_shift = 0.5 * torch.stack((x + k * y, y - k * x), 1)
    return half_rot, half_shift[:, :, None]


def ego_grids(past, current, bda, height, width, cell_size, steps, step_seconds=1.):
    """Backward sampling grids for a centred, square-cell BEV.

    Extrapolate a constant body-frame SE(2) increment. If the car moved
    forward, a static point at x in the next ego frame samples x + dx now.
    Conjugate by the training-time BEV flips. No future pose or GT is used.
    """
    # Compare headings, ignoring pitch and roll. Translation is in past axes.
    def heading(pose):
        x, y = F.normalize(pose[:, :2, 0], dim=1).unbind(1)
        return torch.stack((x, -y, y, x), 1).view(-1, 2, 2)

    world_to_past = heading(past).transpose(1, 2)
    rotation = world_to_past @ heading(current)
    shift = world_to_past @ (current[:, :2, 3:] - past[:, :2, 3:])
    if step_seconds == 0.5:
        rotation, shift = half_increment(rotation, shift)
    elif step_seconds != 1.:
        raise ValueError('Expected half-second or one-second prediction steps')
    aug = bda[:, :2, :2].to(rotation)
    rotation = aug @ rotation @ aug.transpose(1, 2)
    shift = aug @ shift
    # align_corners=False maps the outer cell edges to +/-1.
    sx, sy = width * cell_size / 2, height * cell_size / 2
    rot, trans = rotation, shift
    matrices = []
    for _ in range(steps):
        matrices.append(torch.stack((
            rot[:, 0, 0], rot[:, 0, 1] * (sy / sx), trans[:, 0, 0] / sx,
            rot[:, 1, 0] * (sx / sy), rot[:, 1, 1], trans[:, 1, 0] / sy
        ), dim=-1))
        rot, trans = rotation @ rot, rotation @ trans + shift
    theta = torch.stack(matrices, 1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, (theta.size(0), 1, height, width),
                         align_corners=False)
    return grid.view(-1, steps, height, width, 2)


class EgoResidualPredictor(nn.Module):
    """One small shared convolutional trunk for all horizons.

    Each output cell predicts a sampling correction and a low-rank logit
    residual for disocclusion. Zero initialization yields an ego-only baseline.
    """
    def __init__(self, channels=256, output_channels=288, hidden=64,
                 rank=16, steps=3, prior_classes=17,
                 cell_size=0.4, use_ego=True, track_gain=0., damped=False,
                 class_history=True, step_seconds=1., semantic_context=False,
                 full_res_advect=False):
        super().__init__()
        self.track_gain = track_gain
        self.damped = damped
        self.class_history = class_history
        self.steps = steps
        self.step_seconds = step_seconds
        self.cell_size = cell_size
        self.use_ego = use_ego
        self.semantic_context = semantic_context
        self.full_res_advect = full_res_advect
        # FPN_LSS has twice the output channels before its final upsampling.
        input_dim = 2 * prior_classes + (2 * channels + 3 if semantic_context else channels)
        self.trunk = nn.Sequential(
            nn.Conv2d(input_dim, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Identity() if semantic_context else nn.AvgPool2d(2, ceil_mode=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, steps * (2 + rank), 3, padding=1))
        self.expand = nn.Conv2d(rank, output_channels, 1, bias=False)
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)

    def _fields(self, bev, key, history, temporal):
        if not self.semantic_context:
            return self.trunk(torch.cat((bev, key, key - history), dim=1))
        # Only the learned residual branch operates at half resolution.
        # Keep the current classifier and semantic transport at full resolution.
        context, change = temporal
        if change is None:
            # Matched-weight motion-off diagnostic.
            zeros = key.new_zeros(key.size(0), 3, *key.shape[-2:])
            change = torch.cat((key - history, zeros), dim=1)
        # Reuse the fused FPN features before upsampling. Only reduce
        # the small semantic inputs. Preserve narrow class peaks.
        low = (context, F.max_pool2d(key, 2, ceil_mode=True),
               F.avg_pool2d(change, 2, ceil_mode=True))
        return self.trunk(torch.cat(low, 1))

    def forward(self, bev, logits, prior, past, current, bda, return_grid=False,
                matches=None, temporal=None):
        """Optionally return class grids (True) or the static sampling grid ('static')."""
        batch, _, h, w = bev.shape
        # BEV is [B,C,Y,X], occupancy is [B,X,Y,Z,classes].
        if logits.shape[:3] != (batch, w, h):
            raise ValueError('BEV and occupancy grids differ')
        grids = ego_grids(past.float() if self.use_ego else current.float(),
                          current.float(), bda, h, w, self.cell_size, self.steps,
                          self.step_seconds)
        # A lead car matching ego speed stays at the same grid index,
        # even when static scenery shifts farther than the residual cap.
        identity = F.affine_grid(
            torch.eye(2, 3, device=bev.device).unsqueeze(0),
            (1, 1, h, w), align_corners=False)
        key, history = prior[0], prior[-1]
        offsets = vacated = None
        if self.track_gain:
            from .semantic_tracks import (destination_offsets, footprint_advection_fields,
                                          relative_logits, warp_classes)
            source = (relative_logits(logits) if matches is None else
                      (logits - logits[..., -1:]).permute(0, 4, 3, 2, 1).contiguous())
            if self.full_res_advect and matches is not None:
                offsets, vacated = footprint_advection_fields(
                    matches, batch, 17, self.steps, h, w)
            else:
                offsets = destination_offsets(prior, grids, self.cell_size, self.track_gain,
                                              self.damped, self.class_history,
                                              step_seconds=self.step_seconds, matches=matches)
        else:
            source = logits.flatten(3).permute(0, 3, 2, 1).contiguous()
        fields = self._fields(bev, key, history, temporal).reshape(
            batch, self.steps, -1, (h + 1) // 2, (w + 1) // 2)
        for k in range(self.steps):
            # The priors live in today's ego frame. Read their corrections
            # at the rigid source, not at the same index in tomorrow's grid.
            field = F.grid_sample(fields[:, k], grids[:, k].to(fields),
                                  padding_mode='border', align_corners=False)
            # Backward offsets in cells. Start near the rigid solution but
            # allow independent corrections at every forecast time.
            residual = field[:, :2].tanh().permute(0, 2, 3, 1)
            margin = 12.0 * (k + 1) * self.step_seconds
            radius = (grids[:, k] - identity).abs()
            radius[..., 0] += 2 * margin / w
            radius[..., 1] += 2 * margin / h
            grid = (grids[:, k] + residual * radius).to(source)
            if offsets is None:
                outside = (grid.abs() > 1).any(-1).unsqueeze(1)
                warped = F.grid_sample(source, grid, align_corners=False, padding_mode='border')
                warped = torch.where(outside, source, warped)
            else:
                # The shared correction remains trainable and can reject
                # the proposed displacement. Do not drag the road with cars.
                shift = offsets[:, k]
                mobile = (grid[:, None] + shift + residual[:, None] * shift.abs()).to(source)
                if matches is not None:
                    # The Next transport target must use the same fallback as
                    # the decoder, including tracks that leave the visible grid.
                    mobile = torch.where((mobile.abs() > 1).any(-1, keepdim=True),
                                         identity[:, None].to(mobile), mobile)
                warped = warp_classes(source, grid, mobile, identity)
                if vacated is not None:
                    warped = torch.cat((warped[:, :, :17] - 8.0 * vacated[:, k, None].to(warped),
                                        warped[:, :, 17:]), dim=2)
                if return_grid != 'static':
                    grid = mobile  # transport loss reads exactly these class grids
            # Add in Z,C layout to avoid reordering an entire 288-channel
            # warped volume before the addition on the track path.
            correction = self.expand(field[:, 2:])
            if offsets is not None:
                future = (correction.view_as(warped) + warped).flatten(1, 2)
            else:
                future = warped + correction
            scores = future.permute(0, 3, 2, 1).reshape_as(logits)
            yield (scores, grid) if return_grid else scores


@torch.no_grad()
def change_weights(inputs, current, visible, future, cell_size, extra, step_seconds=1.):
    """Reweight errors of a rigid copy, using labels only during training.

    An observed mobile class replacing another label or leaving a cell is
    informative, even when the target is free. This is not an instance-motion
    annotation: acceleration and visibility errors can also change a label.
    Future visibility is applied separately in the regular occupancy CE.
    """
    if not extra:
        return None
    b, x, y, z = current.shape
    poses = inputs[2].reshape(b, 3, -1, 4, 4)
    grids = ego_grids(poses[:, 2, 0].float(), poses[:, 0, 0].float(),
                      inputs[6], y, x, cell_size, future.size(1), step_seconds)
    # Encode unknown as 0 so zero padding cannot generate spurious changes.
    source = ((current.float() + 1) * visible.bool()).permute(0, 3, 2, 1)

    def mobile(labels):
        return (labels >= 2) & (labels <= 10) & (labels != 8)

    weights = []
    for k in range(future.size(1)):
        copied = F.grid_sample(source, grids[:, k], mode='nearest',
                               align_corners=False).permute(0, 3, 2, 1) - 1
        target = future[:, k]
        change = ((copied >= 0) & (copied != target) &
                  (mobile(copied) | mobile(target)))
        weights.append(1.0 + extra * change.float())
    return weights
