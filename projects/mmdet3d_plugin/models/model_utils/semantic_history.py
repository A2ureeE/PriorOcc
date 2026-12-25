"""Shared current-to-past correspondences for PriorOcc4DNext.

The three camera BEVs already use the current ego frame. No per-category
motion rules. Peak indices are discrete; matching and transport are learned.
"""
import torch
import torch.nn.functional as F

from typing import NamedTuple
from torch import nn
from .semantic_tracks import _peaks


def _evidence(p):
    """Excess over the mean of other classes. Uniform posteriors have no vote."""
    mass = p.float()
    others = (p.sum(1, keepdim=True, dtype=torch.float32) - mass) / (p.size(1) - 1)
    return (mass - others).clamp_min(0)


def frame_geometry(inputs):
    """Project each camera at its own timestamp, then align complete BEVs.

    Images are camera-major, matrices are time-major (PrepareImageInputs).
    Use the first camera as the local time origin within each frame.
    """
    images, sensors, poses, intrinsics, rots, trans, bda = inputs
    b, views = images.shape[:2]
    if views % 3:
        raise ValueError('Expected three observations for each camera')
    n = views // 3
    images = images.reshape(b, n, 3, *images.shape[2:]).unbind(2)
    sensors, poses, intrinsics, rots, trans = [
        x.reshape(b, 3, n, *x.shape[2:]) for x in (sensors, poses, intrinsics, rots, trans)]
    ref = poses[:, :, :1].double()
    inverse = torch.inverse(ref)
    local = (inverse @ poses.double() @ sensors.double()).float()
    frame_to_key = (inverse[:, :1] @ ref).float()
    geometry = [[local[:, i], poses[:, i], intrinsics[:, i], rots[:, i], trans[:, i], bda]
                for i in range(3)]
    return images, geometry, frame_to_key, poses[:, :, 0]


def _descriptors(feature, xy):
    batch, channels, h, w = feature.shape
    # Read each feature once per candidate, never expand a full BEV by class.
    indices = (xy[..., 1] * w + xy[..., 0]).long().reshape(batch, 1, -1)
    values = feature.flatten(2).gather(2, indices.expand(-1, channels, -1))
    values = values.transpose(1, 2).reshape(*xy.shape[:2], channels)
    return values.float()


def _subcell(maps, centres):
    """Recover a continuous centre from the local 3x3 semantic mass."""
    _, _, h, w = maps.shape
    offsets = centres.new_tensor([[x, y] for y in (-1, 0, 1) for x in (-1, 0, 1)])
    grid = centres[:, :, None] + offsets
    grid = (grid + .5) * centres.new_tensor([2. / w, 2. / h]) - 1.
    mass = F.grid_sample(maps, grid, align_corners=False)[:, 0]
    return centres + (mass @ offsets) / mass.sum(-1, keepdim=True).clamp_min(1e-6)


class Tracks(NamedTuple):
    xy: torch.Tensor            # [BC,K,2] discrete query addresses
    centres: torch.Tensor       # [BC,K,2] continuous semantic centres
    history: torch.Tensor       # [BC,K,2,2] displacements from the two past frames
    support: torch.Tensor       # [BC,K,2] calibrated matching probabilities
    future: torch.Tensor        # [BC,T,K,2] per-time destination minus query

    @property
    def confidence(self):
        return self.support.amax(-1)


class KinematicTracks(NamedTuple):
    xy: torch.Tensor            # [BC,K,2] discrete query addresses
    centres: torch.Tensor       # [BC,K,2] continuous semantic centres
    history: torch.Tensor       # [BC,K,2,2] displacements from the two past frames
    support: torch.Tensor       # [BC,K,2] calibrated matching probabilities
    future: torch.Tensor        # [BC,T,K,2] per-time destination minus query
    radius: torch.Tensor        # [BC,K] local semantic footprint radius (cells)

    @property
    def confidence(self):
        return self.support.amax(-1)


def _local_radius(maps, centres, min_sigma=.9, max_sigma=3.0):
    """Estimate each peak's local spatial footprint sigma from a 5x5 mass window."""
    _, _, h, w = maps.shape
    rng = torch.arange(-2, 3, device=centres.device, dtype=centres.dtype)
    oy, ox = torch.meshgrid(rng, rng, indexing='ij')
    offsets = torch.stack((ox.flatten(), oy.flatten()), -1)  # [25, 2]
    r2 = offsets.square().sum(-1)  # [25]
    grid = centres[:, :, None] + offsets
    grid = (grid + .5) * centres.new_tensor([2. / w, 2. / h]) - 1.
    mass = F.grid_sample(maps, grid, align_corners=False)[:, 0].clamp_min(0.)
    total = mass.sum(-1).clamp_min(1e-6)
    var = 0.5 * (mass * r2).sum(-1) / total
    return var.clamp_min(min_sigma ** 2).sqrt().clamp(min_sigma, max_sigma)


def _bilinear_persistence(maps, centres):
    """Exact sub-cell bilinear persistence score without 3x3 dilation."""
    _, _, h, w = maps.shape
    grid = ((centres + .5) * centres.new_tensor([2. / w, 2. / h]) - 1.).unsqueeze(2)
    return F.grid_sample(maps, grid, align_corners=False)[:, 0, :, 0]


_continuous_persistence = _bilinear_persistence


class KinematicTransport(nn.Module):
    """Triplet-consistent kinematic Sinkhorn transport with adaptive footprints.

    Upgrades SemanticTransport with:
      1. Differentiable 3-frame midpoint visibility & velocity-agreement messages
         (gracefully falling back when the intermediate frame t-0.5s is missing).
      2. Continuous sub-cell local-max persistence & calibrated stationary gate,
         eliminating lifting-jitter drift on parked objects.
      3. Per-peak local footprint radius estimation (zero extra parameters) for
         full-resolution semi-Lagrangian advection without 4x coarse-grid blur.
    """

    def __init__(self, horizons, cell_size, count=32, use_triplet=True,
                 maneuver_gamma=0.0, maneuver_deadzone=0.0):
        super().__init__()
        self.count = count
        self.cell_size = cell_size
        self.use_triplet = use_triplet
        self.use_maneuver_damp = float(maneuver_gamma) > 0.0
        self.maneuver_deadzone = float(maneuver_deadzone)
        if self.use_maneuver_damp:
            self.maneuver_gamma = nn.Parameter(torch.tensor(float(maneuver_gamma)))
        else:
            self.maneuver_gamma = None
        self.register_buffer('times', torch.tensor(horizons).float(), persistent=False)
        self.association = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))
        self.unmatched = nn.Parameter(torch.zeros(()))
        self.log_speed_scale = nn.Parameter(torch.zeros(()))
        self.triplet_gain = nn.Parameter(torch.tensor(1.5))
        self.vel_agree_gain = nn.Parameter(torch.tensor(0.25))
        self.move_slope = nn.Parameter(torch.tensor(2.5))
        self.move_thresh = nn.Parameter(torch.tensor(2.8))
        self.persist_penalty = nn.Parameter(torch.tensor(1.2))
        self.token = nn.Sequential(nn.Linear(26, 32), nn.SiLU())
        self.decode = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 6))
        self.history_gate = nn.Sequential(nn.Conv2d(6, 12, 1), nn.SiLU(), nn.Conv2d(12, 2, 1))
        for head in (self.association, self.decode, self.history_gate):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _pair(self, query, reference, lag, *, mid_maps=None, mid_present=None,
              prior_motion=None, prior_support=None):
        a, xy, start, feature, semantic, _ = query
        b, _, end, past, previous, maps = reference
        similarity = torch.bmm(feature, past.transpose(1, 2)).clamp(-1, 1)
        overlap = torch.bmm(semantic, previous.transpose(1, 2)).clamp(0, 1)
        delta = start[:, :, None] - end[:, None]  # [BC, K, K, 2]
        distance2 = delta.square().sum(-1) * (self.cell_size / lag) ** 2
        strength = a[:, :, None] * b[:, None, :]
        bias = torch.stack((similarity, overlap, a[:, :, None].expand_as(strength),
                            b[:, None].expand_as(strength), distance2.log1p(),
                            strength, torch.full_like(strength, lag)), -1)
        cost = torch.log1p(distance2 * (-2 * self.log_speed_scale).clamp(-10, 10).exp())
        score = (strength.clamp_min(1e-12).log() + similarity * feature.size(-1) ** .5
                 + self.association(bias).squeeze(-1) - cost)
        if self.use_triplet and mid_maps is not None and mid_present is not None:
            # 3-frame midpoint check on t-0.5s evidence map (gated off if occluded).
            _, _, h, w = mid_maps.shape
            mid_pt = 0.5 * (start[:, :, None] + end[:, None])
            grid = (mid_pt + .5) * start.new_tensor([2. / w, 2. / h]) - 1.
            mid_ev = F.grid_sample(mid_maps, grid, align_corners=False)[:, 0]  # [BC, K, K]
            mid_bonus = self.triplet_gain.clamp(0., 5.) * (mid_ev - 0.15) * mid_present[:, None, None]
            score = score + mid_bonus
            if prior_motion is not None and prior_support is not None:
                # Velocity agreement between (t<-t-1) and candidate (t<-t-2).
                pred_d2 = 2.0 * prior_motion[:, :, None]
                vel_err2 = (delta - pred_d2).square().sum(-1)
                w_prior = (prior_support[:, :, None] * mid_present[:, None, None]).clamp(0., 1.)
                score = score - self.vel_agree_gain.clamp(0., 2.) * w_prior * vel_err2.clamp_max(25.)
        score = score.masked_fill(strength <= 0, -1e4)
        null = self.unmatched.expand(*score.shape[:2], 1)
        row = torch.cat((score, null), -1).softmax(-1)[..., :-1]
        col = torch.cat((score, null.transpose(1, 2)), 1).softmax(1)[:, :-1]
        mutual = row * col
        total = mutual.sum(-1)
        contribution = mutual.square()
        mass = contribution.sum(-1)
        support = mass / total.clamp_min(1e-8)
        posterior = contribution / mass.clamp_min(1e-16)[..., None]
        motion = (delta * posterior[..., None]).sum(2)
        # Exact sub-cell bilinear persistence avoids 3x3 dilation suppressing slow motion.
        identity = _bilinear_persistence(maps, start)
        matched = (posterior * b[:, None]).sum(-1)
        ratio = (identity / matched.clamp_min(1e-6)).clamp(0., 1.)
        persistence = torch.where(matched > 0, ratio, torch.ones_like(ratio))
        return motion, support, persistence

    def forward(self, features, priors):
        if len(priors) != 3 or len(features) != 3 or priors[0].size(1) != 17:
            raise ValueError('Expected three aligned BEVs and 17-channel priors')
        b, c, h, w = priors[0].shape
        tokens = []
        for image, p in zip(features, priors):
            maps = _evidence(p).reshape(b * c, 1, h, w)
            mass, xy = _peaks(maps, self.count)
            centres = _subcell(maps, xy)
            visual = F.normalize(_descriptors(image, xy), dim=-1)
            semantic = _descriptors(p, xy)
            tokens.append((mass, xy, centres, visual, semantic, maps))
        peak, xy, centres, _, semantics, maps0 = tokens[0]
        radius = _local_radius(maps0, centres)
        maps1 = tokens[1][5]
        mid_present = (maps1.amax((-2, -1)).squeeze(-1) > 0.05).float()
        d1, p1, same1 = self._pair(tokens[0], tokens[1], .5)
        d2, p2, same2 = self._pair(tokens[0], tokens[2], 1.,
                                   mid_maps=maps1, mid_present=mid_present,
                                   prior_motion=d1, prior_support=p1)
        support = torch.stack((p1, p2), -1)
        displacement = torch.stack((d1, d2), 2)
        velocities = displacement * xy.new_tensor([2., 1.]).view(1, 1, 2, 1)
        cues = (velocities * self.cell_size * support[..., None]).flatten(2)
        persistence = torch.stack((same1, same2), -1)
        local = self.token(torch.cat((semantics, peak[..., None], cues, support, persistence), -1))
        values = local.reshape(b, -1, local.size(-1))
        weight = peak.reshape(b, -1, 1)
        scene = (values * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1e-6)
        scene = scene.expand_as(values).reshape_as(local)
        correction = self.decode(torch.cat((local, scene), -1))
        odds = correction[..., :2].clamp(-10, 10).exp()
        support = support * odds / (1 + support * (odds - 1)).clamp_min(1e-6)
        # Inverse-variance weighted velocity fusion across both lags.
        # Notice: lag=1.0s has 4x lower velocity jitter variance than lag=0.5s.
        precision = support * xy.new_tensor([.25, 1.])
        velocity = (velocities * precision[..., None]).sum(2) / precision.sum(-1, keepdim=True).clamp_min(1e-8)
        # Calibrated 2-DOF chi-square GLRT stationary-vs-moving gate.
        residual = (velocities - velocity[:, :, None]).square().sum(-1)
        speed_sq = velocity.square().sum(-1)
        prec_sum = precision.sum(-1).clamp_min(1e-6)
        resid_var = (residual * precision).sum(-1) / prec_sum
        # Baseline centroid jitter variance (~0.18 cells^2/s^2) + empirical lag disagreement
        eff_var = 0.18 + 0.5 * resid_var
        t_move = speed_sq / eff_var
        persist_prod = (same1 * same2).clamp(0., 1.)
        slope = self.move_slope.clamp(0.5, 8.0)
        log_odds = slope * (t_move - self.move_thresh) - self.persist_penalty.clamp(0., 4.) * persist_prod
        move_gate = (log_odds + correction[..., 2]).sigmoid()
        accel = velocity * correction[..., 3:4] + correction[..., 4:] / self.cell_size
        times = self.times[:, None]
        proposed = (velocity[:, :, None] + .5 * times * accel[:, :, None]) * times
        if self.use_maneuver_damp:
            resid_std = ((resid_var + 1e-6).sqrt() - 1e-3).clamp_min(0.0)
            excess = F.relu(resid_std - self.maneuver_deadzone)
            damp = torch.exp(-self.maneuver_gamma.clamp(0.0, 6.0) * excess[..., None] * self.times[None, None, :])
            proposed = proposed * damp[..., None]
        # Smooth damping only for large implied curvature / uncertainty.
        trust = move_gate * support.amax(-1)
        future = proposed * trust[..., None, None]
        return KinematicTracks(xy, centres, displacement, support, future.transpose(1, 2), radius)

    def fuse(self, features, priors, tracks):
        return SemanticTransport.fuse(self, features, priors, tracks)


class SemanticTransport(nn.Module):
    """Shared across all 17 observed classes. No speed or motion taxonomy.

    Select sparse semantic peaks, look up both history frames independently,
    then use local and scene evidence to estimate one trajectory per query.
    Everything after peak selection is differentiable, including the votes
    that sample the current occupancy at each forecast time.
    """

    def __init__(self, horizons, cell_size, count=32):
        super().__init__()
        self.count = count
        self.cell_size = cell_size
        self.register_buffer('times', torch.tensor(horizons).float(), persistent=False)
        self.association = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))
        self.unmatched = nn.Parameter(torch.zeros(()))
        # A shared, learnable Student-t scale in m/s. No fixed search radius.
        self.log_speed_scale = nn.Parameter(torch.zeros(()))
        # Full posterior, peak strength, two XY velocities, support and persistence.
        self.token = nn.Sequential(nn.Linear(26, 32), nn.SiLU())
        self.decode = nn.Sequential(nn.Linear(64, 32), nn.SiLU(),
                                    nn.Linear(32, 6))
        self.history_gate = nn.Sequential(nn.Conv2d(6, 12, 1), nn.SiLU(),
                                          nn.Conv2d(12, 2, 1))
        for head in (self.association, self.decode, self.history_gate):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _pair(self, query, reference, lag):
        a, xy, start, feature, semantic, _ = query
        b, _, end, past, previous, maps = reference
        similarity = torch.bmm(feature, past.transpose(1, 2)).clamp(-1, 1)
        overlap = torch.bmm(semantic, previous.transpose(1, 2)).clamp(0, 1)
        delta = start[:, :, None] - end[:, None]
        distance2 = delta.square().sum(-1) * (self.cell_size / lag)**2
        strength = a[:, :, None] * b[:, None, :]
        bias = torch.stack((similarity, overlap, a[:, :, None].expand_as(strength),
                            b[:, None].expand_as(strength), distance2.log1p(),
                            strength, torch.full_like(strength, lag)), -1)
        # Log evidence establishes the warm start. The shared network
        # adjusts compatibility; a learnable dustbin can beat every match.
        cost = torch.log1p(distance2 * (-2 * self.log_speed_scale).clamp(-10, 10).exp())
        score = (strength.clamp_min(1e-12).log() + similarity * feature.size(-1)**.5
                 + self.association(bias).squeeze(-1) - cost)
        score = score.masked_fill(strength <= 0, -1e4)
        null = self.unmatched.expand(*score.shape[:2], 1)
        row = torch.cat((score, null), -1).softmax(-1)[..., :-1]
        col = torch.cat((score, null.transpose(1, 2)), 1).softmax(1)[:, :-1]
        mutual = row * col
        total = mutual.sum(-1)
        # Ambiguous endpoints must not average to a confident stationary car.
        # Use each pair's contribution to confidence for its position
        # estimate too. Otherwise a far, weak alternative pulls the mean
        # by a large displacement even when a local match dominates.
        contribution = mutual.square()
        mass = contribution.sum(-1)
        support = mass / total.clamp_min(1e-8)
        posterior = contribution / mass.clamp_min(1e-16)[..., None]
        motion = (delta * posterior[..., None]).sum(2)
        # Competing hypothesis: the same class was already here. An
        # unchanged peak is evidence of persistence, not missing data.
        # Missing frames are neutral in the joint persistence probability.
        index = (xy[..., 1] * maps.size(-1) + xy[..., 0]).long()
        identity = maps.flatten(1).gather(1, index)
        matched = (posterior * b[:, None]).sum(-1)
        ratio = (identity / matched.clamp_min(1e-6)).clamp(0., 1.)
        persistence = torch.where(matched > 0, ratio, torch.ones_like(ratio))
        return motion, support, persistence

    def forward(self, features, priors):
        if len(priors) != 3 or len(features) != 3 or priors[0].size(1) != 17:
            raise ValueError('Expected three aligned BEVs and 17-channel priors')
        b, c, h, w = priors[0].shape
        tokens = []
        for image, p in zip(features, priors):
            maps = _evidence(p).reshape(b*c, 1, h, w)
            mass, xy = _peaks(maps, self.count)
            centres = _subcell(maps, xy)
            visual = F.normalize(_descriptors(image, xy), dim=-1)
            semantic = _descriptors(p, xy)
            tokens.append((mass, xy, centres, visual, semantic, maps))
        peak, xy, centres, _, semantics, _ = tokens[0]
        d1, p1, same1 = self._pair(tokens[0], tokens[1], .5)
        d2, p2, same2 = self._pair(tokens[0], tokens[2], 1.)
        support = torch.stack((p1, p2), -1)
        displacement = torch.stack((d1, d2), 2)
        velocities = displacement * xy.new_tensor([2., 1.]).view(1, 1, 2, 1)
        cues = (velocities * self.cell_size * support[..., None]).flatten(2)
        persistence = torch.stack((same1, same2), -1)
        local = self.token(torch.cat((semantics, peak[..., None], cues, support, persistence), -1))
        values = local.reshape(b, -1, local.size(-1))
        weight = peak.reshape(b, -1, 1)
        scene = (values * weight).sum(1, keepdim=True) / weight.sum(1, keepdim=True).clamp_min(1e-6)
        scene = scene.expand_as(values).reshape_as(local)
        correction = self.decode(torch.cat((local, scene), -1))
        # Confidence is learned in log odds, with exact zeros for missing slots.
        odds = correction[..., :2].clamp(-10, 10).exp()
        support = support * odds / (1 + support * (odds - 1)).clamp_min(1e-6)
        # Fit one velocity in the current frame. The residual between
        # the two observations estimates how much of it could be jitter.
        precision = support * xy.new_tensor([.25, 1.])
        velocity = (velocities * precision[..., None]).sum(2) / (
            precision.sum(-1, keepdim=True).clamp_min(1e-8))
        residual = (velocities - velocity[:, :, None]).square().sum(-1)
        signal = velocity.square().sum(-1) * precision.sum(-1)
        # Two endpoints and two axes, uniform cell error variance 1/12.
        noise = (residual * precision).sum(-1) + 4. / 12.
        # Compare a consistent trajectory with persistence at the same
        # location. Evidence is shared by all times and calibrated in log odds.
        evidence = signal * (1 - same1 * same2)
        log_odds = (evidence + 1e-6).log() - noise.log()
        move = (log_odds + correction[..., 2]).sigmoid()
        # A shared, learned acceleration keeps all four forecasts on
        # the same trajectory. Resolve braking parallel to motion and
        # non-collinear acceleration in metres / second squared.
        accel = velocity * correction[..., 3:4] + correction[..., 4:] / self.cell_size
        times = self.times[:, None]
        proposed = (velocity[:, :, None] + .5 * times * accel[:, :, None]) * times
        trust = move * support.amax(-1)
        future = proposed * trust[..., None, None]
        return Tracks(xy, centres, displacement, support, future.transpose(1, 2))

    def fuse(self, features, priors, tracks):
        current = priors[0].float()
        b, _, h, w = current.shape
        n, k = tracks.confidence.shape
        xy = tracks.xy
        idx = (xy[..., 1] * w + xy[..., 0]).long()
        votes = current.new_zeros(n, h*w).scatter(1, idx, tracks.confidence)
        confidence, source = F.max_pool2d(votes.view(n, 1, h, w), 5, 1, 2, return_indices=True)
        address = idx.new_zeros(n, h*w)
        address.scatter_(1, idx, torch.arange(k, device=idx.device).expand(n, -1))
        rows = address.gather(1, source.reshape(n, -1)).view_as(current)
        _, cls = (confidence.view_as(current) * current).max(1, keepdim=True)
        slot = (rows.gather(1, cls) + cls * k).view(b, -1, 1)
        def lookup(data):
            data = data.reshape(b, -1, data.shape[-1])
            return data.gather(1, slot.expand(-1, -1, data.size(-1))).reshape(b, h, w, -1)
        shifts = lookup(tracks.history.flatten(2)).view(b, h, w, 2, 2)
        valid = (confidence.view_as(current).gather(1, cls) > 0)
        trust = lookup(tracks.support).permute(0, 3, 1, 2) * valid
        identity = F.affine_grid(torch.eye(2, 3, device=xy.device).expand(b, -1, -1),
                                 (b, 1, h, w), align_corners=False)
        now = features[0]
        key = now
        history = []
        change = torch.zeros_like(current)
        visibility = current.sum(1, keepdim=True)
        for i, (feature, prior) in enumerate(zip(features[1:], priors[1:])):
            grid = identity - shifts[..., i, :] * xy.new_tensor([2 / w, 2 / h])
            observed = F.grid_sample(prior.float(), grid, align_corners=False)
            aligned = F.grid_sample(feature, grid.to(feature), align_corners=False)
            conf = trust[:, i:i+1]
            agree = (current * prior).sum(1, keepdim=True)
            matched = current.gather(1, cls) * observed.gather(1, cls) * conf
            cues = torch.cat((agree, matched, conf, visibility, observed.sum(1, keepdim=True),
                              F.cosine_similarity(now, aligned, dim=1)[:, None]), 1)
            mix, update = self.history_gate(cues).sigmoid().chunk(2, 1)
            # Coincident evidence helps uncertain columns of any class.
            key = key + .5 * update * agree * (1 - current.amax(1, keepdim=True)) * (feature - now)
            weight = mix * matched
            history.append(feature + weight * (aligned - feature))
            raw = current * prior.sum(1, keepdim=True) - prior * visibility
            projected = current.gather(1, cls) * observed.sum(1, keepdim=True)
            projected = projected - observed.gather(1, cls) * visibility
            change = change + raw.scatter_add(1, cls, weight * (projected - raw.gather(1, cls)))
        trend = lookup(tracks.future[:, 0]).permute(0, 3, 1, 2) * valid * (self.cell_size / .5)
        state = torch.cat((.5 * change, trend, trust.amax(1, keepdim=True)), 1)
        return [key, *history], state
