"""Confirm 4D Residual-Driven Maneuver Damping (`man_g20`) with Learned Optimization on eval192.

Compares on the exact unseen eval192 split (seed0=60205000, 48 batches x 4 = 192 samples/regime)
across all 7 regimes (mixed, crowded, slow, stopped, brake, occluded, reverse):
  - kin_v2_init:     KinematicTransport (untuned)
  - kin_man_init:    ManeuverKinematicTransport (gamma=2.0, untuned)
  - kin_v2_learned:  KinematicTransport (fit steps=60)
  - kin_man_learned: ManeuverKinematicTransport (fit steps=60, exact same seed & samples)
"""
import argparse
import copy
import csv
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


p4 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_kinematic_4d.py'))))
history, tracks = p4.history, p4.tracks
TIMES, REGIMES, VRU = p4.TIMES, p4.REGIMES, p4.VRU
sample, predict_full_res, fit = p4.sample, p4.predict_full_res, p4.fit
_evidence, _peaks, _subcell, _descriptors, _local_radius = (
    history._evidence, history._peaks, history._subcell,
    history._descriptors, history._local_radius,
)


class ManeuverKinematicTransport(history.KinematicTransport):
    """KinematicTransport + 1 learnable scalar for residual-driven horizon damping."""

    def __init__(self, horizons, cell_size, count=32, use_triplet=True, init_gamma=2.0, deadzone=0.0):
        super().__init__(horizons, cell_size, count=count, use_triplet=use_triplet)
        self.maneuver_gamma = nn.Parameter(torch.tensor(float(init_gamma)))
        self.deadzone = float(deadzone)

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
        precision = support * xy.new_tensor([.25, 1.])
        velocity = (velocities * precision[..., None]).sum(2) / precision.sum(-1, keepdim=True).clamp_min(1e-8)
        residual = (velocities - velocity[:, :, None]).square().sum(-1)
        speed_sq = velocity.square().sum(-1)
        prec_sum = precision.sum(-1).clamp_min(1e-6)
        resid_var = (residual * precision).sum(-1) / prec_sum
        eff_var = 0.18 + 0.5 * resid_var
        t_move = speed_sq / eff_var
        persist_prod = (same1 * same2).clamp(0., 1.)
        slope = self.move_slope.clamp(0.5, 8.0)
        log_odds = slope * (t_move - self.move_thresh) - self.persist_penalty.clamp(0., 4.) * persist_prod
        move_gate = (log_odds + correction[..., 2]).sigmoid()
        accel = velocity * correction[..., 3:4] + correction[..., 4:] / self.cell_size
        p1p2 = (support[..., 0] * support[..., 1]).clamp_min(0.)
        match_ok = torch.where(p1p2 > 0, p1p2.clamp_min(1e-12).sqrt(), torch.zeros_like(p1p2))
        rv_eff = (resid_var - self.deadzone).clamp_min(0.) if self.deadzone > 0.0 else resid_var
        maneuver = (rv_eff / (speed_sq + 1.0)) * match_ok
        beta = (self.maneuver_gamma.clamp(0., 5.) * maneuver)[:, :, None]
        t_raw = self.times[None, None, :]
        t_b = t_raw.expand(beta.size(0), beta.size(1), -1)
        beta_safe = beta.clamp_min(1e-4)
        dt_damp = -torch.expm1(-beta_safe * t_b) / beta_safe
        dt_lin = t_b * (1.0 - 0.5 * beta * t_b)
        dt_eff = torch.where(beta > 1e-4, dt_damp, dt_lin)
        times = dt_eff.unsqueeze(-1)
        proposed = (velocity[:, :, None] + 0.5 * times * accel[:, :, None]) * times
        trust = move_gate * support.amax(-1)
        future = proposed * trust[..., None, None]
        return history.KinematicTracks(xy, centres, displacement, support, future.transpose(1, 2), radius)


@torch.no_grad()
def verify_parity():
    torch.manual_seed(42)
    base = history.KinematicTransport(TIMES, 0.4, use_triplet=True).eval()
    torch.manual_seed(42)
    man = ManeuverKinematicTransport(TIMES, 0.4, use_triplet=True, init_gamma=0.0).eval()
    args, features, _ = sample(60205000, 'mixed')
    priors = args[2]
    m_base = base(features, priors)
    m_man = man(features, priors)
    diff = (m_base.future - m_man.future).abs().max().item()
    assert diff < 1e-6, f'gamma=0 parity failed: max_abs_diff={diff}'
    print(f'[parity] gamma=0 vs KinematicTransport max_abs_diff={diff:.3e} (OK)', flush=True)


@torch.no_grad()
def eval_model(mod, seed0, batches):
    out = {}
    for reg in REGIMES:
        counts = torch.zeros(4, 3, 2)
        for i in range(batches):
            args, features, targets = sample(seed0 + i, reg)
            _, current, priors, *geometry = args
            m = mod(features, priors)
            preds = predict_full_res(current, m)
            for k, tgt in enumerate(targets):
                p = preds[k].argmax(-1)
                for c_i, label in enumerate(VRU):
                    a, b = (p == label), (tgt == label)
                    counts[k, c_i, 0] += (a & b).sum()
                    counts[k, c_i, 1] += (a | b).sum()
        out[reg] = (counts[..., 0] * 100.0 / counts[..., 1].clamp_min(1.0)).mean(-1).numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--batches', type=int, default=48, help='48 batches x 4 samples = eval192')
    ap.add_argument('--seed', type=int, default=60205000)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_maneuver_confirm.csv'))
    args = ap.parse_args()
    torch.set_num_threads(2)

    t0 = time.perf_counter()
    verify_parity()

    torch.manual_seed(0)
    kin_v2_init = history.KinematicTransport(TIMES, 0.4, use_triplet=True)
    kin_v2_learned = copy.deepcopy(kin_v2_init)
    fit(kin_v2_learned, args.steps, full_res=True, seed=0)
    kin_v2_init.eval()
    kin_v2_learned.eval()

    torch.manual_seed(0)
    kin_man_init = ManeuverKinematicTransport(TIMES, 0.4, use_triplet=True, init_gamma=2.0)
    kin_man_learned = copy.deepcopy(kin_man_init)
    fit(kin_man_learned, args.steps, full_res=True, seed=0)
    kin_man_init.eval()
    kin_man_learned.eval()

    torch.manual_seed(0)
    kin_man_dz_init = ManeuverKinematicTransport(TIMES, 0.4, use_triplet=True, init_gamma=1.2, deadzone=0.15)
    kin_man_dz_learned = copy.deepcopy(kin_man_dz_init)
    fit(kin_man_dz_learned, args.steps, full_res=True, seed=0)
    kin_man_dz_init.eval()
    kin_man_dz_learned.eval()

    learned_gamma = float(kin_man_learned.maneuver_gamma.item())
    learned_gamma_dz = float(kin_man_dz_learned.maneuver_gamma.item())
    print(f'[4d-confirm] Fit complete ({args.steps} steps, exact same seed=0). '
          f'Learned gamma={learned_gamma:.4f} gamma_dz={learned_gamma_dz:.4f}', flush=True)

    configs = [
        ('kin_v2_init', kin_v2_init, 'kin_v2_init'),
        ('kin_man_init', kin_man_init, 'kin_v2_init'),
        ('kin_man_dz_init', kin_man_dz_init, 'kin_v2_init'),
        ('kin_v2_learned', kin_v2_learned, 'kin_v2_learned'),
        ('kin_man_learned', kin_man_learned, 'kin_v2_learned'),
        ('kin_man_dz_learned', kin_man_dz_learned, 'kin_v2_learned'),
    ]
    all_res = {}
    for cname, mod, _ in configs:
        res = eval_model(mod, args.seed, args.batches)
        all_res[cname] = res
        m1 = float(np.mean([res[r][1] for r in REGIMES]))
        m2 = float(np.mean([res[r][3] for r in REGIMES]))
        s1 = ' '.join(f'{r[:4]}={res[r][1]:5.2f}' for r in REGIMES)
        s2 = ' '.join(f'{r[:4]}={res[r][3]:5.2f}' for r in REGIMES)
        print(f'[4d-confirm] {cname:16s} m1s={m1:5.2f} | {s1}', flush=True)
        print(f'[4d-confirm] {cname:16s} m2s={m2:5.2f} | {s2}', flush=True)

    print('\n--- Deltas (1.0s & 2.0s IoU) ---', flush=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['variant', 'ref', 'regime', 't0.5', 't1.0', 't1.5', 't2.0',
                    'd1.0_vs_ref', 'd2.0_vs_ref', 'learned_gamma'])
        for cname, _, ref_name in configs:
            ref = all_res[ref_name]
            dm1 = float(np.mean([all_res[cname][r][1] - ref[r][1] for r in REGIMES]))
            dm2 = float(np.mean([all_res[cname][r][3] - ref[r][3] for r in REGIMES]))
            if cname != ref_name:
                d1s = ' '.join(f'{r[:4]}={all_res[cname][r][1]-ref[r][1]:+5.2f}' for r in REGIMES)
                d2s = ' '.join(f'{r[:4]}={all_res[cname][r][3]-ref[r][3]:+5.2f}' for r in REGIMES)
                print(f'  {cname:16s} vs {ref_name:14s} d1s={dm1:+5.2f} | {d1s}', flush=True)
                print(f'  {cname:16s} vs {ref_name:14s} d2s={dm2:+5.2f} | {d2s}', flush=True)
            g_str = (f'{learned_gamma:.4f}' if cname == 'kin_man_learned' else
                     f'{learned_gamma_dz:.4f}' if cname == 'kin_man_dz_learned' else
                     '2.0000' if cname == 'kin_man_init' else
                     '1.2000' if cname == 'kin_man_dz_init' else '')
            for r in REGIMES:
                v = all_res[cname][r]
                w.writerow([cname, ref_name, r, *[f'{x:.2f}' for x in v],
                            f'{v[1]-ref[r][1]:+.2f}', f'{v[3]-ref[r][3]:+.2f}', g_str])
    print(f'[4d-confirm] DONE in {time.perf_counter()-t0:.1f}s -> {args.csv}', flush=True)


if __name__ == '__main__':
    main()
