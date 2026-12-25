"""4D Breakthrough Probe: Residual-Driven Horizon Damping + Time-Growing Uncertainty Cone.

Unlike innovation switching (which replaces low-variance v_avg with 4x-noisier v_rec=2*d1
and hurts slow/mixed), this keeps the EXACT optimal inverse-variance velocity v_v2 and
uses the existing 3-frame lag-disagreement variance `resid_var` to:
  1. Smoothly damp the extrapolation horizon dt_eff = (1 - exp(-beta * t)) / beta
     ONLY when maneuver intensity (resid_var / (speed_sq + 1.0)) is high (brake/reverse!),
     leaving constant-velocity slow/mixed/crowded/stopped completely untouched!
  2. Grow the adaptive advection footprint sigma(t) = sqrt(sigma_0^2 + (c_u * sqrt(rv) * t)^2)
     for uncertain maneuvers (zero extra matching cost, zero GT/box labels!).
"""
import argparse
import csv
from pathlib import Path
import runpy
import time
from types import SimpleNamespace

import numpy as np
import torch


p4 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_kinematic_4d.py'))))
history, tracks = p4.history, p4.tracks
TIMES, REGIMES = p4.TIMES, p4.REGIMES
sample, predict_full_res, fit = p4.sample, p4.predict_full_res, p4.fit


class UncertKinWrapper(torch.nn.Module):
    """Wraps KinematicTransport with zero-switch residual-driven horizon damping."""
    def __init__(self, base_transport, *, gamma=0.0, damp_t=0.0, vel_shrink=0.0,
                 sigma_grow=0.0, use_rev_detect=False, use_brake_cap=False):
        super().__init__()
        self.base = base_transport
        self.gamma = gamma
        self.damp_t = damp_t
        self.vel_shrink = vel_shrink
        self.sigma_grow = sigma_grow
        self.use_rev_detect = use_rev_detect
        self.use_brake_cap = use_brake_cap
        self.register_buffer('times', base_transport.times.clone(), persistent=False)

    @torch.no_grad()
    def forward(self, features, priors):
        m = self.base(features, priors)
        if (self.gamma == 0 and self.damp_t == 0 and self.vel_shrink == 0
                and self.sigma_grow == 0 and not self.use_rev_detect and not self.use_brake_cap):
            return m

        d1 = m.history[:, :, 0]  # x(t) - x(t-0.5)
        d2 = m.history[:, :, 1]  # x(t) - x(t-1.0)
        p1 = m.support[..., 0]
        p2 = m.support[..., 1]
        v1 = 2.0 * d1
        v2 = d2
        w1 = p1 * 0.25
        w2 = p2 * 1.0
        prec = (w1 + w2).clamp_min(1e-8)
        v_est = (v1 * w1[..., None] + v2 * w2[..., None]) / prec[..., None]
        # Exact lag-disagreement variance matching KinematicTransport
        res1 = (v1 - v_est).square().sum(-1)
        res2 = (v2 - v_est).square().sum(-1)
        resid_var = (res1 * w1 + res2 * w2) / prec
        speed_sq = v_est.square().sum(-1)
        match_ok = (p1 * p2).sqrt()

        # Recover exact stationary-gate trust from base future[:, 0]
        t0 = float(self.times[0])
        v_s0 = (v_est.norm(dim=-1) * t0).clamp_min(1e-4)
        trust = (m.future[:, 0].norm(dim=-1) / v_s0).clamp(0., 1.)

        # Maneuver intensity in [0, inf): near 0 for constant-velocity cars, large for brake/reverse!
        maneuver = (resid_var / (speed_sq + 1.0)) * match_ok
        times = self.times.view(1, -1, 1)  # [1, T, 1]

        if self.damp_t > 0:
            # Mild global damped horizon for t > 1s (matching Next's exact damped=True formula!)
            t_base = torch.where(times <= 1.0, times, 1.0 + (1.0 - torch.exp(-self.damp_t * (times - 1.0))) / self.damp_t)
        else:
            t_base = times

        if self.gamma > 0:
            beta = (self.gamma * maneuver)[:, None, :]  # [BC, 1, K]
            dt_eff = torch.where(beta > 1e-4, (1.0 - torch.exp(-beta * t_base)) / beta.clamp_min(1e-4), t_base)
        else:
            dt_eff = t_base.expand(-1, -1, maneuver.shape[-1])

        scale = torch.ones_like(maneuver)
        if self.vel_shrink > 0:
            scale = scale / (1.0 + self.vel_shrink * maneuver)
        if self.use_rev_detect:
            v_prev = 2.0 * (d2 - d1)
            cos_dir = (v1 * v_prev).sum(-1) / (v1.norm(dim=-1) * v_prev.norm(dim=-1)).clamp_min(1e-4)
            rev = (-cos_dir).clamp_min(0.) * match_ok
            scale = scale * (1.0 - 0.65 * rev).clamp_min(0.2)

        proposed = (v_est * scale[..., None])[:, None, :, :] * dt_eff[..., None]
        if self.use_brake_cap:
            v_prev = 2.0 * (d2 - d1)
            dv = v1 - v_prev
            u_v = v_est / v_est.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            a_par = 2.0 * (dv * u_v).sum(-1)
            dec = (-a_par).clamp_min(0.) * match_ok * 0.5
            spd = (v_est * scale[..., None]).norm(dim=-1)[:, None, :]
            d_raw = proposed.norm(dim=-1)
            d_cap = torch.where(dec[:, None, :] > 1e-3,
                                spd * torch.minimum(dt_eff, spd / dec[:, None, :].clamp_min(1e-3))
                                - 0.5 * dec[:, None, :] * torch.minimum(dt_eff, spd / dec[:, None, :].clamp_min(1e-3)).square(),
                                d_raw)
            proposed = proposed * (torch.minimum(d_raw, d_cap.clamp_min(0.)) / d_raw.clamp_min(1e-6))[..., None]

        radius = m.radius
        if self.sigma_grow > 0:
            # Grow footprint radius proportionally to lag disagreement (covers uncertain cone)
            radius = (m.radius.square() + (self.sigma_grow * resid_var.sqrt() * match_ok).square()).sqrt().clamp_max(3.5)

        future = proposed * trust[:, None, :, None]
        return history.KinematicTracks(m.xy, m.centres, m.history, m.support, future, radius)


def eval_variant(mod, seed0, n_samples):
    out = {}
    for reg in REGIMES:
        counts = torch.zeros(4, 3, 2)
        for i in range(n_samples):
            args, features, targets = sample(seed0 + i, reg)
            _, current, priors, *geometry = args
            m = mod(features, priors)
            preds = predict_full_res(current, m)
            for k, tgt in enumerate(targets):
                p = preds[k].argmax(-1)
                for c_i, label in enumerate((2, 6, 7)):
                    a, b = (p == label), (tgt == label)
                    counts[k, c_i, 0] += (a & b).sum()
                    counts[k, c_i, 1] += (a | b).sum()
        out[reg] = (counts[..., 0] * 100.0 / counts[..., 1].clamp_min(1.0)).mean(-1).numpy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=int, default=96)
    ap.add_argument('--seed', type=int, default=60205000)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_uncert_ablation.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    base_kin = history.KinematicTransport(TIMES, 0.4).eval()
    configs = [
        ('kin_v2', UncertKinWrapper(base_kin)),
        ('damp_t10', UncertKinWrapper(base_kin, damp_t=1.0)),
        ('man_g05', UncertKinWrapper(base_kin, gamma=0.5)),
        ('man_g10', UncertKinWrapper(base_kin, gamma=1.0)),
        ('man_g20', UncertKinWrapper(base_kin, gamma=2.0)),
        ('man_g10_dt1', UncertKinWrapper(base_kin, gamma=1.0, damp_t=1.0)),
        ('man_g10_sig1', UncertKinWrapper(base_kin, gamma=1.0, sigma_grow=0.5)),
        ('man_g10_brk', UncertKinWrapper(base_kin, gamma=1.0, use_brake_cap=True)),
        ('man_g10_rev', UncertKinWrapper(base_kin, gamma=1.0, use_rev_detect=True)),
        ('man_full', UncertKinWrapper(base_kin, gamma=1.0, damp_t=1.0, use_brake_cap=True, use_rev_detect=True, sigma_grow=0.5)),
    ]
    all_res = {}
    for cname, mod in configs:
        res = eval_variant(mod, args.seed, args.samples)
        all_res[cname] = res
        s2 = ' '.join(f'{r[:4]}={res[r][3]:5.2f}' for r in REGIMES)
        m2 = float(np.mean([res[r][3] for r in REGIMES]))
        m1 = float(np.mean([res[r][1] for r in REGIMES]))
        print(f'[4d-unc] {cname:14s} m1s={m1:5.2f} m2s={m2:5.2f} | {s2}', flush=True)

    ref = all_res['kin_v2']
    print('\n--- Delta 2.0s IoU vs kin_v2 ---')
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['variant', 'regime', 't0.5', 't1.0', 't1.5', 't2.0', 'd2.0_vs_v2'])
        for cname, _ in configs:
            dstr = ' '.join(f'{r[:4]}={all_res[cname][r][3]-ref[r][3]:+5.2f}' for r in REGIMES)
            dm = float(np.mean([all_res[cname][r][3] - ref[r][3] for r in REGIMES]))
            print(f'  {cname:14s} d2s={dm:+5.2f} | {dstr}')
            for r in REGIMES:
                v = all_res[cname][r]
                w.writerow([cname, r, *[f'{x:.2f}' for x in v], f'{v[3]-ref[r][3]:+.2f}'])
    print(f'[4d-unc] DONE in {time.perf_counter()-t0:.1f}s -> {args.csv}', flush=True)


if __name__ == '__main__':
    main()
