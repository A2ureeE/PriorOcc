"""Prototype & Benchmark: Innovation-Gated Kalman + Causal Deceleration 4D Kinematics.

Directly targets the two remaining 4D weaknesses identified in independent audit #6:
  - brake   (-2.06 2s IoU vs next_learned)
  - reverse (-3.02 2s IoU vs next_learned)
using ONLY the exact existing 3-frame lifted 2D semantic pairs (d1, d2, p1, p2) from
KinematicTransport — zero extra peak matching, zero extra runtime cost, zero GT/box labels!

Physical formulation (causal 3-frame kinematics):
  - Observed displacements: d1 = x(t) - x(t-0.5s),  d2 = x(t) - x(t-1.0s)
  - Two velocity estimates:
      v_recent = 2 * d1               (over [t-0.5, t])
      v_prev   = 2 * (d2 - d1)        (over [t-1.0, t-0.5])
      a_obs    = 2 * (v_recent - v_prev) = 4 * (2*d1 - d2)   (m/s^2 in cells/s^2)
  - Key insight on brake & reverse:
      * Under **reverse** (sudden reversal), v_recent and v_prev DISAGREE (||v_r - v_p|| large
        and dot(v_r, v_p) < 0). Standard inverse-variance fusion blindly averages the old forward
        velocity into v, producing huge overshoot! Innovation gating trusts v_recent when
        the acceleration innovation exceeds threshold sigma_a.
      * Under **brake** (deceleration), dot(a_obs, v_recent) < 0. Standard constant-velocity
        extrapolation overshoots past the stopping point! A causal non-reversing deceleration
        horizon integrates speed(tau) = max(0, ||v|| + a_par * tau) over [0, t] (soft-clamped),
        never falsely driving a braking car backwards!
"""
import argparse
import csv
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


p4 = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_kinematic_4d.py'))))
history, tracks = p4.history, p4.tracks
TIMES, REGIMES = p4.TIMES, p4.REGIMES
sample, predict_full_res = p4.sample, p4.predict_full_res
evaluate = p4.evaluate if hasattr(p4, 'evaluate') else None


class KinematicAccelWrapper(torch.nn.Module):
    """Wraps KinematicTransport with zero-cost 3-frame innovation-gated Kalman + causal decel."""
    def __init__(self, base_transport, *, mode='v2', lam_innov=0.0, k_dec=0.0,
                 rev_shrink=0.0, a_gate=1.0, use_v_recent_floor=False):
        super().__init__()
        self.base = base_transport
        self.mode = mode
        self.lam_innov = lam_innov
        self.k_dec = k_dec
        self.rev_shrink = rev_shrink
        self.a_gate = a_gate
        self.use_v_recent_floor = use_v_recent_floor
        self.register_buffer('times', base_transport.times.clone(), persistent=False)

    @torch.no_grad()
    def forward(self, features, priors):
        m = self.base(features, priors)
        if self.mode == 'v2':
            return m
        d1 = m.history[:, :, 0]  # x(t) - x(t-0.5)
        d2 = m.history[:, :, 1]  # x(t) - x(t-1.0)
        p1 = m.support[..., 0]
        p2 = m.support[..., 1]

        v_rec = 2.0 * d1
        v_prev = 2.0 * (d2 - d1)
        v_avg = d2
        # Inverse-variance baseline (exact v2 weights: 0.25 vs 1.0)
        w1 = p1 * 0.25
        w2 = p2 * 1.0

        dv = v_rec - v_prev                       # innovation vector (cells/s)
        dv_sq = dv.square().sum(-1)               # ||dv||^2
        # Innovation confidence: only trust acceleration when both lags matched well
        match_ok = (p1 * p2).sqrt()
        # Smooth switch toward recent velocity when v_rec and v_prev disagree (maneuver / reverse / brake)
        innov_frac = (dv_sq / (dv_sq + self.a_gate ** 2)).clamp(0., 1.) * match_ok
        # Cosine alignment between recent and previous velocities
        v_rec_n = v_rec.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        v_prev_n = v_prev.norm(dim=-1, keepdim=True).clamp_min(1e-4)
        cos_dir = (v_rec * v_prev).sum(-1) / (v_rec_n[..., 0] * v_prev_n[..., 0])
        is_reversal = (-cos_dir).clamp_min(0.) * match_ok

        # Blend v_base (v2 lag fusion) -> v_rec under strong innovation
        v_v2 = (v_rec * w1[..., None] + v_avg * w2[..., None]) / (w1 + w2).clamp_min(1e-8)[..., None]
        if self.use_v_recent_floor:
            alpha = (self.lam_innov * innov_frac).clamp(0., 1.)
        else:
            alpha = (self.lam_innov * (dv_sq / (dv_sq + self.a_gate ** 2)) * (p1 > 0.05).float()).clamp(0., 1.)
        v_est = (1.0 - alpha[..., None]) * v_v2 + alpha[..., None] * v_rec

        # Shrink speed smoothly on detected reversal (avoid overshooting into wrong lane)
        if self.rev_shrink > 0:
            v_est = v_est * (1.0 - self.rev_shrink * is_reversal[..., None]).clamp_min(0.1)

        # Stationary gate preserved directly from base match ratio
        base_f = m.future  # [BC, T, K, 2]
        # Recover exact trust = ||base_f[:,0]|| / ||v_v2 * 0.5|| (clipped safely to [0, 1])
        v2_s = (v_v2.norm(dim=-1) * 0.5).clamp_min(1e-4)
        trust = (base_f[:, 0].norm(dim=-1) / v2_s).clamp(0., 1.)
        # Note: if reversal happened, base GLRT sees huge resid_var -> raises eff_var -> lowers t_move!
        # Preserve moving mask on active matches so innovation-gated v_rec isn't killed by resid_var.
        times = self.times.view(1, -1, 1, 1)  # [1, T, 1, 1]
        if self.k_dec > 0:
            # Causal parallel deceleration: a_par = 2 * dot(v_rec - v_prev, u_v)
            u_v = v_est / v_est.norm(dim=-1, keepdim=True).clamp_min(1e-4)
            a_par = 2.0 * (dv * u_v).sum(-1)  # cells/s^2, negative = braking
            dec_rate = (-a_par).clamp_min(0.) * innov_frac  # only brake when braking
            speed0 = v_est.norm(dim=-1)  # [BC, K]
            # Exact stopping time t_stop = speed0 / dec_rate; integral of max(0, v - a*t)
            a_eff = self.k_dec * dec_rate[:, None, :]  # [BC, T, K]
            s0 = speed0[:, None, :]
            t_b = times.squeeze(-1)  # [1, T, 1]
            t_eff = torch.where(a_eff > 1e-4, torch.minimum(t_b, s0 / a_eff.clamp_min(1e-4)), t_b)
            dist = s0 * t_eff - 0.5 * a_eff * t_eff.square()
            proposed = u_v[:, None, :, :] * dist[..., None]
        else:
            proposed = v_est[:, None, :, :] * times

        future = proposed * trust[:, None, :, None]
        return history.KinematicTracks(m.xy, m.centres, m.history, m.support, future, m.radius)


def eval_variant(mod, seed0, n_samples):
    """Exact mobile VRU IoU metric matching probe_kinematic_4d.py (VRU = (2, 6, 7))."""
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
        scores = (counts[..., 0] * 100.0 / counts[..., 1].clamp_min(1.0)).mean(-1).numpy()
        out[reg] = scores
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--samples', type=int, default=64)
    ap.add_argument('--seed', type=int, default=60205000)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_accel_ablation.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)

    t0 = time.perf_counter()
    # Evaluate exact zero-shot (init) KinematicTransport first — matches probe_kinematic_4d.py!
    base_kin = history.KinematicTransport(TIMES, 0.4).eval()
    base_next = history.SemanticTransport(TIMES, 0.4).eval()

    configs = [
        ('next_init', base_next, None),
        ('kin_v2', KinematicAccelWrapper(base_kin, mode='v2'), None),
        ('kal_i05_a15', KinematicAccelWrapper(base_kin, mode='k', lam_innov=0.5, a_gate=1.5), None),
        ('kal_i08_a15', KinematicAccelWrapper(base_kin, mode='k', lam_innov=0.8, a_gate=1.5), None),
        ('kal_i10_a10', KinematicAccelWrapper(base_kin, mode='k', lam_innov=1.0, a_gate=1.0), None),
        ('kal_dec05', KinematicAccelWrapper(base_kin, mode='k', lam_innov=0.8, a_gate=1.5, k_dec=0.5), None),
        ('kal_dec10', KinematicAccelWrapper(base_kin, mode='k', lam_innov=0.8, a_gate=1.5, k_dec=1.0), None),
        ('kal_dec05_rev', KinematicAccelWrapper(base_kin, mode='k', lam_innov=0.8, a_gate=1.5, k_dec=0.5, rev_shrink=0.5), None),
        ('kal_dec10_rev', KinematicAccelWrapper(base_kin, mode='k', lam_innov=1.0, a_gate=1.0, k_dec=1.0, rev_shrink=0.5), None),
    ]

    all_res = {}
    print(f'[4d-acc] Evaluating {len(configs)} configs x {len(REGIMES)} regimes x {args.samples} samples (seed={args.seed})', flush=True)
    for cname, mod, _ in configs:
        res = eval_variant(mod, args.seed, args.samples)
        all_res[cname] = res
        s2 = ' '.join(f'{r[:4]}={res[r][3]:5.2f}' for r in REGIMES)
        mean2 = float(np.mean([res[r][3] for r in REGIMES]))
        print(f'[4d-acc] {cname:15s} mean2s={mean2:5.2f} | {s2}', flush=True)

    ref = all_res['kin_v2']
    print('\n--- Delta 2.0s IoU vs kin_v2 ---')
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['variant', 'regime', 't0.5', 't1.0', 't1.5', 't2.0', 'd2.0_vs_v2'])
        for cname, _, _ in configs:
            dstr = ' '.join(f'{r[:4]}={all_res[cname][r][3]-ref[r][3]:+5.2f}' for r in REGIMES)
            dm = float(np.mean([all_res[cname][r][3] - ref[r][3] for r in REGIMES]))
            print(f'  {cname:15s} dmean={dm:+5.2f} | {dstr}')
            for r in REGIMES:
                v = all_res[cname][r]
                w.writerow([cname, r, *[f'{x:.2f}' for x in v], f'{v[3]-ref[r][3]:+.2f}'])
    print(f'[4d-acc] DONE in {time.perf_counter()-t0:.1f}s -> {args.csv}', flush=True)


if __name__ == '__main__':
    main()
