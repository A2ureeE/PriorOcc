"""Fast 4D Deep-Dive: Bayesian Precision-Gated Evacuation on eval192.

Evaluates KinematicTransport on the exact eval192 split (seed=60205000,
all 7 regimes: mixed, crowded, slow, stopped, brake, occluded, reverse).
Compares:
  - next_learned:    baseline SemanticTransport (coarse grid)
  - kin_v2_8:        current KinematicTransport (constant vacate=8.0)
  - kin_h025/h050:   horizon-decaying evacuation 8.0 * exp(-beta * (t_k - 0.5))
  - kin_res_gate:    lag-disagreement gated evacuation 8.0 / (1 + alpha * resid_var)
  - kin_both_025:    combined exp(-0.25*(t_k-0.5)) * 1/(1 + 0.5*resid_var)
  - kin_vac4:        weaker constant vacate=4.0 (control)
  - kin_vac0:        no evacuation (control)
"""
import argparse
import copy
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch
import torch.nn.functional as F


p4d = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_kinematic_4d.py'))))
history, tracks = p4d.history, p4d.tracks
TIMES, VRU, REGIMES = p4d.TIMES, p4d.VRU, p4d.REGIMES


def predict_evac(current, match, *, beta=0.0, alpha=0.0, base_vac=8.0):
    b, w, h, _, _ = current.shape
    rel = tracks.relative_logits(current)
    ident = F.affine_grid(torch.eye(2, 3).expand(b, -1, -1), (b, 1, h, w), align_corners=False)
    shared = ident[:, None].expand(-1, 4, -1, -1, -1)
    offsets, vacated = tracks.footprint_advection_fields(match, b, 17, 4, h, w)
    # Estimate per-sample lag-disagreement variance from match.history if available
    if alpha > 0.0 and hasattr(match, 'history'):
        # history: [BC, K, 2, 2] = (d1 at 0.5s, d2 at 1.0s)
        v1 = 2.0 * match.history[:, :, 0, :]
        v2 = match.history[:, :, 1, :]
        p1, p2 = match.support[..., 0], match.support[..., 1]
        prec = p1 * 0.25 + p2
        v_bar = (p1[:, :, None] * 0.25 * v1 + p2[:, :, None] * v2) / prec.clamp_min(1e-6)[:, :, None]
        rv = (p1 * 0.25 * (v1 - v_bar).square().sum(-1) + p2 * (v2 - v_bar).square().sum(-1)) / prec.clamp_min(1e-6)
        w_rv = (match.confidence * rv).sum() / match.confidence.sum().clamp_min(1e-6)
        rel_gate = float(1.0 / (1.0 + alpha * w_rv.item()))
    else:
        rel_gate = 1.0
    outs = []
    for k, tk in enumerate(TIMES):
        mobile = ident[:, None] + offsets[:, k]
        mobile = torch.where((mobile.abs() > 1.).any(-1, keepdim=True), ident[:, None], mobile)
        warped = tracks.warp_classes(rel, ident, mobile, ident)
        if base_vac > 0.0:
            scale = base_vac * rel_gate * float(torch.exp(torch.tensor(-beta * (tk - 0.5))))
            warped = torch.cat((warped[:, :, :17] - scale * vacated[:, k, None].to(warped),
                                warped[:, :, 17:]), dim=2)
        outs.append(warped.flatten(1, 2).permute(0, 3, 2, 1).reshape_as(current))
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/kinematic_evac_ablation.csv'))
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--batches', type=int, default=48)  # 48 * 4 = 192 samples/regime
    args = ap.parse_args()
    torch.set_num_threads(2)

    torch.manual_seed(0)
    next_tr = history.SemanticTransport(TIMES, .4)
    p4d.fit(next_tr, args.steps, full_res=False, seed=0)

    torch.manual_seed(0)
    kin_tr = history.KinematicTransport(TIMES, .4, use_triplet=True)
    p4d.fit(kin_tr, args.steps, full_res=True, seed=0)
    print('[evac] Fitted next_tr and kin_tr', flush=True)

    head = p4d.Predictor(channels=9, output_channels=36, hidden=16, steps=4,
                         step_seconds=.5, damped=True, track_gain=1.).eval()

    variants = [
        ('next_learned', 'next', {}),
        ('kin_v2_8',     'kin',  dict(base_vac=8.0, beta=0.0, alpha=0.0)),
        ('kin_h025',     'kin',  dict(base_vac=8.0, beta=0.25, alpha=0.0)),
        ('kin_h050',     'kin',  dict(base_vac=8.0, beta=0.50, alpha=0.0)),
        ('kin_res_g05',  'kin',  dict(base_vac=8.0, beta=0.0, alpha=0.50)),
        ('kin_both_025', 'kin',  dict(base_vac=8.0, beta=0.25, alpha=0.50)),
        ('kin_vac4',     'kin',  dict(base_vac=4.0, beta=0.0, alpha=0.0)),
        ('kin_vac0',     'kin',  dict(base_vac=0.0, beta=0.0, alpha=0.0)),
    ]
    rows_out = []
    with torch.no_grad():
        for regime in REGIMES:
            counts = torch.zeros(len(variants), 4, 3, 2)
            for i in range(args.batches):
                b_args, feats, targets = p4d.sample(60205000 + i, regime)
                m_next = next_tr(feats, b_args[2])
                m_kin = kin_tr(feats, b_args[2])
                for j, (name, kind, kw) in enumerate(variants):
                    if kind == 'next':
                        fc = head(*b_args, matches=m_next)
                    else:
                        fc = predict_evac(b_args[1], m_kin, **kw)
                    for k, logits in enumerate(fc):
                        pred = logits.argmax(-1)
                        for ci, label in enumerate(VRU):
                            a, b = pred == label, targets[k] == label
                            counts[j, k, ci, 0] += (a & b).sum()
                            counts[j, k, ci, 1] += (a | b).sum()
            scores = (counts[..., 0] * 100 / counts[..., 1].clamp_min(1)).mean(-1)
            ref = scores[1]  # kin_v2_8
            print(f'\n=== {regime} (eval192) ===')
            for j, (name, _, _) in enumerate(variants):
                v = scores[j].tolist()
                d = (scores[j] - ref).tolist()
                rows_out.append([regime, name, *[f'{x:.2f}' for x in v], *[f'{x:+.2f}' for x in d]])
                print(f'  {name:14s}: 0.5={v[0]:5.2f}({d[0]:+5.2f}) 1s={v[1]:5.2f}({d[1]:+5.2f}) '
                      f'1.5={v[2]:5.2f}({d[2]:+5.2f}) 2s={v[3]:5.2f}({d[3]:+5.2f})', flush=True)

    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['regime', 'variant', 't0.5', 't1.0', 't1.5', 't2.0',
                    'd0.5', 'd1.0', 'd1.5', 'd2.0'])
        w.writerows(rows_out)
    print(f'[evac] Saved -> {args.csv}', flush=True)


if __name__ == '__main__':
    main()
