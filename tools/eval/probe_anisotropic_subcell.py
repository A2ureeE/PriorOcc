"""Validate Innovation B: Anisotropic zero-parameter sub-cell factorization.

Uses the exact same 20 sparse semantic pixel samples per cell already drawn for q
to obtain 4 horizontal sub-column presence scores for upright thin VRU classes
(motorcycle=6, pedestrian=7). Shifts only the horizontal projection offset of
VRU-associated depth bins within the cell, keeping the fixed triangular 3-site
BEVPool budget (29 depths) and zero new trainable parameters.

Includes strict matched negative & noise controls:
  - baseline:      standard directional offsets + triangular 3-site footprint
  - aniso_clean:   horizontal sub-column placement for VRU depth bins
  - aniso_flat:    zero column contrast with frozen aniso_clean weights
  - aniso_flip:    left-right flipped columns with frozen aniso_clean weights
  - aniso_adj25/50: local horizontal adjacent-column swap error
  - aniso_perm50:  random non-identity column permutation error
  - aniso_student: 4 horizontal columns predicted from coarse (d, q) only
"""
import argparse
import csv
from itertools import permutations
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


c = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_footprint_context.py'))))
s, probe, m = c.s, c.probe, c.m
gr = SimpleNamespace(**runpy.run_path(str(s.PLUGIN / 'models/model_utils/ground_rows.py')))
MOTO, PED = 6, 7
VRU_CLASSES = (MOTO, PED)
TRAIN = range(395000, 395048)
TEST = range(396000, 396064)
STUDENT_TRAIN = range(394500, 394548)
CASES = ('clean', 'yaw')
MODES = ('baseline', 'aniso_clean', 'aniso_flat', 'aniso_flip',
         'aniso_adj25', 'aniso_adj50', 'aniso_perm50', 'aniso_student')

ADJ_COL_SWAPS = torch.tensor([[1, 0, 2, 3], [0, 2, 1, 3], [0, 1, 3, 2]], dtype=torch.long)
NON_ID_COL_PERMS = torch.tensor([p for p in permutations(range(4)) if p != (0, 1, 2, 3)],
                                dtype=torch.long)


def observed_cols(labels):
    """Centered 4-sub-column presence contrast for (moto=6, ped=7) from the 20 sparse pixels."""
    out = []
    for cls_id in VRU_CLASSES:
        frac, n = gr.col_targets(labels, (s.sim.H, s.sim.W), cls_id, cols=4)
        mean = (frac * n).sum(1, True) / n.sum(1, True).clamp_min(1.)
        col = torch.where(n > 0, frac, mean)
        out.append(col - col.mean(1, True))
    return torch.stack(out, 1)  # [N, 2, 4, H, W]


def perturb_cols(cols, kind, seed):
    if kind == 'clean':
        return cols
    if kind == 'flat':
        return torch.zeros_like(cols)
    if kind == 'flip':
        return cols.flip(2)
    gen = torch.Generator().manual_seed(seed + 881023)
    n, k, r, h, w = cols.shape
    out = cols.clone()
    if kind.startswith('adj_'):
        prob = int(kind.split('_')[1]) / 100.
        mask = torch.rand(n, k, h, w, generator=gen) < prob
        choice = torch.randint(0, 3, (n, k, h, w), generator=gen)
        perm = ADJ_COL_SWAPS[choice].permute(0, 1, 4, 2, 3)
        swapped = cols.gather(2, perm)
        out = torch.where(mask[:, :, None], swapped, out)
    elif kind.startswith('perm_'):
        prob = int(kind.split('_')[1]) / 100.
        mask = torch.rand(n, k, h, w, generator=gen) < prob
        choice = torch.randint(0, len(NON_ID_COL_PERMS), (n, k, h, w), generator=gen)
        perm = NON_ID_COL_PERMS[choice].permute(0, 1, 4, 2, 3)
        permuted = cols.gather(2, perm)
        out = torch.where(mask[:, :, None], permuted, out)
    else:
        raise ValueError(f'Unknown col perturbation: {kind}')
    return out


def train_col_student(ids=STUDENT_TRAIN, steps=1000):
    """Predict 4 horizontal sub-columns for (moto, ped) from coarse (d, q) only."""
    torch.manual_seed(4129)
    patches, labels, freqs = [], [], []
    for seed in ids:
        item = s.sim.scene(seed, layout=m.training_cross)
        d, q, _ = s.perturb(item.p[None], item.q[None], seed)
        d = .9 * d + .05 * d.mean((-2, -1), keepdim=True) + .05 / s.sim.D
        q = .95 * q + .05 / 17
        patches.append(F.unfold(torch.cat((d, q), 1), 3, padding=1)[0].T)
        _, label = s.sim.render(seed, layout=m.training_cross)
        sparse = label.masked_fill(~s.sim.pixel_split(seed)[1], 255)
        labels.append(sparse.reshape(s.sim.H, 8, s.sim.W, 8).transpose(1, 2).reshape(-1, 8, 8))
        freqs.append(item.q.flatten(1).T)
    x, y, target = map(torch.cat, (patches, labels, freqs))
    hidden = nn.Conv2d(s.sim.D + 17, 64, 3, padding=1)
    last = nn.Conv2d(64, 17, 1)
    params = list(hidden.parameters()) + list(last.parameters())
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    for step in range(1, steps + 1):
        idx = torch.randint(len(x), (256,))
        h = F.linear(x[idx], hidden.weight.flatten(1), hidden.bias).relu()
        logits, _, col_scores = gr.grouped_anisotropic_logits(
            h[:, :, None, None], last.weight, last.bias, rows=4, cols=4, col_classes=VRU_CLASSES)
        coarse = -(target[idx] * logits.flatten(1).log_softmax(1)).sum(1).mean()
        loss = coarse + gr.subcol_loss(col_scores, y[idx], class_ids=VRU_CLASSES)
        for p in params:
            p.grad = None
        loss.backward()
        with torch.no_grad():
            for p, (mu, var) in zip(params, moments):
                mu.lerp_(p.grad, .1)
                var.lerp_(p.grad.square(), .001)
                lr = .004 * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                p.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)

    @torch.no_grad()
    def predict(d, q):
        h = hidden(torch.cat((d, q), 1)).relu()
        _, _, col_scores = gr.grouped_anisotropic_logits(
            h, last.weight, last.bias, rows=4, cols=4, col_classes=VRU_CLASSES)
        return col_scores
    return predict


def anisotropic_offsets(d, q, assignment, base_offsets, col_contrast, temperature=4.0):
    """Refine horizontal offset dx for depth bins assigned to VRU classes (moto, ped).

    For each depth bin d and cell (h, w), compute the conditional probability
    P(c | d) = q_c * (1 + rank_d * tilt_c) for c in {6, 7}, and blend dx_base
    toward the sub-column centroid offset du_c of those upright thin classes.
    """
    if col_contrast is None:
        return base_offsets
    dx_base, dy_base = base_offsets
    du = gr.subcol_offsets(col_contrast, temperature=temperature)  # [B, 2, H, W]
    r = assignment.rank  # [B, D, H, W]
    total_w = torch.zeros_like(dx_base)
    weighted_du = torch.zeros_like(dx_base)
    for j, cls_id in enumerate(VRU_CLASSES):
        qc = q[:, cls_id:cls_id + 1]  # [B, 1, H, W]
        tc = assignment.tilt[:, cls_id:cls_id + 1]
        p_c_given_d = (qc * (1. + r * tc)).clamp_min(0.)
        weighted_du = weighted_du + p_c_given_d * du[:, j:j + 1]
        total_w = total_w + p_c_given_d
    weighted_du = weighted_du / total_w.clamp_min(1e-6)
    gate = (total_w / (total_w + 0.05)).clamp(0., 1.)
    dx_out = ((1. - gate) * dx_base + gate * weighted_du).clamp(-.5, .5)
    return (dx_out, dy_base)


def dataset(ids, case, col_mode, predict=None):
    """Build dataset with optional horizontal sub-column placement for VRU classes."""
    varied = case == 'yaw'
    layout = probe.g.bend

    def split(seed, depth, semantic):
        assoc, base_off = c.a.r.directional_split(depth, semantic)
        if col_mode == 'baseline':
            return assoc, base_off
        if col_mode == 'student':
            cc = predict(depth, semantic)
        else:
            _, label = s.sim.render(seed, varied=varied, layout=layout)
            sparse = label.masked_fill(~s.sim.pixel_split(seed)[1], 255)[None]
            cc = perturb_cols(observed_cols(sparse), col_mode, seed)
        offsets = anisotropic_offsets(depth, semantic, assoc, base_off, cc)
        return assoc, offsets

    def project(*args):
        return c.a.lift(*args, 'tri')

    return s.prepare(ids, 'subcell-balanced-lean', 'yaw' if varied else 'clean',
                     perturbed=True, dense=True, volume=True, layout=layout,
                     split_override=split, lift_override=project)


@torch.no_grad()
def eval_with_ped_coverage(nets, data, ids, varied=False):
    """Evaluate 18-way confusion histograms + per-person zero-hit coverage."""
    truth = data.target[:, 1]
    stride = (s.NX + 2) * (s.NY + 2)
    scene_idx = data.col // stride
    iy = (data.col % stride) % (s.NY + 2) - 1
    preds = [torch.cat([net(data, idx).argmax(1)
                        for idx in torch.arange(len(truth)).split(16384)]) for net in nets]
    hist = np.stack([probe.g.histograms(data, y, len(ids)) for y in preds])
    # Per-person coverage (near <20m, mid 20-30m, far >=30m)
    owners = []
    for j, seed in enumerate(ids):
        rng = torch.Generator().manual_seed(843105 + seed)
        offset = .4 * torch.rand(2, generator=rng) - .2
        v_ids, v_tgt, v_own = s.volume_targets(seed, offset, varied=varied, instances=True, layout=probe.g.bend)
        owners.append(v_own)
    owner = torch.cat(owners)
    ped_stats = []  # per seed: [total_people, zero_hit, mean_recall, far_people, far_zero_hit]
    for y in preds:
        tot = zero = far_tot = far_zero = 0
        recalls = []
        for j in range(len(ids)):
            m_s = (scene_idx == j) & (owner > 0)
            if not m_s.any():
                continue
            for pid in owner[m_s].unique():
                pm = m_s & (owner == pid)
                hits = (y[pm] == PED).sum().item()
                n_vox = pm.sum().item()
                y_mean = iy[pm].float().mean().item() * 0.4
                tot += 1
                zero += int(hits == 0)
                recalls.append(hits / max(n_vox, 1))
                if y_mean >= 30.:
                    far_tot += 1
                    far_zero += int(hits == 0)
        ped_stats.append([tot, zero, float(np.mean(recalls)) if recalls else 0., far_tot, far_zero])
    return hist, np.array(ped_stats)


def run(folder, out_csv):
    predict = train_col_student()
    print('Trained anisotropic col student', flush=True)
    # Fit 3 models: baseline, aniso_clean, aniso_student
    fit_data = {
        'baseline': dataset(TRAIN, 'clean', 'baseline'),
        'aniso_clean': dataset(TRAIN, 'clean', 'clean'),
        'aniso_student': dataset(TRAIN, 'clean', 'student', predict=predict),
    }
    models = {k: probe.g.road.fit(v) for k, v in fit_data.items()}
    print('Fitted baseline, aniso_clean, aniso_student', flush=True)
    del fit_data

    mode_spec = {
        'baseline': ('baseline', 'baseline'),
        'aniso_clean': ('aniso_clean', 'clean'),
        'aniso_flat': ('aniso_clean', 'flat'),
        'aniso_flip': ('aniso_clean', 'flip'),
        'aniso_adj25': ('aniso_clean', 'adj_25'),
        'aniso_adj50': ('aniso_clean', 'adj_50'),
        'aniso_perm50': ('aniso_clean', 'perm_50'),
        'aniso_student': ('aniso_student', 'student'),
    }
    results = {k: {} for k in MODES}
    covs = {k: {} for k in MODES}
    for case in CASES:
        for mode, (w_key, c_kind) in mode_spec.items():
            d = dataset(TEST, case, c_kind, predict=predict)
            h, cv = eval_with_ped_coverage(models[w_key], d, TEST, varied=(case == 'yaw'))
            results[mode][case] = h
            covs[mode][case] = cv
            sc = s.metrics(h.sum(1))
            cm = cv.mean(0)
            print(f'ANISO {case:5s} {mode:14s} miou={sc["miou"].mean():.3f} '
                  f'ped={sc["pedestrian"].mean():.2f} moto={sc["motorcycle"].mean():.2f} '
                  f'geo={sc["geometry"].mean():.2f} road={sc["road"].mean():.2f} '
                  f'zero={cm[1]:.1f}/{cm[0]:.0f} rec={100*cm[2]:.1f}% far_z={cm[4]:.1f}/{cm[3]:.0f}', flush=True)
            del d

    np.savez_compressed(folder / 'aniso.npz',
                        **{f'{m}__{c}': results[m][c] for m in MODES for c in CASES},
                        **{f'cov__{m}__{c}': covs[m][c] for m in MODES for c in CASES})

    pairs = [('baseline', m) for m in MODES[1:]] + [('aniso_flat', 'aniso_clean'), ('aniso_flip', 'aniso_clean')]
    rows_out = []
    for case in CASES:
        for ref, alt in pairs:
            st = s.paired_metrics(results[ref][case], results[alt][case])
            for metric in ('miou', 'geometry', 'pedestrian', 'ped_precision', 'ped_recall',
                           'motorcycle', 'road', 'sidewalk', 'barrier', 'car', 'truck', 'wall', 'vegetation'):
                v = st[metric]
                if v['interval'] is None:
                    continue
                rows_out.append([case, ref, alt, metric,
                                 f'{v["before"]:.5f}', f'{v["after"]:.5f}', f'{v["delta"]:.5f}',
                                 f'{v["interval"][0]:.5f}', f'{v["interval"][1]:.5f}',
                                 *[f'{x:.5f}' for x in v['seeds']]])
            # Append per-person zero-hit counts
            ca, cb = covs[ref][case].mean(0), covs[alt][case].mean(0)
            for idx, name in ((1, 'ped_zero_hits'), (2, 'ped_person_recall'), (4, 'ped_far_zero_hits')):
                scale = 100. if idx == 2 else 1.
                rows_out.append([case, ref, alt, name,
                                 f'{ca[idx]*scale:.4f}', f'{cb[idx]*scale:.4f}', f'{(cb[idx]-ca[idx])*scale:.4f}',
                                 '', '', '', '', ''])

    with out_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'reference', 'candidate', 'metric', 'before', 'after', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        w.writerows(rows_out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/anisotropic_subcell.csv'))
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    run(args.folder, args.csv)
