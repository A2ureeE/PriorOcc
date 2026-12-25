"""Diagnose the motorcycle retraining regression under clipped subrow ground maps.

Compares four matched training regimes on identical scenes and initializations:
  1. sharp_full:       full Readout trained on sharp inputs
  2. frozen_transfer:  sharp_full weights evaluated unchanged on clipped inputs
  3. last_layer_refit: trunk frozen from sharp_full; only layers[4] refit on clipped
  4. full_refit:       full Readout trained from scratch on clipped inputs

Also audits input feature energy/Laplacian, trunk weight L2-norm share, and
per-class minibatch gradient L2-norms on layers[0].
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


thin = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_thin_structure.py'))))
c, s, probe, rows = thin.c, thin.s, thin.probe, thin.rows
MOTO, PED, ROAD, WALK, FREE = 6, 7, 11, 13, 17
CASES = ('bend', 'junction', 'transverse', 'reverse')
REGIMES = ('sharp_full', 'frozen_transfer', 'last_layer_refit', 'full_refit')
SPLITS = {
    'repeat': (range(389000, 389048), range(390000, 390064)),
    'fresh': (range(391000, 391048), range(392000, 392064)),
}
# Ground input indices in the 36-channel Readout feature vector:
# [0..1]=context, [2..18]=plus (11->13, 13->15), [19..35]=minus (11->30, 13->32)
GROUND_IDX = [13, 15, 30, 32]
MOTO_IDX = [2 + MOTO, 19 + MOTO]
PED_IDX = [2 + PED, 19 + PED]
NON_GROUND_IDX = [i for i in range(36) if i not in GROUND_IDX]


def fit_with_audit(data, seed, steps=1000, freeze_from=None, record_grads=False):
    """Exact replica of s.fit(..., grouped=True, stratified=True) with optional trunk freeze & grad audit."""
    torch.manual_seed(seed)
    net = s.Readout(height=False, width=36, grouped=True)
    if freeze_from is not None:
        net.load_state_dict(freeze_from.state_dict())
        for layer in list(net.layers)[:4]:
            for p in layer.parameters():
                p.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    moments = [(torch.zeros_like(w), torch.zeros_like(w)) for w in params]
    sizes = torch.bincount(data.target[:, 1], minlength=18)
    counts = sizes.float()
    pool = data.target[:, 1].argsort()
    start = sizes.cumsum(0) - sizes
    grad_rows = []
    audit_steps = {100, 500, 1000} if record_grads else set()
    for step in range(1, steps + 1):
        cls = torch.multinomial(counts.sqrt(), 1024, replacement=True)
        idxs = pool[start[cls] + (torch.rand(1024) * counts[cls]).long().minimum(sizes[cls] - 1)]
        if step in audit_steps:
            # Measure gradient L2-norm on layers[0].weight per target group
            w0 = net.layers[0].weight
            gt = data.target[idxs, 1]
            groups = {
                'ground': (gt == ROAD) | (gt == WALK),
                'moto': gt == MOTO,
                'ped': gt == PED,
                'other_fg': (gt < FREE) & (gt != ROAD) & (gt != WALK) & (gt != MOTO) & (gt != PED),
                'free': gt == FREE,
            }
            for gname, gmask in groups.items():
                if not gmask.any():
                    continue
                net.zero_grad()
                sc = net(data, idxs[gmask])
                # Scale by group share in the 1024-row batch for comparable contribution
                gl = F.cross_entropy(sc, gt[gmask], reduction='sum') / 1024.
                gl.backward()
                gw = w0.grad.detach()
                # Also split gradient into ground-input vs non-ground-input columns
                # Grouped layer[0]: weight shape [32, 19*9]. Columns 2..18 are 17 class channels
                # repeating across 9 stencil slots.
                gw_3d = gw.view(32, 9, 19)
                g_col_norm = float(gw_3d[:, :, [13, 15]].norm())
                ng_idx = [j for j in range(19) if j not in (13, 15)]
                ng_col_norm = float(gw_3d[:, :, ng_idx].norm())
                grad_rows.append((seed, step, gname, int(gmask.sum()),
                                  float(gw.norm()), g_col_norm, ng_col_norm))
        score = net(data, idxs)
        loss = F.cross_entropy(score, data.target[idxs, 1])
        net.zero_grad()
        loss.backward()
        with torch.no_grad():
            for w, (mu, var) in zip(params, moments):
                mu.lerp_(w.grad, .1)
                var.lerp_(w.grad.square(), .001)
                lr = .004 * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                w.addcdiv_(mu, var.sqrt() + 1e-8, value=-lr)
    for p in net.parameters():
        p.requires_grad_(True)
    return net.eval(), grad_rows


def weight_share(net):
    """L2-norm share of layers[0].weight on ground vs non-ground input channels."""
    w = net.layers[0].weight.detach().view(32, 9, 19)
    g_norm = float(w[:, :, [13, 15]].norm())
    m_norm = float(w[:, :, [2 + MOTO]].norm())
    p_norm = float(w[:, :, [2 + PED]].norm())
    total = float(w.norm())
    return g_norm, m_norm, p_norm, total


def feature_stats(data, n_scenes):
    """RMS, std, and 3x3 spatial Laplacian energy on active [n_scenes, NX+2, NY+2, 36] grid."""
    grid = data.features.view(n_scenes, s.NX + 2, s.NY + 2, 36)[:, 1:-1, 1:-1]
    out = []
    # Average across plus/minus halves for each semantic class
    for label, idx in (('road', [13, 30]), ('walk', [15, 32]), ('moto', MOTO_IDX), ('ped', PED_IDX)):
        x = grid[..., idx].mean(-1)  # [S, NX, NY]
        mean = float(x.mean())
        std = float(x.std())
        rms = float(x.square().mean().sqrt())
        # 3x3 spatial Laplacian (excluding outer border)
        lap = (4 * x[:, 1:-1, 1:-1] - x[:, :-2, 1:-1] - x[:, 2:, 1:-1]
               - x[:, 1:-1, :-2] - x[:, 1:-1, 2:])
        lap_rms = float(lap.square().mean().sqrt())
        out.append((label, mean, std, rms, lap_rms))
    return out


def confusion_flow(h, cls):
    """Exact FN/FP flow decomposition from [3, count, 18, 18] histogram."""
    total = h.sum(1)  # [3, 18, 18]
    tp = total[:, cls, cls]
    gt = total[:, cls, :].sum(1)
    pred = total[:, :, cls].sum(1)
    to_free = total[:, cls, FREE]
    to_ground = total[:, cls, ROAD] + total[:, cls, WALK]
    to_other = gt - tp - to_free - to_ground
    from_free = total[:, FREE, cls]
    from_ground = total[:, ROAD, cls] + total[:, WALK, cls]
    from_other = pred - tp - from_free - from_ground
    iou = 100. * tp / np.maximum(gt + pred - tp, 1.)
    prec = 100. * tp / np.maximum(pred, 1.)
    rec = 100. * tp / np.maximum(gt, 1.)
    return dict(iou=iou, prec=prec, rec=rec, tp=tp, fn=gt - tp, fp=pred - tp,
                to_free=to_free, to_ground=to_ground, to_other_fg=to_other,
                from_free=from_free, from_ground=from_ground, from_other_fg=from_other)


@torch.no_grad()
def eval_hist(nets, item, count):
    truth = item.target[:, 1]
    preds = [torch.cat([net(item, idx).argmax(1)
                        for idx in torch.arange(len(truth)).split(16384)]) for net in nets]
    return np.stack([probe.g.histograms(item, y, count) for y in preds])


def run(folder, splits, reg_csv, mech_csv):
    reg_rows = []
    mech_rows = []
    for split_name in splits:
        train_ids, test_ids = SPLITS[split_name]
        data, maps = thin.dataset(train_ids, 'train', lambda d, q: torch.zeros(len(d), 4, *d.shape[-2:]))
        sharp_data = probe.feature(data, maps, 'sharp')
        clip_data = probe.feature(data, maps, 'clipped')
        del data, maps
        for tag, item in (('sharp', sharp_data), ('clipped', clip_data)):
            for label, mean, std, rms, lap in feature_stats(item, len(train_ids)):
                mech_rows.append([split_name, 'input_train', tag, label, '', '',
                                  f'{mean:.6f}', f'{std:.6f}', f'{rms:.6f}', f'{lap:.6f}'])

        sharp_nets, refit_last, full_nets = [], [], []
        for seed in range(3):
            sn, sgrads = fit_with_audit(sharp_data, seed, record_grads=True)
            ln, _ = fit_with_audit(clip_data, seed, freeze_from=sn, record_grads=False)
            fn, fgrads = fit_with_audit(clip_data, seed, record_grads=True)
            sharp_nets.append(sn)
            refit_last.append(ln)
            full_nets.append(fn)
            for tag, net in (('sharp_full', sn), ('full_refit', fn)):
                gn, mn, pn, tot = weight_share(net)
                mech_rows.append([split_name, 'weight_norm', tag, f'seed{seed}', '', '',
                                  f'{gn/tot:.6f}', f'{mn/tot:.6f}', f'{pn/tot:.6f}', f'{tot:.6f}'])
            for tag, gl in (('sharp_full', sgrads), ('full_refit', fgrads)):
                for sd, step, gname, cnt, norm, gcol, ngcol in gl:
                    mech_rows.append([split_name, 'grad_norm', tag, gname, f'seed{sd}', f'step{step}',
                                      f'{cnt}', f'{norm:.6f}', f'{gcol:.6f}', f'{ngcol:.6f}'])
            print(f'[{split_name}] Fitted seed {seed}', flush=True)
        del sharp_data, clip_data

        models = {
            'sharp_full': (sharp_nets, 'sharp'),
            'frozen_transfer': (sharp_nets, 'clipped'),
            'last_layer_refit': (refit_last, 'clipped'),
            'full_refit': (full_nets, 'clipped'),
        }
        hists = {r: {} for r in REGIMES}
        for case in CASES:
            data, maps = thin.dataset(test_ids, case, lambda d, q: torch.zeros(len(d), 4, *d.shape[-2:]))
            if case == 'bend':
                for tag in ('sharp', 'clipped'):
                    it = probe.feature(data, maps, tag)
                    for label, mean, std, rms, lap in feature_stats(it, len(test_ids)):
                        mech_rows.append([split_name, 'input_test', tag, label, '', '',
                                          f'{mean:.6f}', f'{std:.6f}', f'{rms:.6f}', f'{lap:.6f}'])
                    del it
            items = {k: probe.feature(data, maps, k) for k in ('sharp', 'clipped')}
            for r in REGIMES:
                nets, src = models[r]
                h = eval_hist(nets, items[src], len(test_ids))
                hists[r][case] = h
                m = s.metrics(h.sum(1))
                print(f'[{split_name}] {r} {case} miou={m["miou"].mean():.3f} '
                      f'moto={m["motorcycle"].mean():.3f} ped={m["pedestrian"].mean():.3f}', flush=True)
            del data, maps, items

        np.savez_compressed(folder / f'moto_{split_name}.npz',
                            **{f'{r}_{case}': hists[r][case] for r in REGIMES for case in CASES})

        for case in CASES:
            ref_h = hists['sharp_full'][case]
            for r in REGIMES:
                h = hists[r][case]
                st = s.paired_metrics(ref_h, h)
                for metric in ('miou', 'geometry', 'road', 'sidewalk', 'motorcycle', 'pedestrian'):
                    val = st[metric]
                    lo, hi = val['interval'] if val['interval'] else (np.nan, np.nan)
                    reg_rows.append([split_name, case, r, metric,
                                     f'{val["before"]:.5f}', f'{val["after"]:.5f}', f'{val["delta"]:.5f}',
                                     f'{lo:.5f}', f'{hi:.5f}', *[f'{x:.5f}' for x in val['seeds']]])
                for cname, cls in (('moto', MOTO), ('ped', PED)):
                    cf = confusion_flow(h, cls)
                    rf = confusion_flow(ref_h, cls)
                    for k in ('prec', 'rec', 'to_free', 'to_ground', 'to_other_fg',
                              'from_free', 'from_ground', 'from_other_fg'):
                        diff = cf[k] - rf[k]
                        reg_rows.append([split_name, case, r, f'{cname}_{k}',
                                         f'{rf[k].mean():.3f}', f'{cf[k].mean():.3f}', f'{diff.mean():.3f}',
                                         '', '', *[f'{x:.3f}' for x in diff]])

    with reg_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['split', 'case', 'regime', 'metric', 'sharp_full', 'value', 'delta',
                    'low95', 'high95', 'seed0', 'seed1', 'seed2'])
        w.writerows(reg_rows)
    with mech_csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['split', 'kind', 'tag', 'group', 'seed', 'step', 'col0', 'col1', 'col2', 'col3'])
        w.writerows(mech_rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--splits', nargs='+', choices=tuple(SPLITS), default=['repeat', 'fresh'])
    ap.add_argument('--reg-csv', type=Path, required=True)
    ap.add_argument('--mech-csv', type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.folder.mkdir(parents=True, exist_ok=True)
    run(args.folder, args.splits, args.reg_csv, args.mech_csv)
