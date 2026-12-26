"""Replay paired mini checkpoints with separated inference and scoring memory.

Measure batch-one cached-feature -> logits, including the previous BEV warp.
Compare the usual joint MAP readout with the fixed binary occupancy decision.
All frame confusion matrices and timing traces are retained locally.
"""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench


def summary(cm):
    """Rows are camera-visible GT, columns are predictions, last class is free."""
    a = np.asarray(cm, dtype=np.int64)
    hits = np.diag(a)
    union = a.sum(0) + a.sum(1) - hits
    iou = 100 * hits / union.clip(min=1)
    occupied = a[:-1, :-1].sum()
    fp, fn = a[-1, :-1].sum(), a[:-1, -1].sum()
    return dict(miou=iou[:-1][union[:-1] > 0].mean(),
                miou17=iou[:-1].mean(),
                miou_present=iou[:-1][a[:-1].sum(1) > 0].mean(),
                geo=100 * occupied / max(occupied + fp + fn, 1),
                precision=100 * occupied / max(occupied + fp, 1),
                recall=100 * occupied / max(occupied + fn, 1),
                ped_recall=100 * hits[7] / max(a[7].sum(), 1),
                ped_precision=100 * hits[7] / max(a[:, 7].sum(), 1),
                ped_to_free=100 * a[7, -1] / max(a[7].sum(), 1),
                ped_count=int(a[7].sum()),
                ped=iou[7], car=iou[4], truck=iou[10], road=iou[11], walk=iou[13],
                classes=int((union[:-1] > 0).sum()))


def decisions(logits):
    """Flat class MAP and occupancy-first MAP, both from exactly the same output."""
    free = logits[..., -1]
    score, label = logits[..., :-1].max(-1)
    log_odds = free - torch.logsumexp(logits[..., :-1], dim=-1)
    return (label.masked_fill(free > score, 17),
            label.masked_fill(log_odds > 0, 17), log_odds.sigmoid())


def confusion(gt, pred):
    valid = (gt >= 0) & (gt < 18)
    return np.bincount(18 * gt[valid].astype(np.int64) + pred[valid], minlength=324).reshape(18, 18)


@torch.inference_mode()
def replay(model, data, mode, clean_probs, save_predictions, rgb_input=None, no_history=False):
    pack, _, ids, labels, masks = data
    prev = None
    elapsed, peak, cms, changes, predictions = [], [], [], [], []
    feature_errors = []
    for j, i in enumerate(ids):
        if no_history or not (j and ids[j-1] == i-1 and pack['scenes'][i] == pack['scenes'][i-1]
                and pack['has_prev'][i]):
            prev = None
        pose = pack['prev2cur'][i] if prev is not None else None
        seg = None if model.student else bench._corrupt_val_seg(pack['segs'][i].float(), mode).cuda()
        if rgb_input is None:
            feat = pack['feats'][i].cuda()
        else:
            encoder, records, read_images = rgb_input
            images = read_images(records[i], 'cuda')
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter_ns()
        if rgb_input is not None:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                feat = encoder(images)
        logits, depth, aux, prev = model.forward_frame(feat, seg, pts, prev, pose)
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        peak.append(torch.cuda.max_memory_allocated() / 2**20)
        if rgb_input is not None:
            ref = pack['feats'][i].float().cuda()
            err = float((feat.float() - ref).norm() / ref.norm().clamp_min(1e-8))
            if not np.isfinite(err) or err > .02:
                raise ValueError(f'Unexpected RGB features at frame {i}, relative L2 {err}')
            feature_errors.append(err)
            del images, ref
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f'Nonfinite logits {mode=} frame={i}')
        joint, binary, free = decisions(logits[0])
        valid = masks[i].numpy()
        gt = labels[i].numpy()[valid]
        pair = torch.stack((joint, binary)).byte().cpu().numpy()
        cms.append([confusion(gt, p[valid]) for p in pair])
        if save_predictions:
            predictions.append(pair[0])
        free = free.cpu().numpy()
        if mode == 'clean' and i not in clean_probs:
            clean_probs[i] = free
        changes.append(np.abs(free - clean_probs[i]).max())
        del logits, depth, aux, joint, binary, free, feat, seg, pts
    return dict(cm=np.asarray(cms), elapsed=elapsed, peak=peak, delta=changes, feature_errors=feature_errors,
                pred=np.asarray(predictions, dtype=np.uint8), ids=ids,
                scenes=[pack['scenes'][i] for i in ids])


def make_rows(artifact, pack, model, seed, mode, digest):
    ids = artifact['ids']
    names = np.asarray([pack['scenes'][i] for i in ids])
    for scene in ['all', *np.unique(names)]:
        take = np.ones(len(ids), dtype=bool) if scene == 'all' else names == scene
        cm = artifact['cm'][take].sum(0)
        for j, readout in enumerate(['joint', 'binary']):
            row = dict(model=model, seed=seed, mode=mode, scene=scene, frames=int(take.sum()),
                       readout=readout, **summary(cm[j]),
                       max_dfree=np.max(np.asarray(artifact['delta'])[take]))
            if scene == 'all' and mode == 'clean':
                row.update(ms=np.median(artifact['elapsed'][5:]),
                           p90_ms=np.percentile(artifact['elapsed'][5:], 90),
                           peak_mib=max(artifact['peak']))
            row['checkpoint_sha256'] = digest
            if len(artifact.get('feature_errors', ())):
                row['input'] = 'RGB-BF16'
                row['max_feature_relative_l2'] = np.max(np.asarray(artifact['feature_errors'])[take])
            yield row


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for path in args.checkpoints:
        bench.verify_fold(path, args.fold)
    data = bench.load_mini(args.cache, args.fold)
    pack = data[0]
    rgb_input = None
    if args.rgb:
        from tools.eval.check_priorocc_v7_images import source, rgb
        records = source.build_index()
        if [r['gt_path'] for r in records] != pack['gt_paths']:
            raise ValueError('Unexpected RGB sample identities')
        rgb_input = source.FrozenFlashOccBackbone(source.CKPT_PATH).cuda().eval(), records, rgb
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / 'audit.csv').open('w', newline='') as f:
        writer = None
        for path in args.checkpoints:
            variant, seed = path.stem.rsplit('_', 1)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            model = bench.RealV7BenchModel(variant, pack['depth_w'], pack['depth_b'])
            model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            if args.no_history:
                variant += '_nohistory'
            if args.assignment is not None:
                if not isinstance(getattr(model, 'lifter', None), bench.pv7.QuantileLifterV7):
                    raise ValueError('Assignment interventions require quantile transport')
                model.lifter.assignment = args.assignment
                variant += '_' + args.assignment
            if args.lift is not None:
                if not hasattr(model, 'fused'):
                    raise ValueError('Lift ablation requires a full K4 model')
                model.fused = args.lift == 'fused'
                variant += '_' + args.lift
            model.cuda().eval()
            probs = {}
            modes = ('clean',) if args.clean_only or model.student else ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off')
            for mode in modes:
                artifact = replay(model, data, mode, probs, not args.timings_only, rgb_input, args.no_history)
                np.savez_compressed(args.out / f'{variant}_{seed}_{mode}.npz', **artifact)
                rows = list(make_rows(artifact, pack, variant, seed, mode, digest))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                print(f'{path.stem} {mode} joint={rows[0]["miou"]:.3f} binary={rows[1]["miou"]:.3f}'
                      f' dPfree={rows[0]["max_dfree"]:.6g}', flush=True)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    parser.add_argument('--fold', type=int, choices=range(len(bench.VALIDATION_GROUPS)), default=0)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lift', choices=('fused', 'unfused'))
    parser.add_argument('--assignment', choices=('independent', 'reverse'),
                        help='Change class assignment on current and history frames, keeping marginals')
    parser.add_argument('--clean-only', action='store_true')
    parser.add_argument('--no-history', action='store_true', help='Reset previous state before every frame')
    parser.add_argument('--rgb', action='store_true',
                        help='Time normalized RGB through BF16 R50/FPN and FP32 occupancy. Prior remains offline.')
    parser.add_argument('--timings-only', action='store_true', help='Omit raw prediction volumes')
    run(parser.parse_args())
