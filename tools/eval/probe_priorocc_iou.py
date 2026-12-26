"""Frozen decision diagnostics with class utilities fitted on train frames only.

For a posterior p, assigning one extra voxel to class c changes the
intersection by p_c and the union by 1-p_c in expectation. Linearize the
foreground IoU objective at the *train* confusion matrix. This local
approximation need not be valid for a simultaneous change to many voxels.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.audit_priorocc_v7 import confusion, summary


def utility_coefficients(cm):
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diag(cm)[:-1]
    union = (cm.sum(0) + cm.sum(1))[:-1] - tp
    valid = cm[:-1].sum(1) > 0
    unit = union.clip(min=1)
    iou = tp / unit
    return np.where(valid, (1. + iou) / unit, 0.), np.where(valid, -iou / unit, -np.inf)


def readouts(logits, weights, slope, offset):
    old = logits.argmax(-1)
    p = (logits.float() - weights.log()).softmax(-1)
    gain, cls = (p[..., :-1] * slope + offset).max(-1)
    return dict(joint=old, inverse_weight=p.argmax(-1),
                utility=cls.masked_fill(gain <= 0., 17),
                fixed_geometry=cls.masked_fill(old == 17, 17))


def frames(model, pack, ids, mode):
    state = None
    for j, i in enumerate(ids):
        if not (j and ids[j-1] == i-1 and pack['scenes'][i-1] == pack['scenes'][i] and pack['has_prev'][i]):
            state = None
        pose = pack['prev2cur'][i] if state is not None else None
        seg = bench._corrupt_val_seg(pack['segs'][i].float(), mode).cuda()
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
        logits, _, _, state = model.forward_frame(pack['feats'][i].cuda(), seg, pts, state, pose)
        yield i, logits[0]


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, tr, va, labels, masks = bench.load_mini(args.cache)
    weights = bench.occupied_weights(labels, masks, tr).cuda()
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'metrics.csv').open('x', newline='') as f, (args.out/'train.csv').open('x', newline='') as g:
        writer = None
        raw = csv.writer(g, lineterminator='\n')
        raw.writerow(['checkpoint', 'gt', 'weight'] + [f'pred_{i}' for i in range(18)])
        for path in args.checkpoints:
            bench.verify_fold(path)
            var = path.stem.rsplit('_', 1)[0]
            model = bench.RealV7BenchModel(var, pack['depth_w'], pack['depth_b'])
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            model.cuda().eval()
            w = weights if var in bench.WEIGHTED_VARIANTS else torch.ones_like(weights)
            cm = np.zeros((18, 18), np.int64)
            for i, logits in frames(model, pack, tr, 'clean'):
                mask = masks[i].numpy()
                cm += confusion(labels[i].numpy()[mask], logits.argmax(-1).byte().cpu().numpy()[mask])
            for i, row in enumerate(cm):
                raw.writerow([path.stem, i, w[i].item(), *row])
            a, b = [torch.as_tensor(t, dtype=torch.float32, device='cuda') for t in utility_coefficients(cm)]
            for mode in args.modes:
                cms = {}
                for i, logits in frames(model, pack, va, mode):
                    preds = readouts(logits, w, a, b)
                    mask = masks[i].numpy()
                    for name, pred in preds.items():
                        counts = confusion(labels[i].numpy()[mask], pred.byte().cpu().numpy()[mask])
                        for scene in ('all', pack['scenes'][i]):
                            key = (scene, name)
                            cms[key] = cms.get(key, 0) + counts
                for (scene, name), counts in cms.items():
                    row = dict(checkpoint=path.stem, mode=mode, scene=scene, readout=name, **summary(counts))
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    if scene == 'all':
                        print(path.stem, mode, name, 'mIoU / fixed17 / geo / ped',
                              *(round(row[k], 3) for k in ('miou', 'miou17', 'geo', 'ped')), flush=True)
            del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    parser.add_argument('--modes', nargs='+', default=['clean'],
                        choices=('clean', 'local_vru_miss', 'sem_off', 'global_sem_wrong'))
    run(parser.parse_args())
