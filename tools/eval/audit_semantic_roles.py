"""Measure semantic classification separately from occupancy on mini.

Fixed GT foreground is only used to score conditional classification. Neutral
channels preserve per-pillar mass in each of the three semantic groups. This
is an inference intervention, not a retrained model without supervision.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_priorocc_v7 import bench, confusion, summary


def neutralize(state):
    if state is None:
        return None
    phys, sem = state.split([20, 51], dim=1)
    groups = sem.unflatten(1, (3, 17))
    flat = groups.mean(2, keepdim=True).expand_as(groups).flatten(1, 2)
    return torch.cat([phys, flat], dim=1)


def conditional(cm):
    if cm[-1].any() or cm[:, -1].any():
        raise ValueError('Expected occupied classes only')
    total = cm.sum()
    return dict(acc=100*np.trace(cm)/max(1, total),
                **{f'fg_{k}': v for k, v in summary(cm).items()
                   if k in ('miou17', 'ped', 'car', 'truck', 'road')})


@torch.no_grad()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, _, ids, gts, masks = bench.load_mini(args.cache, args.fold)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/'metrics.csv').open('x', newline='') as f, (args.out/'counts.csv').open('x', newline='') as c:
        raw = csv.writer(c, lineterminator='\n')
        raw.writerow(['model','seed','mode','scene','readout'] + [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        writer = None
        for path in args.checkpoints:
            bench.verify_fold(path, args.fold)
            name, seed = path.stem.rsplit('_', 1)
            if name not in ('Real_v73_conditional', 'Real_v82_order', 'Real_PriorOcc_v7_Unified', *bench.STUDENT_VARIANTS):
                raise ValueError('Unsupported model')
            model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
            model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
            model.cuda().eval()
            modes = ['clean', 'neutral'] if model.student else ['clean', 'sem_off', 'global_sem_wrong', 'neutral']
            sums = {}
            states = {}
            max_err = dict.fromkeys(modes, 0.)
            for j, i in enumerate(ids):
                x = pack['feats'][i].cuda()
                pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
                scene = pack['scenes'][i]
                same = j and ids[j-1] == i-1 and pack['scenes'][i-1] == scene and pack['has_prev'][i]
                if not same:
                    states.clear()
                mask = masks[i].numpy()
                target = gts[i].numpy()[mask]
                occupied = target < 17
                for mode in modes:
                    q = None if model.student else bench._corrupt_val_seg(
                        pack['segs'][i].float(), 'clean' if mode == 'neutral' else mode).cuda()
                    prev = states.get(mode)
                    pose = pack['prev2cur'][i] if prev is not None else None
                    def hook(module, inputs, kwargs):
                        vis, state = inputs
                        kwargs['hist_compact'] = neutralize(kwargs['hist_compact'])
                        return (vis, neutralize(state)), kwargs
                    handle = model.net.register_forward_pre_hook(hook, with_kwargs=True) if mode == 'neutral' else None
                    try:
                        y, _, _, states[mode] = model.forward_frame(x, q, pts, prev, pose)
                    finally:
                        if handle:
                            handle.remove()
                    free = y[0, ..., -1]
                    if mode == 'clean':
                        ref = free.clone()
                    err = (free-ref).abs().max().item()
                    if not torch.isfinite(y).all() or err > 1e-4:
                        raise ValueError(f'Geometry changed by {err}')
                    max_err[mode] = max(err, max_err[mode])
                    val, cls = y[0, ..., :-1].max(-1)
                    cls, joint, binary = torch.stack([cls, cls.masked_fill(free > val, 17),
                                                      cls.masked_fill(ref > 0, 17)]).byte().cpu().numpy()[:, mask]
                    cm = np.stack([confusion(target, joint), confusion(target, binary),
                                   confusion(target[occupied], cls[occupied])])
                    for key in ((mode, 'all'), (mode, scene)):
                        sums[key] = sums.get(key, 0) + cm
                    del y, free
            for (mode, scene), cms in sums.items():
                joint, binary, foreground = cms
                if not np.array_equal(binary[:, 17], sums['clean', scene][1][:, 17]):
                    raise AssertionError('Different occupation mask')
                for readout, cm in zip(('joint','binary','foreground'), cms):
                    raw.writerow([name, seed, mode, scene, readout, *cm.ravel()])
                row = dict(model=name, seed=seed, mode=mode, scene=scene,
                           max_free_logit_error=max_err[mode], joint=summary(joint)['miou17'],
                           fixed=summary(binary)['miou17'], fixed_geo=summary(binary)['geo'], **conditional(foreground))
                if writer is None:
                    writer = csv.DictWriter(f, list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                if scene == 'all':
                    print(name, seed, mode, *(round(row[k], 4) for k in ('joint','fixed','fixed_geo','acc','fg_miou17','fg_ped')), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    ap.add_argument('--fold', type=int, default=5)
    ap.add_argument('--out', required=True, type=Path)
    run(ap.parse_args())
