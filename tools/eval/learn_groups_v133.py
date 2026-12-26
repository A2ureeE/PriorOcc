"""CPU-only vehicle grouping experiment on the six fold-5 training scenes.

Supervision and features are the v12.2 observations. The new four-way term
distinguishes three vulnerable road users from one pooled vehicle category.
Deployment uses either one head, a folded head or an explicit decision guard.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import learn_teacher_v122 as base


VRU = (2, 6, 7)
VEHICLE = (3, 4, 10)
SHARED = base.SHARED_MOVABLE
VRU_COLS = tuple(SHARED.index(k) for k in VRU)
VEHICLE_COLS = tuple(SHARED.index(k) for k in VEHICLE)
OTHER = tuple(k for k in range(17) if k not in VRU)
REFERENCE = ('plain', 'coarse', 'within', 'within_row', 'within_wrong')
GROUPS = {name+suffix: (name, source)
          for name in ('ordinary', 'tied', 'stop')
          for suffix, source in (('', 'within'), ('_wrong', 'within_wrong'), ('_row', 'within_row'))
          if (name, suffix) != ('ordinary', '_row')}
ARMS = (*REFERENCE, *GROUPS)
FOLD_SOURCES = ('within', 'within_row', 'within_wrong', 'stop', 'stop_row', 'stop_wrong')
LOCK_SOURCES = ('within', 'within_row', 'within_wrong')
SEEDS = (0, 1, 2, 3)
ROOT = Path('experiment_reports/v133_heads')


def group_loss(z, q, policy):
    """Unscaled extra CE. Only the vehicle block's surrogate gradient varies."""
    if (z.ndim != 4 or z.size(1) != 17 or q.shape != (len(z), 6, *z.shape[-2:])
            or policy not in ('ordinary', 'tied', 'stop')):
        raise ValueError('Expected paired 17-way scores and six teacher masses')
    vehicle = z[:, VEHICLE].float()
    pool = vehicle.logsumexp(1, keepdim=True)
    if policy == 'stop':
        pool = pool.detach()
    elif policy == 'tied':
        mean = vehicle.mean(1, keepdim=True)
        pool = pool.detach() + (mean-mean.detach())
    scores = torch.cat([z[:, VRU].float(), pool], 1)
    q = q.detach().float()
    target = torch.cat([q[:, VRU_COLS], q[:, VEHICLE_COLS].sum(1, keepdim=True)], 1)
    return -(target*scores.log_softmax(1)).sum(1).mean()


def fold_head(coarse, candidate):
    """Keep every non-VRU row and transfer candidate VRU-to-vehicle contrasts."""
    if coarse.shape != (17, 257) or candidate.shape != coarse.shape:
        raise ValueError('Expected a pair of linear heads with bias in column 257')
    result = coarse.clone()
    offset = (coarse[list(VEHICLE)]-candidate[list(VEHICLE)]).mean(0)
    result[list(VRU)] = candidate[list(VRU)] + offset
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite folded weights')
    return result


def lock_decisions(before, after):
    """Do not change the originally selected shared/nonshared membership."""
    if before.shape != after.shape:
        raise ValueError('Expected the same cells in both decisions')
    change = np.isin(before, SHARED) & np.isin(after, SHARED)
    return np.where(change, after, before)


def fit(frames, seed, arm):
    """Use the original optimizer, frame sequence and supervision for all arms."""
    if arm in REFERENCE:
        return base.fit(frames, seed, arm)
    policy, source = GROUPS[arm]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = torch.nn.Linear(256, 17)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=base.EPOCHS*len(frames))
    curve = []
    for _ in range(base.EPOCHS):
        total = 0.
        for i in rng.permutation(list(frames)):
            frame = frames[i]
            z = model(frame.x).movedim(-1, 1)
            value = base.training_loss(z, frame, 'coarse') + .25*group_loss(z, getattr(frame, source), policy)
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
            total += value.item()
        if not np.isfinite(total):
            raise ValueError('Nonfinite training objective')
        curve.append(total/len(frames))
    return model.eval(), curve


def head_matrix(model):
    return torch.cat([model.weight, model.bias[:, None]], 1).detach()


@torch.inference_mode()
def probabilities(weight, features):
    """All test inputs are frozen RGB features. Reproduce the trained GEMM layout."""
    w = weight[:, :-1].contiguous()
    b = weight[:, -1].contiguous()
    return torch.cat([F.linear(x, w, b).softmax(-1).reshape(-1, 17) for x in features])


def prediction_hash(p):
    return hashlib.sha256(memoryview(p.numpy())).hexdigest()


def archived_hashes():
    hashes = {}
    for name in ('v122_extended', 'v122_replicate'):
        archive = Path('experiment_reports')/name/'manifest.json'
        if archive.is_file():
            runs = json.loads(archive.read_text())['runs']
            hashes.update({k: v['prediction_sha256'] for k, v in runs.items()})
    return hashes


def quick_scores(y, p):
    live = y.sum(1) > 0
    y, pred = y[live], p[live].argmax(1)
    hit = torch.bincount(pred, weights=y[torch.arange(len(y)), pred].double(), minlength=17)
    mass = y.double().sum(0)
    fp = torch.bincount(pred, minlength=17) - hit
    return dict(cells=len(y), bus_tp=hit[3].item(), bus_fp=fp[3].item(),
                ped_tp=hit[7].item(), ped_fp=fp[7].item(),
                ped_iou=(hit[7]/(mass[7]+fp[7])).item() if mass[7] else None)


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def run(out, seeds=SEEDS):
    if len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError('Use distinct nonnegative seeds')
    setup()
    out.mkdir()
    src = [Path(__file__), Path(base.__file__), Path(base.cs.__file__), Path(base.guard.__file__),
           Path(base.b.__file__), Path(base.b.surface.__file__), Path('tests/test_learn_groups_v133.py'),
           Path('doc/priorocc_v133_groups.md'), base.RGB]
    meta = dict(started=datetime.now(timezone.utc).isoformat(), argv=sys.argv, torch=torch.__version__,
                numpy=np.__version__, python=sys.version, device='cpu', threads=torch.get_num_threads(),
                env={k: os.getenv(k) for k in ('PYTHONHASHSEED', 'CUDA_VISIBLE_DEVICES',
                                               'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                seeds=seeds, arms=ARMS, epochs=base.EPOCHS, shared=SHARED, vru=VRU, vehicle=VEHICLE,
                sha256={str(f.resolve().relative_to(Path.cwd())): base.digest(f) for f in src},
                folds={}, runs={}, outputs={})
    (out/'plan.md').write_bytes(Path('doc/priorocc_v133_groups.md').read_bytes())
    ids, scenes, x, y, city = base.load(meta)
    archived = archived_hashes()
    matched = 0
    with (out/'training.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['scene', 'seed', 'arm', 'cells', 'bus_tp', 'bus_fp',
                                               'ped_tp', 'ped_fp', 'ped_iou'], lineterminator='\n')
        writer.writeheader()
        for held in sorted({scenes[i] for i in ids}):
            train, test = base.split(ids, scenes, held)
            meta['folds'][held] = dict(train=train, test=test)
            frames = base.prepare_train(train, x, y, city, extended=True)
            target = torch.cat([y[i].movedim(1, -1).reshape(-1, 17) for i in test])
            for seed in seeds:
                weights = {}
                for arm in ARMS:
                    start = time.perf_counter()
                    model, curve = fit(frames, seed, arm)
                    seconds = time.perf_counter()-start
                    matrix = head_matrix(model)
                    p = probabilities(matrix, [x[i] for i in test])
                    if not torch.isfinite(p).all():
                        raise ValueError('Invalid held-out prediction')
                    key = f'{held}_{seed}_{arm}'
                    digest = prediction_hash(p)
                    if arm in REFERENCE and key in archived:
                        if digest != archived[key]:
                            raise ValueError('Reference prediction drift: '+key)
                        matched += 1
                    meta['runs'][key] = dict(seconds=seconds, curve=curve, prediction_sha256=digest)
                    weights[arm] = matrix.numpy()
                    row = quick_scores(target, p)
                    writer.writerow(dict(scene=held, seed=seed, arm=arm, **row))
                    f.flush()
                    print(held, seed, arm, round(seconds, 2), 's',
                          'TP bus/ped', round(row['bus_tp'], 1), round(row['ped_tp'], 1), flush=True)
                name = f'{held}_{seed}.npz'
                np.savez_compressed(out/name, **weights)
                meta['outputs'][name] = base.digest(out/name)
            del frames
    meta['matched_reference_predictions'] = matched
    meta['outputs'].update({k: base.digest(out/k) for k in ('training.csv', 'plan.md')})
    meta['ended'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    print(len(meta['runs']), 'trained heads,', matched, 'identical to v12.2 references')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    args = parser.parse_args()
    run(args.out, tuple(args.seeds))
