"""Fit causal probability transport for current and future Occ3D from frozen mini predictions.

Per horizon, mix four hypotheses: three ego-registered observations and
persistence at the same local coordinates. No class bias, no future pose.
An absent observation has zero weight, not a vote for empty space.
"""
import argparse
from collections import deque
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_priorocc_mini as fc
from tools.eval.audit_priorocc_v7 import bench

# Partition of Occ3D ids. These are mobility categories, not motion labels.
GROUPS = (0,0,2,1,1,1,2,2,0,1,1,0,0,0,0,0,0,3)
METHODS = ('static', 'blind', 'semantic')


def index_map(poses, k, nx, ny, device):
    previous, delta = map(fc.planar, poses)
    future = np.linalg.matrix_power(delta, k)
    source = np.arange(nx*ny, dtype=np.int32).reshape(nx, ny)
    maps = [fc.warp(source, future @ t, fill=-1)
            for t in (np.eye(3), delta, delta @ previous)]
    return torch.as_tensor(np.stack(maps, axis=-1).reshape(-1, 3), device=device)


def gather(frames, indices, voxels=None):
    """Oldest to newest XYZC frames. Index -1 denotes missing support."""
    newest = frames[-1]
    nz, c = newest.shape[2:]
    if voxels is None:
        candidates = [x.reshape(-1,nz,c).index_select(0, i.clamp_min(0).long()) *
                      (i >= 0)[:,None,None] for x, i in zip(reversed(frames), indices.T)]
        candidates.append(newest.reshape(-1,nz,c))
        return torch.stack(candidates, 2).reshape(-1,4,c)
    pillar, z = voxels // nz, voxels % nz
    candidates = [x.reshape(-1,c)[i.clamp_min(0)*nz+z] * (i >= 0)[:,None]
                  for x, i in zip(reversed(frames), indices[pillar].T)]
    return torch.stack([*candidates, newest.reshape(-1,c)[voxels]], 1)


class Transport(nn.Module):
    """All predictors agree => unchanged. Learned parameters only route evidence."""
    def __init__(self, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.routes = nn.Parameter(torch.zeros(5, 2 if method == 'static' else 4,
                                                4 if method == 'semantic' else 1))
        self.register_buffer('groups', torch.tensor(GROUPS if method == 'semantic' else (0,)*18))

    def forward(self, candidates, k):
        # Keep an identity-frame fallback even when no registered map covers the target.
        x = candidates[:, ::3] if self.method == 'static' else candidates
        w = self.routes[k].softmax(0).index_select(1, self.groups)
        available = (x.amax(-1, keepdim=True) > 0)
        votes = (x*w).sum(1) / (available*w).sum(1).clamp_min(1e-10)
        return votes / votes.sum(1, keepdim=True).clamp_min(1e-10)


def objective(p, y):
    """Log overlap plus likelihood. Exclude absent categories from macro log IoU."""
    hit = p.gather(1, y[:, None]).flatten()
    tp = p.new_zeros(18).scatter_add_(0, y, hit)
    gt = p.new_zeros(18).scatter_add_(0, y, torch.ones_like(hit))
    union = gt + p.sum(0) - tp
    present = gt[:-1] > 0
    log_iou = tp[:-1].clamp_min(1e-8).log() - union[:-1].clamp_min(1.).log()
    return -hit.clamp_min(1e-8).log().mean() - (log_iou*present).sum()/present.sum().clamp_min(1)


@torch.no_grad()
def stream(model, pack, ids, anchors, prior='clean'):
    """Window length exactly 3 even when using the internal v7.3 history branch."""
    window = deque(maxlen=3)
    state = None
    wanted = set(anchors)
    for j, i in enumerate(ids):
        if not j or pack['scenes'][i] != pack['scenes'][ids[j-1]]:
            state = None
            window.clear()
        feat = pack['feats'][i].cuda()
        points = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
        seg = None if model.student else bench._corrupt_val_seg(pack['segs'][i].float(), prior).cuda()
        pose = pack['prev2cur'][i] if state is not None else None
        logits, _, _, state = model.forward_frame(feat, seg, points, state, pose)
        full = logits[0].softmax(-1).half()
        single = full if pose is None else model.forward_frame(feat, seg, points)[0][0].softmax(-1).half()
        window.append((single, full))
        if j in wanted:
            if len(window) == 3:
                yield j, (window[0][0], window[1][1], window[2][1]), pack['prev2cur'][ids[j-1:j+1]].numpy()
            else:
                # Full 3D validation also covers scene starts. Missing evidence
                # gets zero mass rather than replicating a prediction.
                empty = torch.zeros_like(full)
                deltas = np.repeat(np.eye(4)[None], 2, axis=0)
                if len(window) == 2:
                    deltas[-1] = pack['prev2cur'][i].numpy()
                yield j, (empty, window[0][0] if len(window) == 2 else empty, full), deltas


def samples(streaming, ids, labels, masks, size, seed):
    rng = np.random.default_rng(seed)
    sets = [[] for _ in range(5)]
    for j, frames, poses in streaming:
        for k, dataset in enumerate(sets):
            i = ids[j+k]
            gt = labels[i].numpy().ravel()
            visible = np.flatnonzero(masks[i].numpy().ravel() & (gt < 18))
            sampled = rng.choice(visible, size, replace=False)
            ix = index_map(poses, k, *frames[-1].shape[:2], 'cuda')
            x = gather(frames, ix, torch.as_tensor(sampled, device='cuda'))
            y = torch.as_tensor(gt[sampled], dtype=torch.long, device='cuda')
            dataset.append((x, y))
    return [(torch.cat(xs),torch.cat(ys)) for xs,ys in (zip(*d) for d in sets)]


def fit(sets, seed, epochs, heads=None):
    g = torch.Generator(device='cuda').manual_seed(seed)
    heads = heads or {m: Transport(m) for m in METHODS}
    models = {m: h.cuda() for m,h in heads.items()}
    opt = torch.optim.Adam([p for h in models.values() for p in h.parameters() if p.requires_grad], lr=.03)
    for ep in range(epochs):
        permutations = [torch.randperm(len(x), generator=g, device='cuda') for x, y in sets]
        for offset in range(0,len(sets[0][0]), 16384):
            opt.zero_grad(set_to_none=True)
            loss = 0.
            for k, (x, y) in enumerate(sets):
                ix = permutations[k][offset:offset+16384]
                p, t = x[ix], y[ix]
                loss = loss + sum(objective(m(p,k), t) for m in models.values())
            loss.backward()
            opt.step()
        if not torch.isfinite(loss):
            raise ValueError('Non-finite training loss')
    return models


@torch.no_grad()
def evaluate(streaming, models, ids, labels, masks, scenes, seed, raw, anchors):
    totals = {}
    valid = set(anchors)
    for j, frames, poses in streaming:
        for k in range(5 if j in valid else 1):
            ix = index_map(poses, k, *frames[-1].shape[:2], 'cuda')
            x = gather(frames, ix)
            preds = {name: head(x,k).argmax(-1) for name, head in models.items()}
            preds['mean'] = x.sum(1,dtype=torch.float32).argmax(-1)
            preds['copy'] = x[:,0].argmax(-1).masked_fill(x[:,0].amax(-1) == 0, 17)
            # Validation GT is only accessed after dense predictions.
            i = ids[j+k]
            gt = labels[i].numpy().ravel()
            keep = masks[i].numpy().ravel() & (gt < 18)
            ref = gt[keep].astype(np.int32)*18
            outputs = torch.stack(list(preds.values())).byte().cpu().numpy()
            for name, pred in zip(preds,outputs):
                cm = np.bincount(ref + pred[keep],minlength=324).reshape(18,18)
                raw.writerow([seed,scenes[j],ids[j],i,name,k,*cm.ravel()])
                groups = ['all', scenes[j]] if j in valid else []
                if not k:
                    groups += ['full_3d', 'full_3d/'+scenes[j]]
                for scene in groups:
                    key = scene, name, k
                    totals[key] = totals.get(key, 0) + cm
            del x, preds
    return totals


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, tr, va, labels, masks = bench.load_mini(args.cache, args.fold)
    train_scenes, train_anchors = fc.chronology(pack, tr)
    scenes, anchors = fc.chronology(pack, va)
    if set(scenes) & set(train_scenes):
        raise ValueError('Scene overlap')
    print('Train and validation anchors', len(train_anchors), len(anchors), flush=True)
    for path in args.checkpoints:
        bench.verify_fold(path, args.fold)
    args.out.mkdir(parents=True, exist_ok=False)
    with gzip.GzipFile(filename=str(args.out/'counts.csv.gz'), mode='wb', mtime=0) as buf, \
            io.TextIOWrapper(buf, newline='') as text, (args.out/'metrics.csv').open('x', newline='') as f:
        raw = csv.writer(text, lineterminator='\n')
        raw.writerow(['seed','scene','anchor','target','method','step'] +
                     [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        writer = None
        for path in args.checkpoints:
            name, seed = path.stem.rsplit('_',1)
            seed = int(seed)
            if name not in ('Real_v73_conditional', 'Real_v82_order', *bench.STUDENT_VARIANTS):
                raise ValueError('Unsupported checkpoint')
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            model.eval().cuda()
            start = time.perf_counter()
            data = samples(stream(model, pack, tr, train_anchors), tr, labels, masks, args.samples, seed)
            print('Sampled training windows', time.perf_counter()-start, flush=True)
            heads = None
            if args.risk_from:
                from tools.eval.forecast_semantic_risk import make_heads
                heads = make_heads(args.risk_from,path,digest,args.fold,train_scenes)
            models = fit(data, seed, args.epochs, heads)
            del data
            checkpoint = dict(model=name, seed=seed, fold=args.fold, sha256=digest, train_scenes=sorted(set(train_scenes)),
                              epochs=args.epochs, samples=args.samples, train_anchors=len(train_anchors),
                              routes={m: h.record() if args.risk_from else h.routes.tolist() for m,h in models.items()})
            with (args.out/f'{name}_{seed}.json').open('x') as dest:
                json.dump(checkpoint, dest, indent=2, allow_nan=False)
            print('Fitted on training GT', time.perf_counter()-start, flush=True)
            totals = evaluate(stream(model,pack,va,range(len(va))),models,va,labels,masks,scenes,seed,raw,anchors)
            for (scene, method, k), cm in totals.items():
                n = sum(scene in ('all',scenes[j]) for j in anchors)
                if scene.startswith('full_3d'):
                    n = len(va) if scene == 'full_3d' else scenes.count(scene.split('/')[1])
                row = dict(model=name, seed=seed, scene=scene, anchors=n, method=method, seconds=.5*k,
                           **fc.metrics(cm), checkpoint_sha256=digest)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
                if scene in ('all','full_3d'):
                    print(seed,method,scene,k,*(round(row[x],3) for x in ('miou17','geo','dynamic8','ped')), flush=True)
            f.flush()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, default=bench.CACHE_FILE)
    ap.add_argument('--fold', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--risk-from', type=Path, help='Use frozen routes from a matching training run')
    ap.add_argument('--samples', type=int, default=2048, help='Uniform visible voxels per train anchor per step')
    run(ap.parse_args())
