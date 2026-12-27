"""Replay each held-out RGB pair through the actual causal student, B=1.

The v164 single-frame scorer bypasses student-level history callbacks. Keep
its JPEG decoder, frame order, measured motions and scoring support, but
call the two-frame model for both the frozen baseline and every candidate.
"""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools.eval import outer_camera_v147 as outer, outer_v167 as audit
from tools.eval.camera_ingest import decode_one
from tools.eval.sources_v154 import check

train = outer.train
INPUTS = train.ar.adapter.INPUT_KEYS


def context(p, ids, times):
    """Extract only the causal fields for one complete set of held scenes."""
    check(ids and len(ids) == len(set(ids)), 'Repeated or empty evaluation sequence')
    records = []
    for j, i in enumerate(ids):
        token = Path(p['gt_paths'][i]).parent.name
        same = j > 0 and p['scenes'][i] == p['scenes'][ids[j-1]]
        check(bool(p['has_prev'][i]) == same and (not same or ids[j-1] == i-1),
              'Missing or cross-scene previous observation')
        length = int(same) + int(same and p['has_prev'][i-1])
        if length == 2:
            check(j >= 2 and ids[j-2] == i-2 and p['scenes'][i-2] == p['scenes'][i],
                  'Missing second pose increment')
        result = dict(token=token, image_valid=torch.tensor((same, True)),
                      prev2cur=torch.eye(4).repeat(2,1,1), gaps=torch.zeros(2, dtype=torch.float64))
        for key, size in [('K',3), ('s2e',4)]:
            prev = p[key][i-1] if same else torch.eye(size).repeat(6,1,1)
            result[key] = torch.stack((prev, p[key][i]))
        for back in range(length):
            result['prev2cur'][1-back] = p['prev2cur'][i-back]
            result['gaps'][1-back] = times[i-back]-times[i-back-1]
        records.append((i, result))
    return records


def frames(items, read):
    """Consume one six-view observation at a time, resetting on scene changes."""
    old = None
    for i, row in items:
        current = read(i)
        check(current.shape == (6,256,704,3) and current.dtype == torch.uint8,
              'Expected six RGB views')
        if not bool(row['image_valid'][0]):
            old = torch.zeros_like(current)
        check(old is not None and set(row) == INPUTS-{'rgb'}, 'Missing history or extra inputs')
        yield i, dict(row, rgb=torch.stack((old,current)))
        # The GPU staging buffer is overwritten by the next decode.
        old = current.clone()


def paths_and_clock(p, ids):
    source = outer.raw.seg.source.build_index()
    check([r['gt_path'] for r in source] == p['gt_paths'], 'JPEG index order mismatch')
    return {i:outer.paths(source[i]) for i in ids}, train.fp.frame_times(p)


def audit_pixels(items, files, windows):
    """One CPU thread. Match all available training archive RGB pairs and metadata."""
    fingerprint = sha256()
    def read(i):
        pixels = np.stack([decode_one(path) for path in files[i]])
        fingerprint.update(pixels)
        return torch.from_numpy(pixels)
    checked = 0
    for i, row in frames(items,read):
        if i in windows.rows:
            old = windows.rows[i]
            check(row['token'] == old['token'] and all(
                row[k].dtype == old[k].dtype and torch.equal(row[k],old[k])
                for k in INPUTS-{'token'}), 'Native and archived observation mismatch')
            checked += 1
    return dict(frames=len(items), checked_pairs=checked, pixels=fingerprint.hexdigest())


def grid(held, scenes, anchors):
    rows = []
    for j, i in enumerate(held):
        for k in range(5 if j in anchors else 1):
            outer.validate_step(held,scenes,j,k,anchors)
            rows.append((i,held[j+k],k))
    return np.asarray(rows,np.int64)


def targets(p, held):
    labels, masks = train.score_targets(p,held)
    out = {}
    for i in held:
        gt, visible = labels[i].numpy(), masks[i].numpy()
        check(gt.shape == visible.shape == (200,200,16) and visible.dtype == bool,
              'Unexpected held label geometry')
        kept = gt[visible]
        check(len(kept) > 0 and kept.min() >= 0 and kept.max() < 18, 'Invalid visible class')
        out[i] = np.bincount(kept,minlength=18)
    return labels, masks, out


def verify(rows, counts, expected, support):
    check(rows.dtype.kind in 'iu' and np.array_equal(rows,expected), 'Mismatched scored steps')
    check(counts.dtype.kind in 'iu' and counts.shape == (len(rows),18,18) and counts.min() >= 0
          and np.array_equal(counts.sum(-1), [support[i] for i in rows[:,1]]),
          'Changed raw ground-truth support')


@torch.inference_mode()
def score(model, items, files, reader, stage, held, scenes, anchors, truth):
    check(not model.training and model.projector is None and not model.spatial.requires_prior
          and model.use_history and [i for i,_ in items] == held, 'Wrong inference model or order')
    labels,masks,support = truth
    fingerprint = sha256()
    def read(i):
        pixels = stage.read(reader, files[i])
        fingerprint.update(stage.host.numpy())
        return pixels

    rows, stats = [], []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tick = perf_counter()
    for j, (i,row) in enumerate(frames(items,read)):
        batch = train.ar.stack([row])
        check(set(batch) == INPUTS, 'Supervision in prediction')
        output, = model(return_loss=False, **batch)
        check(output['sample_token'] == row['token'] and len(output['occ_future']) == 4
              and getattr(model,'pending',None) is None
              and getattr(model.spatial,'live_transform',None) is None, 'Stale state or bad token')
        predictions = (output['occ_current'],*output['occ_future'])
        for k in range(5 if j in anchors else 1):
            outer.validate_step(held,scenes,j,k,anchors)
            t = held[j+k]
            rows.append([i,t,k])
            stats.append(outer.confusion(labels[t].numpy(),masks[t].numpy(),predictions[k]))
    torch.cuda.synchronize()
    detail = dict(frames=len(items),pixels=fingerprint.hexdigest(),
                  seconds=perf_counter()-tick,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    index, counts = np.asarray(rows,np.int64), np.stack(stats)
    verify(index,counts,grid(held,scenes,anchors),support)
    return index,counts,detail


def drift(index, current, old):
    """The L1 count difference is not a per-voxel disagreement count."""
    check(current.shape == old.shape and np.array_equal(current.sum(-1), old.sum(-1)),
          'Changed support on replay')
    delta = np.abs(current.astype(np.int64)-old.astype(np.int64))
    report = dict(matrices=len(delta), changed_matrices=int(np.any(delta,axis=(1,2)).sum()),
                  max_abs=int(delta.max()), count_l1=int(delta.sum()))
    def metrics(cm):
        return audit.aggregate(np.stack([cm[index[:,2] == k].sum(0) for k in range(5)]))[0]
    a,b = metrics(current),metrics(old)
    report.update({key:a[key]-b[key] for key in ('miou_3d','miou_4d','miou_2s')})
    return report


def contrasts(p,root,arms):
    """Pool counts per seed, then use equal-weighted seed means and paired deltas."""
    scores, classes = [], []
    bank = {m:np.zeros((2,6,5,18,18),np.int64) for m in arms}
    for arm in arms:
        for fold in outer.FOLDS:
            for seed in outer.SEEDS:
                with np.load(root/f'{fold}_{seed}_{arm}.npz',allow_pickle=False) as data:
                    ix, counts = data['index'],data['counts']
                scenes = [audit.src.SIX.index(p['scenes'][i]) for i in ix[:,0]]
                np.add.at(bank[arm][seed],(scenes,ix[:,2]),counts)
    for subset, names in audit.subsets():
        selected = [audit.src.SIX.index(x) for x in names]
        values = {}
        for arm in arms:
            for seed in outer.SEEDS:
                values[arm,seed] = audit.aggregate(bank[arm][seed,selected].sum(0))
            values[arm,'mean'] = tuple(audit.averaging([values[arm,s][i] for s in outer.SEEDS])
                                         for i in (0,1))
        for arm in arms:
            if arm == 'reflect':
                continue
            for seed in (*outer.SEEDS,'mean'):
                a,b = values[arm,seed],values['reflect',seed]
                child = dict(mode=arm,subset=subset,seed=seed)
                scores.append(dict(**child,**audit.difference(a[0],b[0])))
                for k,name in enumerate(audit.src.LABELS[:17]):
                    classes.append(dict(**child,label=name,
                                        **{end:a[1][end][k]-b[1][end][k] for end in audit.ENDS}))
    outer.report.write(root/'contrasts.csv',scores)
    outer.report.write(root/'classes.csv',classes)
