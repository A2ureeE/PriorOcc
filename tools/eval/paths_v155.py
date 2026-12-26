"""Cross open and winner temporal heads at fixed same-seed camera inputs.

One student forward per real frame, one previous posterior per scene.
Donor tensors outside head.* are never applied or copied into the host.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_swap_v144 as base

ROOTS = {'open': base.WORK, 'winner': Path('work_dirs/v143_finetune')}
LEARNED = {'routes', 'bias', 'agreement', 'direction', 'occupancy.routes', 'occupancy.bias'}


def checkpoint(mode, seed):
    path = ROOTS[mode]/mode/f'student_{seed}.pt'
    meta = json.loads(path.with_suffix('.json').read_text())
    if ((meta['mode'], meta['seed']) != (mode, seed) or meta['model'] != 'Real_v96_both'
            or (meta['fold'], meta['ego'], meta['train_anchors']) != (5, 'acceleration', 206)
            or set(meta['train_scenes']) & set(sum(base.PAIRS, ()))
            or meta.get('use_history', True) is not True
            or meta['windows'] != base.digest(base.MANIFEST) or meta['sha256'] != base.digest(path)):
        raise ValueError('Wrong checkpoint, training history or RGB manifest')
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True), meta


def replace_head(host, state):
    """Both learned parts must be present. Fixed class grouping must agree."""
    donor = deepcopy(host)
    donor.load_state_dict({k[5:]: v for k, v in state.items() if k.startswith('head.')},
                          strict=True)
    if (host.mode, host.occupancy.mode) != ('flux', 'dual') or set(dict(host.named_parameters())) != LEARNED:
        raise ValueError('Wrong temporal readout')
    for key, value in host.named_buffers():
        if not torch.equal(value, donor.get_buffer(key)):
            raise ValueError('Non-matching head buffer '+key)
    changed = {k: float((v.detach()-donor.get_parameter(k).detach()).abs().max())
               for k, v in host.named_parameters()}
    return donor.eval(), changed


def student(ar, mode, seed):
    other = 'winner' if mode == 'open' else 'open'
    state, src = checkpoint(mode, seed)
    model = ar.core.CameraStudentCore('Real_v96_both', state)
    model.load_state_dict(state, strict=True)
    del state
    state, dst = checkpoint(other, seed)
    for key in ('backbone_origin', 'spatial_origin', 'route_origin', 'train_scenes'):
        if src[key] != dst[key]:
            raise ValueError('Mismatched origin '+key)
    donor, changed = replace_head(model.head, state)
    checksums = {mode: src['sha256'], other: dst['sha256']}
    return model.eval(), {mode: model.head, other: donor}, checksums, changed


def history(prev, now, valid):
    if bool(valid) != (prev is not None):
        raise ValueError('History must match the scene boundary')
    return prev if valid else torch.zeros_like(now)


def decide(rows, head, k):
    """PathHead.decide on the four normalized rows consumed by flux and dual.

    Retain the reference normalization even before argmax. Semantic decisions
    cannot alter a dual free decision, so evaluate them only for occupied sites.
    """
    a, b, c, d = rows
    dual = head.occupancy
    w = dual.routes[k].softmax(0)
    score = ((a*w[0]+b*w[1])+(c*w[2]+d*w[3]))*dual.bias.exp()
    label = (score/score.sum(-1, keepdim=True).clamp_min(1e-10)).argmax(-1)
    keep = label != 17
    a, b, c, d = (x[keep] for x in rows)
    w = head.routes[k].softmax(0)
    g, h = head.agreement[k].index_select(1, head.groups)
    s, t = head.direction[k].index_select(1, head.groups)

    def correction(x, y, magnitude, direction):
        valid = (x.amax(-1, keepdim=True) > 0) & (y.amax(-1, keepdim=True) > 0)
        change = (x-y)*valid
        return (magnitude*change.abs()+direction*change).exp()

    world = (a*w[0]+b*w[1])*correction(a, b, g, s)
    local = (c*w[2]+d*w[3])*correction(c, d, h, t)
    score = (world+local)*head.bias.exp()
    label[keep] = (score/score.sum(-1, keepdim=True).clamp_min(1e-10))[:, :17].argmax(-1)
    return label


def readouts(pair, table, indices, heads, k):
    """Host probabilities and positional queries are identical in both arms."""
    nz = pair[0].shape[2]
    prev, now = (p.reshape(-1, 18) for p in pair)
    parts = {name: [] for name in heads}
    for v in torch.from_numpy(indices).split(16384):
        z = v % nz
        i, j = table[v//nz, :2].unbind(1)
        a = now[i.clamp_min(0)*nz+z]*(i >= 0)[:, None]
        b = prev[j.clamp_min(0)*nz+z]*(j >= 0)[:, None]
        x = torch.stack((a, b, now[v], prev[v]), 1).float()
        rows = (x/x.sum(-1, keepdim=True).clamp_min(1e-8)).unbind(1)
        for name, head in heads.items():
            parts[name].append(decide(rows, head, k).byte().numpy())
    return {name: np.concatenate(rows) for name, rows in parts.items()}


def scene_run(ar, model, heads, seq, scene, entries, files, strata, writer, totals, start):
    prev = None
    checked = 0
    n = [0]*5
    for j, i in enumerate(seq):
        row = base.window(i, entries, files)
        if bool(row['gaps'][0] > 0) != (j >= 2):
            raise ValueError('Invalid motion history')
        motion = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(), row['gaps'].numpy(),
                                               'acceleration') if j >= 2
                  else row['prev2cur'][-1].numpy())
        feat = model.encoder(ar.adapter.normalize_views(row['rgb'][None, -1], 'cpu'))
        points = ar.adapter.frustum(row['s2e'][None, -1], row['K'][None, -1], 'cpu')
        now = model.spatial.forward_frame(feat, None, points)[0][0]
        now = now.float().softmax(-1).half().contiguous()
        pair = (history(prev, now, row['image_valid'][0]), now)
        del feat, points, row
        for k, (t, gt, visible) in enumerate(base.load_targets(
                files, base.targets(seq, j), strata.labels, strata.masks)):
            valid = np.flatnonzero(visible & (gt < 18))
            table = ar.fp.indices(motion, k, 200, 200, 'cpu')
            ref = gt[valid].astype(np.int32)*18
            predictions = readouts(pair, table, valid, heads, k)
            spot = slice(None, None, 257)
            votes = ar.fp.query(pair, table, torch.from_numpy(valid[spot]))
            for name, pred in predictions.items():
                exact = heads[name].decide(votes, k).numpy()
                if not np.array_equal(exact, pred[spot]):
                    raise ValueError('Fast readout disagrees with PathHead.decide')
                checked += len(exact)
                cm = np.bincount(ref+pred, minlength=324)
                writer.writerow([scene, i, t, name, k, *cm])
                base.paired_motion(strata, totals, valid, pred, i, t, scene, k, name)
            n[k] += 1
        strata.labels.pop(i)
        strata.masks.pop(i)
        prev = now
        del pair
        if (j+1) % 3 == 0:
            base.release_memory()
        if (j+1) % 10 == 0 or j == 2:
            print(scene, j+1, 'elapsed', round(time.monotonic()-start, 2),
                  'peak MiB', round(base.memory_mib(), 1), flush=True)
        if base.memory_mib() > 1950:
            raise MemoryError('Approaching 2 GB limit')
    strata.cache.clear()
    return np.array(n), checked


@torch.inference_mode()
def run(mode, seed, out):
    from tools.eval import rgb_archive as ar
    from tools.eval.audit_path_motion import Strata
    start = time.monotonic()
    pack, groups, ids, files, entries = base.load_split()
    strata = Strata(pack, ids, {}, {})
    model, heads, checksums, changes = student(ar, mode, seed)
    print(mode, seed, 'max absolute differences', changes, flush=True)
    base.release_memory()
    totals = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    out.mkdir(parents=True, exist_ok=False)
    n = np.zeros(5, dtype=np.int32)
    checked = 0
    with gzip.open(out/'counts.csv.gz', 'xt', compresslevel=3, newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene', 'anchor', 'target', 'readout', 'step']+
                        [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        for group in groups:
            for seq in group:
                numbers, spots = scene_run(ar, model, heads, seq, pack['scenes'][seq[0]],
                                           entries, files, strata, writer, totals, start)
                n += numbers
                checked += spots
    if n.tolist() != [162, 138, 138, 138, 138]:
        raise ValueError('Incomplete run')
    with (out/'motion.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene', 'readout', 'step', 'class', 'subset', 'boxes', 'voxels',
                         'same_class', 'nonfree', 'box_avg_same_class_pct'])
        for key, values in sorted(totals.items()):
            writer.writerow([*key, *map(int, values[:4]), 100*values[4]/values[0]])
    result = dict(host=mode, seed=seed, sha256=checksums, max_abs_diff=changes,
                  windows=base.digest(base.MANIFEST), counts=n.tolist(), readout_checks=checked,
                  seconds=time.monotonic()-start, peak_mib=base.memory_mib(),
                  num_threads=torch.get_num_threads(), torch=str(torch.__version__),
                  encoder='CPU float32', posterior='float16', readout='CPU float32')
    print(result, flush=True)
    (out/'run.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=tuple(ROOTS), required=True)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CPU only')
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.mode, args.seed, args.out)
