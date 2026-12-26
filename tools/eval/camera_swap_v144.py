"""Frozen CPU negative control for the v131 locked/open comparison.

Pair distinct development scenes with equal camera intrinsics. Exchange the
six synchronized RGB images at each ordinal, including the cached history.
Never exchange the receiver's calibration, ego motion, clock or targets.
No fitting, model selection or GPU operations. Process one model at a time.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import ctypes
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


PAIRS = (('scene-0103', 'scene-0553'), ('scene-0796', 'scene-0916'))
WORK = Path('work_dirs/v131_finetune')
MANIFEST = Path('experiment_reports/v131_inputs.json')


def pairing(scenes):
    """Use the shared prefix. The extra final frame is still a valid target."""
    for names in PAIRS:
        ids = tuple([i for i, s in enumerate(scenes) if s == name] for name in names)
        if sorted(map(len, ids)) != [40, 41] or any(
                any(b != a+1 for a, b in zip(seq, seq[1:])) for seq in ids):
            raise ValueError('Need complete chronological development scenes')
        yield ids


def targets(ids, ordinal):
    if not 0 <= ordinal < len(ids):
        raise ValueError('Invalid ordinal')
    n = 5 if 2 <= ordinal < len(ids)-4 else 1
    return ids[ordinal:ordinal+n]


def check_pair(a, b):
    if a['token'] == b['token'] or not torch.equal(a['K'][-1], b['K'][-1]):
        raise ValueError('Expect different image sources with identical intrinsics')
    if not torch.equal(a['image_valid'], b['image_valid']):
        raise ValueError('History lengths must match')


def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def memory_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.


def release_memory():
    # This CPU audit runs in Linux. Keep only the live streams, not allocator
    # arenas from the previous six-camera forward pass.
    gc.collect()
    trim = getattr(ctypes.CDLL(None), 'malloc_trim', None)
    if trim is not None:
        trim(0)


def load_split():
    # Only paths and scene names. The mapped feature storage is never read.
    idx = torch.load('work_dirs/v86_rgb.pt', map_location='cpu', weights_only=True, mmap=True)
    pack = {k: idx[k] for k in ('gt_paths', 'scenes')}
    del idx
    groups = list(pairing(pack['scenes']))
    ids = sorted(i for pair in groups for seq in pair for i in seq)
    files = {i: Path(pack['gt_paths'][i]) for i in ids}
    meta = json.loads(MANIFEST.read_text())
    entries = {}
    for rec in meta['shards']:
        if rec['phase'] == 'test':
            for j in range(rec['n']):
                entries[ids[rec['start']+j]] = (Path('work_dirs/v131_stable')/rec['name'], j)
    if sorted(entries) != ids or len(ids) != 162:
        raise ValueError('Unexpected test coverage')
    return pack, groups, ids, files, entries


def window(i, entries, files):
    path, j = entries[i]
    block = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if set(block) != {'rgb', 'K', 's2e', 'gaps', 'image_valid', 'prev2cur', 'token'}:
        raise ValueError('Only causal RGB inputs may be present')
    row = {k: v[j] for k, v in block.items()}
    if files[i].parent.name != row['token']:
        raise ValueError('Wrong RGB frame')
    return row


def model_for(ar, mode, seed):
    path = WORK/mode/f'student_{seed}.pt'
    meta = json.loads(path.with_suffix('.json').read_text())
    if (digest(path) != meta['sha256'] or (meta['mode'], meta['seed']) != (mode, seed)
            or meta['windows'] != digest(MANIFEST) or meta['model'] != 'Real_v96_both'):
        raise ValueError('Checkpoint identity')
    state = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    model = ar.core.CameraStudentCore(meta['model'], state)
    model.load_state_dict(state, strict=True)
    return model.eval(), meta['sha256']


def load_targets(files, ids, labels, masks):
    for i in ids:
        if i not in masks:
            with np.load(files[i]) as f:
                labels[i] = torch.from_numpy(f['semantics'])
                masks[i] = torch.from_numpy(f['mask_camera'].astype(bool))
    return [(i, labels[i].numpy().ravel(), masks[i].numpy().ravel()) for i in ids]


def readout(fp, head, pair, table, indices, k):
    # All point operations are site-local. Visibility restricts scoring only.
    result = []
    for v in torch.from_numpy(indices).split(16384):
        votes = fp.query(pair, table, v)
        result.append(head.decide(votes, k).byte().numpy())
    return np.concatenate(result)


def stage(ar, model, streams, side, row, features):
    """Each of the four (receiver, intervention) streams has its own posterior."""
    points = ar.adapter.frustum(row['s2e'][None, -1], row['K'][None, -1], 'cpu')
    pairs = {}
    for method, src in (('real', side), ('swap', 1-side)):
        current = model.spatial.forward_frame(features[src], None, points)[0][0]
        current = current.float().softmax(-1).half().contiguous()
        previous = streams.get((side, method))
        if (previous is None) != (not bool(row['image_valid'][0])):
            raise ValueError('Cross-scene or missing history')
        pairs[method] = (torch.zeros_like(current) if previous is None else previous, current)
        streams[side, method] = current
    return pairs


def paired_motion(strata, totals, v, pred, receiver, target, scene, k, method):
    for _, c, status, region, ids in strata.subsets(receiver, target):
        if status != 'moving':
            continue
        where = np.searchsorted(v, ids)
        if not np.array_equal(v[where], ids):
            raise ValueError('Non-visible motion index')
        x = pred[where]
        hit = int((x == c).sum())
        totals[scene, method, k, c, region] += [1, len(x), hit, int((x != 17).sum()), hit/len(x)]


def run_pair(ar, model, group, files, entries, writer, strata, totals, scenes):
    streams = {}
    labels, masks = strata.labels, strata.masks
    start = time.monotonic()
    for j, ids in enumerate(zip(*group)):
        rows = [window(i, entries, files) for i in ids]
        check_pair(*rows)
        features = [model.encoder(ar.adapter.normalize_views(row['rgb'][None, -1], 'cpu'))
                    for row in rows]
        for side, (i, row) in enumerate(zip(ids, rows)):
            if bool(row['image_valid'][0]) != (j > 0) or bool(row['gaps'][0] > 0) != (j >= 2):
                raise ValueError('Invalid history')
            motion = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(), row['gaps'].numpy(),
                                                   'acceleration') if j >= 2
                      else row['prev2cur'][-1].numpy())
            pairs = stage(ar, model, streams, side, row, features)
            for k, (t, gt, visible) in enumerate(load_targets(
                    files, targets(group[side], j), labels, masks)):
                valid = np.flatnonzero(visible & (gt < 18))
                table = ar.fp.indices(motion, k, 200, 200, 'cpu')
                ref = gt[valid].astype(np.int32)*18
                for method, obs in pairs.items():
                    pred = readout(ar.fp, model.head, obs, table, valid, k)
                    cm = np.bincount(ref+pred, minlength=324)
                    src = ids[1-side] if method == 'swap' else i
                    writer.writerow([scenes[i], i, t, method, k, src, *cm])
                    paired_motion(strata, totals, valid, pred, i, t, scenes[i], k, method)
                del obs
            labels.pop(i)
            masks.pop(i)
            del pairs
        del features, rows, row
        if (j+1) % 3 == 0:
            release_memory()
        if (j+1) % 10 == 0:
            print('Anchor pair', ids, 'elapsed', round(time.monotonic()-start, 2),
                  'peak MiB', round(memory_mib(), 1), flush=True)
    labels.clear()
    masks.clear()
    strata.cache.clear()


@torch.inference_mode()
def audit(out, mode, seed):
    from tools.eval import rgb_archive as ar
    from tools.eval.audit_path_motion import Strata
    pack, groups, ids, files, entries = load_split()
    strata = Strata(pack, ids, {}, {})
    model, checksum = model_for(ar, mode, seed)
    totals = defaultdict(lambda: np.zeros(5, dtype=np.float64))
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    with gzip.open(out/'counts.csv.gz', 'xt', compresslevel=3, newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene', 'anchor', 'target', 'method', 'step', 'rgb_anchor']+
                        [f'gt{i}_pred{j}' for i in range(18) for j in range(18)])
        for group in groups:
            run_pair(ar, model, group, files, entries, writer, strata, totals, pack['scenes'])
    with (out/'motion.csv').open('x', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scene', 'method', 'step', 'class', 'subset', 'boxes', 'voxels',
                         'same_class', 'nonfree', 'box_avg_same_class_pct'])
        for key, values in sorted(totals.items()):
            writer.writerow([*key, *map(int, values[:4]), 100*values[4]/values[0]])
    result = dict(mode=mode, seed=seed, sha256=checksum, seconds=time.monotonic()-start,
                  peak_mib=memory_mib(), num_threads=torch.get_num_threads(), torch=str(torch.__version__),
                  encoder='CPU float32', posterior='float16', readout='CPU float32',
                  pairs=PAIRS, current=160, anchors=138)
    print(result, flush=True)
    (out/'run.json').write_text(json.dumps(result, indent=2)+'\n')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v144_exchange'))
    parser.add_argument('--modes', nargs='+', choices=('locked', 'open'), default=('locked', 'open'))
    parser.add_argument('--seeds', nargs='+', type=int, choices=(0, 1), default=(0, 1))
    args = parser.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Use CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        for mode in args.modes:
            audit(args.out/f'{mode}_{seed}', mode, seed)
            release_memory()


if __name__ == '__main__':
    main()
