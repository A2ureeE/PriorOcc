"""Local 3D and 4D effects of training the v106 edge teacher, CPU fixed_flux replay.

Use each visible, six-connected undirected GT face once, and only when both
voxels have mask_camera and valid labels. Semantic = different occupied classes.
Geometry = exactly one free endpoint. Endpoint masks overlap, but boundary
(union), ring1 (one more visible step), interior and isolated partition all
scored voxels. Predictions never receive masks or labels as evidence. Only
the independent pointwise temporal readout is limited to evaluated sites.

Per-region IoUs use the fixed set of 17 occupied classes with empty IoU zero.
VRU = bicycle, motorcycle and pedestrian. Small adds traffic cone. Face F1 is
binary interface localization, independent of category identity. Exact recall
also requires both ordered endpoint labels correct. Cross errors predict the
opposite endpoint's GT class. A voxel may participate in several faces.

Compute metrics after pooling frames by scene or over all scenes. 'future'
averages the four horizons, 'mean' averages the two seeds, including counts.
Deltas are edge minus plain, in percentage points for scores. Frame confusion
half-L1 is only a lower bound on CPU/CUDA label disagreement.
"""
import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_history_veto as base

ARMS = ('plain', 'edge')
REGIONS = ('all', 'semantic', 'geometry', 'boundary', 'ring1', 'interior', 'isolated')
FACES = ('semantic', 'geometry')
FREE = 17


def interfaces(a, b):
    return ((a != b) & (a != FREE) & (b != FREE), (a == FREE) ^ (b == FREE))


def neighbourhood(labels, mask):
    """Return ordinal indices into the compact list of scored voxels."""
    if labels.ndim != 3 or mask.shape != labels.shape:
        raise ValueError('Need matching XYZ tensors')
    selected = np.flatnonzero(mask.astype(bool) & (labels >= 0) & (labels <= FREE))
    gt = labels.ravel()[selected].astype(np.int32)
    index = np.full(labels.shape, -1, dtype=np.int32)
    index.ravel()[selected] = np.arange(len(selected), dtype=np.int32)
    pairs = []
    for axis in range(3):
        volume = np.moveaxis(index, axis, 0)
        left, right = volume[:-1], volume[1:]
        valid = (left >= 0) & (right >= 0)
        pairs.append((left[valid], right[valid]))
    a, b = (np.concatenate(x) for x in zip(*pairs))
    truth = interfaces(gt[a], gt[b])

    def endpoints(which):
        result = np.zeros(len(selected), bool)
        result[a[which]] = True
        result[b[which]] = True
        return result

    joined = endpoints(slice(None))
    sem, geo = map(endpoints, truth)
    edge = sem | geo
    ring = endpoints(edge[a] | edge[b]) & ~edge
    interior = joined & ~edge & ~ring
    regions = (slice(None), sem, geo, edge, ring, interior, ~joined)
    return selected, gt, regions, (a, b, truth)


def score_frame(pred, gt, regions, graph):
    joint = gt*18 + pred
    cms = np.stack([np.bincount(joint[m], minlength=324).reshape(18, 18) for m in regions])
    if not np.array_equal(cms[0], cms[3:].sum(0)):
        raise ValueError('Boundary strata do not partition visible voxels')
    a, b, truth = graph
    x, y = pred[a], pred[b]
    exact = (x == gt[a]) & (y == gt[b])
    cross = (x == gt[b]).astype(np.int8) + (y == gt[a])
    rows = []
    for target, detected in zip(truth, interfaces(x, y)):
        rows.append((target.sum(), detected.sum(), (target & detected).sum(),
                     (target & exact).sum(), cross[target].sum(), (target & (x == y)).sum()))
    return cms, np.asarray(rows, np.int64)


def ratio(x, den):
    return float(100*x/max(1, den))


def region_scores(cm):
    hit = cm.diagonal()
    union = cm.sum(0)+cm.sum(1)-hit
    iou = 100.*hit/union.clip(min=1)
    occupied = cm[:FREE, :FREE].sum()
    return dict(sites=cm.sum(), occupied_gt=cm[:FREE].sum(), miou17=iou[:FREE].mean(),
                geo=ratio(occupied, cm.sum()-hit[FREE]), car=iou[4], ped=iou[7],
                bicycle=iou[2], motorcycle=iou[6], cone=iou[8],
                vru=iou[[2, 6, 7]].mean(), small=iou[[2, 6, 7, 8]].mean(),
                error=ratio(cm.sum()-hit.sum(), cm.sum()),
                wrong_occupied_class=ratio(occupied-hit[:FREE].sum(), cm[:FREE].sum()),
                missed_free=ratio(cm[:FREE, FREE].sum(), cm[:FREE].sum()),
                hallucinated_occupied=ratio(cm[FREE, :FREE].sum(), cm[FREE].sum()))


def face_scores(counts):
    target, detected, hit, exact, cross, collapsed = counts
    return dict(gt_faces=target, pred_faces=detected, localized=hit, exact_faces=exact,
                precision=ratio(hit, detected), recall=ratio(hit, target),
                f1=ratio(2*hit, target+detected), exact_recall=ratio(exact, target),
                cross_error=ratio(cross, 2*target), collapsed=ratio(collapsed, target))


def predict(obs, head, table, step, selected):
    blocks = []
    for ids in torch.from_numpy(selected).split(32768):
        votes = base.fp.query(obs, table, ids)
        blocks.append(head.decide(votes, step).byte())
    return torch.cat(blocks).numpy()


def paired(stats):
    plain, edge = stats
    return {prefix+k: float(v) for prefix, block in
            [('plain_', plain), ('edge_', edge), ('delta_', {k: edge[k]-v for k,v in plain.items()})]
            for k,v in block.items()}


def summarize(totals, scopes):
    def average(rows):
        return {k: sum(row[k] for row in rows)/len(rows) for k in rows[0]}

    for scope in scopes:
        for idx, label in enumerate((*REGIONS, *FACES)):
            faces = idx >= len(REGIONS)
            series = {}
            for seed in (0, 1):
                values = []
                for step in range(5):
                    models = []
                    for arm in ARMS:
                        cm, boundaries, gpu = totals[seed, arm, scope, step]
                        if faces:
                            scores = face_scores(boundaries[idx-len(REGIONS)])
                        else:
                            scores = region_scores(cm[idx])
                            if idx == 0:
                                ref = region_scores(gpu)
                                for metric in ('miou17', 'geo', 'car', 'ped', 'small'):
                                    scores['cuda_'+metric] = ref[metric]
                                    scores['cpu_minus_cuda_'+metric] = scores[metric]-ref[metric]
                        models.append(scores)
                    values.append(paired(models))
                series[seed] = values + [average(values[1:])]
            series['mean'] = [average(pair) for pair in zip(series[0], series[1])]
            for seed, values in series.items():
                for step, stats in zip((0, 1, 2, 3, 4, 'future'), values):
                    yield faces, dict(seed=seed, scene=scope, step=step, region=label, **stats)


def write_rows(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU audit requires CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(2)
    frames = out.with_name(out.stem+'_frames.csv')
    faces = out.with_name(out.stem+'_faces.csv')
    info = out.with_suffix('.json')
    if any(p.exists() for p in (out, frames, faces, info)):
        raise FileExistsError(out)
    tick = time.monotonic()
    b, fp = base.b, base.fp
    pack = b.input_cache('work_dirs/v86_rgb.pt', mmap=True)
    _, ids = b.scene_split(pack['scenes'], 5)
    scenes, anchors = fp.tr.fc.chronology(pack, ids)
    if len(ids) != 162 or len(anchors) != 138 or 'segs' in pack:
        raise ValueError('Unexpected fold or inference inputs')
    times = fp.frame_times(pack)
    refs = {arm: base.archived(arm) for arm in ARMS}
    totals = defaultdict(lambda: [np.zeros((len(REGIONS), 18, 18), np.int64),
                                  np.zeros((2, 6), np.int64), np.zeros((18, 18), np.int64)])
    hashes = {}
    with frames.open('x', newline='') as f:
        writer = None
        for seed in (0, 1):
            models = {arm: base.load(arm, seed, pack) for arm in ARMS}
            for arm in ARMS:
                hashes[f'{arm}_{seed}'] = models[arm][2]
            previous, cache = {}, {}
            for j, i in enumerate(ids):
                first = j == 0 or scenes[j] != scenes[j-1]
                if first:
                    previous.clear()
                    start = j
                if j % 20 == 0 or first:
                    f.flush()
                    print('Seed/frame/scene/seconds', seed, j, scenes[j], round(time.monotonic()-tick, 1), flush=True)
                motion = np.eye(4) if first else pack['prev2cur'][i].numpy()
                if j-start >= 2:
                    recent = ids[j-2:j+1]
                    motion = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                                        np.diff([times[v] for v in recent]), 'acceleration')
                feat = pack['feats'][i]
                points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
                now = {arm: model(feat, points)[0].softmax(-1).half().contiguous()
                       for arm, (model, _, _) in models.items()}
                if first:
                    previous = {arm: torch.zeros_like(p) for arm, p in now.items()}
                for step in range(5 if j in anchors else 1):
                    t = ids[j+step]
                    if t not in cache:
                        with np.load(pack['gt_paths'][t], allow_pickle=False) as ref:
                            cache[t] = neighbourhood(ref['semantics'], ref['mask_camera'])
                    selected, gt, masks, graph = cache[t]
                    table = fp.indices(motion, step, 200, 200, 'cpu')
                    for arm, (_, head, _) in models.items():
                        pred = predict((previous[arm], now[arm]), head, table, step, selected)
                        cm, boundary = score_frame(pred, gt, masks, graph)
                        ref = refs[arm].pop((seed, scenes[j], i, t, step))
                        if not np.array_equal(ref.sum(1), cm[0].sum(1)):
                            raise ValueError('Mismatch with archived visible counts')
                        for scope in (scenes[j], 'all'):
                            target = totals[seed, arm, scope, step]
                            target[0] += cm
                            target[1] += boundary
                            target[2] += ref
                        row = dict(seed=seed, arm=arm, scene=scenes[j], anchor=i, target=t, step=step,
                                   cuda_cm_half_l1=int(np.abs(cm[0]-ref).sum()//2))
                        for label, matrix in zip(REGIONS, cm):
                            row[label+'_sites'] = int(matrix.sum())
                            row[label+'_errors'] = int(matrix.sum()-matrix.trace())
                        for label, counts in zip(FACES, boundary):
                            row.update({label+'_'+k: v for k, v in face_scores(counts).items()})
                        if writer is None:
                            writer = csv.DictWriter(f, fieldnames=list(row), lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                previous = now
                cache.pop(i)
    if any(refs.values()) or torch.cuda.is_initialized():
        raise ValueError('Did not complete CPU replay of the two archived runs')
    rows = list(summarize(totals, ['all', *sorted(set(scenes))]))
    regions = [row for face, row in rows if not face]
    write_rows(out, regions)
    write_rows(faces, [row for face, row in rows if face])
    summary = dict(device='cpu', threads=torch.get_num_threads(), seconds=time.monotonic()-tick,
                   frames=len(ids), anchors=len(anchors), torch=str(torch.__version__), checkpoints=hashes,
                   protocol=__doc__.strip(), max_abs_cpu_minus_cuda_pp={
                       k: max(abs(r[arm+'_cpu_minus_cuda_'+k]) for arm in ARMS for r in regions
                              if r['region']=='all' and r['scene']=='all' and r['seed'] != 'mean')
                       for k in ('miou17', 'geo', 'ped', 'car', 'small')})
    with info.open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(summary['max_abs_cpu_minus_cuda_pp'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v110_edge_occupancy.csv'))
    run(parser.parse_args().out)
