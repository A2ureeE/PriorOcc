"""Local 3D and 4D effects of two RGB students, CPU fixed_flux replay.

Default pair: v106_plain, v106_edge (legacy plain_ and edge_ columns).
For another pair pass --arms v105_product v105_paired or two result directories.
The first is the reference, the second the candidate. Weights default to
work_dirs/<version>_geometry. Use --checkpoints for nonstandard directories.
--check-only authenticates both archives and replays the first three frames
including all four horizons at the first eligible anchor. It writes no files.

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
Deltas are candidate minus reference, in percentage points for scores. Frame confusion
half-L1 is only a lower bound on CPU/CUDA label disagreement.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import gzip
import hashlib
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
DEFAULT_PAIR = ('v106_plain', 'v106_edge')
DEFAULT_CACHE = Path('work_dirs/v86_rgb.pt')
REGIONS = ('all', 'semantic', 'geometry', 'boundary', 'ring1', 'interior', 'isolated')
FACES = ('semantic', 'geometry')
FREE = 17


@dataclass(frozen=True)
class Result:
    name: str
    folder: Path
    checkpoints: Path

    @classmethod
    def resolve(cls, value, weights=None):
        path = Path(value)
        shortcut = len(path.parts) == 1 and not path.is_dir()
        folder = base.ROOT / path.name.removeprefix('Real_') if shortcut else path
        files = list(folder.glob('Real_*_0.json'))
        if len(files) != 1:
            raise ValueError(f'Expected one model with seeds 0 and 1 in {folder}')
        name = files[0].stem[:-2]
        if shortcut and name != 'Real_'+folder.name:
            raise ValueError(f'Unexpected model for {value}: {name}')
        version = name.split('_')[1]
        return cls(name, folder, Path(weights) if weights else Path('work_dirs')/(version+'_geometry'))

    def load(self, seed, pack):
        """Authenticate checkpoint and route before constructing a pure RGB model."""
        stem = f'{self.name}_{seed}'
        path = self.checkpoints/(stem+'.pth')
        base.b.verify_fold(path, 5)
        route = self.folder/(stem+'.json')
        meta = json.loads(route.read_text())
        if not meta.get('calibration'):
            raise ValueError(f'Missing calibration in {route}')
        base.fp.check_inputs(meta, pack)
        train, _ = base.b.scene_split(pack['scenes'], 5)
        routes = meta['routes']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if (meta['model'] != self.name or meta['seed'] != seed or meta['fold'] != 5 or
                meta['ego'] != 'acceleration' or meta['sha256'] != digest or
                set(meta['train_scenes']) != {pack['scenes'][i] for i in train} or
                routes['fixed_flux'] != dict(occupancy=routes['dual'], semantic=routes['flux'])):
            raise ValueError(f'Unmatched fixed_flux experiment: {stem}')
        model = base.b.RealV7BenchModel(self.name, pack['depth_w'], pack['depth_b']).eval()
        if model.requires_prior or self.name not in base.b.STUDENT_VARIANTS:
            raise ValueError('Only RGB students can use this replay')
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        head = base.fp.PathHead.restore('fixed_flux', routes['fixed_flux']).eval()
        identity = dict(model=self.name, seed=seed, checkpoint=str(path), sha256=digest,
                        route=str(route), route_sha256=hashlib.sha256(route.read_bytes()).hexdigest(),
                        calibration=meta['calibration'])
        return model, head, identity

    def archived(self, ids, scenes, anchors, models):
        """Check every archived matrix against the chronology and published summary."""
        expected = {(seed, scenes[j], i, ids[j+k], k) for seed in (0, 1)
                    for j, i in enumerate(ids) for k in range(5 if j in anchors else 1)}
        matrices = {}
        totals = defaultdict(lambda: np.zeros((18, 18), np.int64))
        with gzip.open(self.folder/'counts.csv.gz', 'rt') as f:
            reader = csv.reader(f)
            if next(reader)[6:] != [f'gt{i}_pred{j}' for i in range(18) for j in range(18)]:
                raise ValueError('Matrix order changed')
            for row in reader:
                seed, scene, anchor, target, method, step = row[:6]
                if method != 'fixed_flux':
                    continue
                key = int(seed), scene, int(anchor), int(target), int(step)
                if key not in expected or key in matrices:
                    raise ValueError(f'Unexpected or duplicate reference frame: {key}')
                cm = np.array(row[6:], np.int64).reshape(18, 18)
                if cm.min() < 0:
                    raise ValueError('Negative confusion counts')
                matrices[key] = cm
                for name in (scene, 'all'):
                    totals[int(seed), name, int(step)] += cm
        if set(matrices) != expected:
            raise ValueError(f'Missing reference frames for {self.name}')
        with (self.folder/'metrics.csv').open() as f:
            for row in csv.DictReader(f):
                if row['method'] != 'fixed_flux':
                    continue
                seed, scene, step = int(row['seed']), row['scene'], 2*float(row['seconds'])
                if row['model'] != self.name or row['checkpoint_sha256'] != models[seed][2]['sha256']:
                    raise ValueError('Metrics and checkpoint identities differ')
                # At zero seconds the unprefixed metrics cover only 4D anchors.
                if step == 0:
                    if scene == 'full_3d':
                        scene = 'all'
                    elif scene.startswith('full_3d/'):
                        scene = scene.split('/', 1)[1]
                    else:
                        continue
                ref = region_scores(totals.pop((seed, scene, step)))
                if any(abs(ref[k]-float(row[k])) > 1.e-8 for k in ('miou17', 'geo', 'ped', 'car')):
                    raise ValueError('Confusion archive does not reproduce fixed_flux metrics')
        if totals:
            raise ValueError(f'Missing metrics for {self.name}')
        return matrices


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


def paired(stats, arms=ARMS):
    reference, candidate = stats
    return {prefix+k: float(v) for prefix, block in
            [(arms[0]+'_', reference), (arms[1]+'_', candidate),
             ('delta_', {k: candidate[k]-v for k,v in reference.items()})]
            for k,v in block.items()}


def summarize(totals, scopes, arms=ARMS, names=tuple('Real_'+v for v in DEFAULT_PAIR)):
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
                    for arm in arms:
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
                    values.append(paired(models, arms))
                series[seed] = values + [average(values[1:])]
            series['mean'] = [average(pair) for pair in zip(series[0], series[1])]
            for seed, values in series.items():
                for step, stats in zip((0, 1, 2, 3, 4, 'future'), values):
                    yield faces, dict(reference_model=names[0], candidate_model=names[1],
                                      seed=seed, scene=scope, step=step, region=label, **stats)


def write_rows(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out=None, pair=DEFAULT_PAIR, checkpoints=None, cache_file=DEFAULT_CACHE, threads=2, check_only=False):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('CPU audit requires CUDA_VISIBLE_DEVICES=-1')
    if threads < 1:
        raise ValueError('Expected a positive CPU thread count')
    torch.set_num_threads(threads)
    results = [Result.resolve(v, w) for v, w in zip(pair, checkpoints or (None, None))]
    if len(results) != 2 or results[0] == results[1]:
        raise ValueError('Expected two distinct experiments')
    names = tuple(r.name for r in results)
    default = names == tuple('Real_'+v for v in DEFAULT_PAIR)
    arms = ARMS if default else ('reference', 'candidate')
    if out is None:
        stem = 'v110_edge_occupancy' if default else '_vs_'.join(n.removeprefix('Real_') for n in names)+'_edges'
        out = base.ROOT/(stem+'.csv')
    if out.suffix != '.csv':
        raise ValueError('Expected a .csv output path')
    frames = out.with_name(out.stem+'_frames.csv')
    faces = out.with_name(out.stem+'_faces.csv')
    info = out.with_suffix('.json')
    if not check_only and any(p.exists() for p in (out, frames, faces, info)):
        raise FileExistsError(out)
    tick = time.monotonic()
    b, fp = base.b, base.fp
    pack = b.input_cache(cache_file, mmap=True)
    _, ids = b.scene_split(pack['scenes'], 5)
    scenes, anchors = fp.tr.fc.chronology(pack, ids)
    if len(ids) != 162 or len(anchors) != 138 or {'segs', 'layout', 'subcell_labels'} & set(pack):
        raise ValueError('Unexpected fold or inference inputs')
    times = fp.frame_times(pack)
    models = {arm: [result.load(seed, pack) for seed in (0, 1)] for arm, result in zip(arms, results)}
    refs = {arm: result.archived(ids, scenes, anchors, models[arm]) for arm, result in zip(arms, results)}
    digests = {f'{arm}_{s}': models[arm][s][2] for arm in arms for s in (0, 1)}
    print('fixed_flux', names, 'check_only', check_only, flush=True)
    totals = defaultdict(lambda: [np.zeros((len(REGIONS), 18, 18), np.int64),
                                  np.zeros((2, 6), np.int64), np.zeros((18, 18), np.int64)])
    limit = min(anchors)+1 if check_only else len(ids)
    with (nullcontext(None) if check_only else frames.open('x', newline='')) as f:
        writer = None
        for seed in (0, 1):
            active = {arm: models[arm][seed] for arm in arms}
            previous, cache = {}, {}
            for j, i in enumerate(ids[:limit]):
                first = j == 0 or scenes[j] != scenes[j-1]
                if first:
                    previous.clear()
                    start = j
                if j % 20 == 0 or first:
                    if f is not None:
                        f.flush()
                    print('Seed/frame/scene/seconds', seed, j, scenes[j], round(time.monotonic()-tick, 1), flush=True)
                motion = np.eye(4) if first else pack['prev2cur'][i].numpy()
                if j-start >= 2:
                    recent = ids[j-2:j+1]
                    motion = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                                        np.diff([times[v] for v in recent]), 'acceleration')
                points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
                now = {}
                for arm, (model, _, identity) in active.items():
                    feat = b.frame_features(pack, i, 'cpu', identity['model'])
                    now[arm] = model(feat, points)[0].softmax(-1).half().contiguous()
                if first:
                    previous = {arm: torch.zeros_like(p) for arm, p in now.items()}
                for step in range(5 if j in anchors else 1):
                    t = ids[j+step]
                    if t not in cache:
                        with np.load(pack['gt_paths'][t], allow_pickle=False) as ref:
                            cache[t] = neighbourhood(ref['semantics'], ref['mask_camera'])
                    selected, gt, masks, graph = cache[t]
                    table = fp.indices(motion, step, 200, 200, 'cpu')
                    for arm, (_, head, identity) in active.items():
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
                        if f is None:
                            continue
                        row = dict(seed=seed, arm=arm, model=identity['model'], sha256=identity['sha256'],
                                   scene=scenes[j], anchor=i, target=t, step=step,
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
    if (not check_only and any(refs.values())) or torch.cuda.is_initialized():
        raise ValueError('Did not complete CPU replay of the two archived runs')
    rows = list(summarize(totals, ['all', *sorted(set(scenes[:limit]))], arms, names))
    regions = [row for face, row in rows if not face]
    summary = dict(device='cpu', threads=torch.get_num_threads(), seconds=time.monotonic()-tick,
                   frames=limit, anchors=sum(j < limit for j in anchors), torch=str(torch.__version__),
                   check_only=check_only, cache=str(cache_file), reference_model=names[0], candidate_model=names[1],
                   checkpoints={k:v['sha256'] for k,v in digests.items()}, identities=digests,
                   protocol=__doc__.strip(), max_abs_cpu_minus_cuda_pp={
                       k: max(abs(r[arm+'_cpu_minus_cuda_'+k]) for arm in arms for r in regions
                              if r['region']=='all' and r['scene']=='all' and r['seed'] != 'mean')
                       for k in ('miou17', 'geo', 'ped', 'car', 'small')})
    if not check_only:
        write_rows(out, regions)
        write_rows(faces, [row for face, row in rows if face])
        with info.open('x') as f:
            json.dump(summary, f, indent=2, allow_nan=False)
    print(summary['max_abs_cpu_minus_cuda_pp'], flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs=2, default=DEFAULT_PAIR, metavar=('REFERENCE', 'CANDIDATE'))
    parser.add_argument('--checkpoints', nargs=2, type=Path, metavar=('REFERENCE_DIR', 'CANDIDATE_DIR'))
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(args.out, args.arms, args.checkpoints, args.cache, args.threads, args.check_only)
