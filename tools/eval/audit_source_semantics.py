"""Where do the anchor students lose cars and pedestrians? Train diagnostics only.

Decode all 640k voxels before applying GT masks. Reproduce the retrospective
paired/actual_real denominator separately from all anchor-visible voxels.
Neither associated boxes nor the region probes enter a model forward pass.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_entry_reach as reach

motion, support, bench = reach.motion, reach.support, reach.bench
SHAPE = reach.SHAPE
NAMES = (*motion.source.CLASS_NAMES, 'free')
FIELDS = ('top1', 'occupied_top1', 'free', 'free_correct_sem', 'free_wrong_sem',
          'free_occ_majority', 'wrong_nonfree', 'p_class', 'p_occ', 'p_class_given_occ',
          'fp16_top1', 'fp16_changed', 'z3', 'column', 'xy3', 'xy3_column')


def box_cells(box, pose):
    """Rasterize in ego axes, independent of Strata's world-space membership."""
    quat = np.asarray(box['rotation'])[[1, 2, 3, 0]]
    axes = pose[:3, :3].T @ Rotation.from_quat(quat).as_matrix()
    centre = pose[:3, :3].T @ (np.asarray(box['translation']) - pose[:3, 3])
    radius = np.asarray(box['size'])[[1, 0, 2]] / 2.
    ext = np.abs(axes) @ radius
    lo = np.maximum(0, np.floor((centre - ext - motion.ORIGIN) / motion.STEP).astype(int))
    hi = np.minimum(SHAPE, np.ceil((centre + ext - motion.ORIGIN) / motion.STEP).astype(int))
    if (hi <= lo).any():
        return np.empty(0, np.int64)
    idx = np.indices(hi - lo).reshape(3, -1).T + lo
    xyz = motion.ORIGIN + (idx + .5) * motion.STEP
    inside = (np.abs((xyz - centre) @ axes) <= radius).all(1)
    return np.ravel_multi_index(idx[inside].T, SHAPE)


def association(strata, i, c, gt, valid):
    """GT class histogram inside unique visible boxes before class filtering."""
    bins = [box_cells(b, strata.pose[i]) for b in strata.box[i].values() if b['class_id'] == c]
    ids, counts = np.unique(np.concatenate(bins) if bins else np.empty(0, int), return_counts=True)
    ix = ids[counts == 1]
    good = ix[valid.ravel()[ix]]
    hist = np.bincount(gt.ravel()[good], minlength=18)
    x, y, z = np.unravel_index(ix, SHAPE)
    swapped = valid[y, x, z]
    independent = good[gt.ravel()[good] == c]
    original = [v for tr, (v, _) in strata.tracks(i).items() if strata.box[i][tr]['class_id'] == c]
    original = np.concatenate(original) if original else np.empty(0, int)
    if len(np.unique(original)) != len(original):
        raise ValueError('Duplicate track assignment')
    if len(original):
        xyz = np.stack(np.unravel_index(original, SHAPE), 1)
        world = motion.world_centres(xyz, strata.pose[i])
        if not np.array_equal(motion.grid_index(world, strata.pose[i]), xyz):
            raise ValueError('XYZ to world round-trip failed')
    return np.r_[len(bins), len(ix), len(good), len(original), len(independent),
                 len(np.setxor1d(original, independent)), swapped.sum(),
                 (swapped & (gt[y, x, z] == c)).sum(), hist]


def matched_sources(strata, ids, j):
    """Preserve repeated votes when distinct targets land on one anchor voxel."""
    i, prev = ids[j], ids[j-1]
    result = defaultdict(list)
    ref = strata.pose[i]
    for k in range(1, 5):
        t = ids[j+k]
        backwards = np.linalg.inv(support.fc.planar(np.linalg.inv(strata.pose[t]) @ ref))
        for track, (voxels, world) in strata.tracks(t).items():
            box, now = strata.box[t][track], strata.box[i].get(track)
            if now is None or box['status'] != 'moving' or track not in strata.box[prev]:
                continue
            new = voxels[motion.entered(world, now)]
            if not len(new):
                continue
            shift = support.local(box['translation'], ref) - support.local(now['translation'], ref)
            xyz = (np.stack(np.unravel_index(new, SHAPE), 1) + .5) * motion.STEP + motion.ORIGIN
            base = support.apply(xyz, backwards)
            found = reach.flat_origin(base[:, :2] - shift[:2], new % SHAPE[2])
            origin = strata.tracks(i).get(track)
            keep = np.isin(found, origin[0]) if origin is not None else np.zeros(len(new), bool)
            result[box['class_id'], k].append((len(new), found[keep]))
    return {key: (sum(n for n, _ in rows), np.concatenate([v for _, v in rows]))
            for key, rows in result.items()}


def neighbourhoods(hits):
    """Independent binary support probes. Do not overwrite predicted classes."""
    def extend(x, axis):
        y = np.moveaxis(x, axis, 0)
        result = y.copy()
        result[1:] |= y[:-1]
        result[:-1] |= y[1:]
        return np.moveaxis(result, 0, axis)
    xy = extend(extend(hits, 0), 1)
    return dict(exact=hits, z3=extend(hits, 2), column=np.broadcast_to(hits.any(2, keepdims=True), hits.shape),
                xy3=xy, xy3_column=np.broadcast_to(xy.any(2, keepdims=True), hits.shape))


def costs(probes, gt, valid, c):
    truth = (gt == c) & valid
    positives = truth.sum()
    for name, hit in probes.items():
        proposed = hit & valid
        tp = (proposed & truth).sum()
        yield name, np.array([positives, tp, proposed.sum() - tp, (proposed & (gt == 17)).sum()])


def diagnostics(logits, c):
    """N x 18 selected rows. Only non-free logits compete for occupied_top1."""
    p = logits.float().softmax(-1)
    top = logits.argmax(-1)
    sem = logits[:, :17].argmax(-1)
    half = p.half().argmax(-1)
    free = top == 17
    occupied = p[:, :17].sum(-1)
    stats = torch.stack((top == c, sem == c, free, free & (sem == c), free & (sem != c),
                         free & (occupied > .5), ~free & (top != c), p[:, c], occupied,
                         logits[:, :17].float().softmax(-1)[:, c], half == c, half != top), 1)
    return stats.cpu().numpy(), top.cpu().numpy(), sem.cpu().numpy()


def groups(voxels):
    x, y, z = np.unravel_index(voxels, SHAPE)
    distance = np.hypot((x + .5) * motion.STEP + motion.ORIGIN[0],
                        (y + .5) * motion.STEP + motion.ORIGIN[1])
    # Z centres -0.8,-0.4,0 / 0.4,0.8,1.2 / 1.6,... in metres.
    return np.where(distance < 20., 'near', 'far'), np.where(z < 3, 'low', np.where(z < 6, 'mid', 'high'))


def probe_frame(logits, strata, i, scene, seed, matched, totals, costs_by_scene, tracks):
    if logits.shape != (*SHAPE, 18) or not torch.isfinite(logits).all():
        raise ValueError('Invalid dense student output')
    pred = logits.argmax(-1).byte().cpu().numpy()
    gt = strata.labels[i].numpy()
    valid = strata.masks[i].numpy() & (gt < 18)
    for c in (4, 7):
        probes = neighbourhoods(pred == c)
        for name, values in costs(probes, gt, valid, c):
            costs_by_scene[seed, scene, c, name] += values
        voxels = np.flatnonzero(valid.ravel() & (gt.ravel() == c))
        if not len(voxels):
            if any(cls == c and len(v) for (cls, _), (_, v) in matched.items()):
                raise ValueError('Matched source outside GT')
            continue
        idx = np.unravel_index(voxels, SHAPE)
        rows = logits[tuple(torch.as_tensor(a, device=logits.device) for a in idx)]
        stats, top, sem = diagnostics(rows, c)
        if not np.array_equal(pred[idx], top):
            raise ValueError('Dense and sparse predictions differ')
        stats = np.column_stack([stats] + [v[idx] for key, v in probes.items() if key != 'exact'])
        ranges, heights = groups(voxels)
        status = np.full(len(voxels), 'unassociated', dtype='<U16')

        def positions(v):
            loc = np.searchsorted(voxels, v)
            if (loc >= len(voxels)).any() or not np.array_equal(voxels[loc], v):
                raise ValueError('Track or matched location outside camera-visible class')
            return loc

        for tr, (cells, _) in strata.tracks(i).items():
            box = strata.box[i][tr]
            if box['class_id'] != c:
                continue
            loc = positions(cells)
            state = box['status'] or 'unknown'
            status[loc] = state
            hits = stats[loc, :3].sum(0, dtype=np.int64)
            tracks[seed, scene, c, state, tr] += [1, len(loc), *hits, hits[0] > 0, hits[1] > 0]

        def add(kind, state, distance, height, step, loc):
            if not len(loc):
                return
            total = totals[seed, scene, c, kind, state, distance, height, step]
            total[0] += len(loc)
            total[1:-35] += stats[loc].sum(0, dtype=np.float64)
            total[-35:-17] += np.bincount(top[loc], minlength=18)
            total[-17:] += np.bincount(sem[loc], minlength=17)

        add('all_visible', 'all', 'all', 'all', 0, np.arange(len(voxels)))
        for state in ['all', *np.unique(status)]:
            selected = status == state if state != 'all' else status != 'unassociated'
            kind = 'unassociated' if state == 'unassociated' else 'unique_box'
            for d in ('all', 'near', 'far'):
                pos = selected if d == 'all' else selected & (ranges == d)
                for h in ('all', 'low', 'mid', 'high'):
                    loc = np.flatnonzero(pos if h == 'all' else pos & (heights == h))
                    add(kind, state, d, h, 0, loc)
        for (cls, k), (_, found) in matched.items():
            if cls != c or not len(found):
                continue
            loc = positions(found)
            if (status[loc] == 'unassociated').any():
                raise ValueError('Matched entry without unique anchor assignment')
            for step in (0, k):
                add('paired_match', 'all', 'all', 'all', step, loc)
            for state in np.unique(status[loc]):
                add('paired_match', state, 'all', 'all', 0, loc[status[loc] == state])


def pooled(data, scene_axis=1):
    combined = {}
    for key, values in data.items():
        group = (*key[:scene_axis], 'all', *key[scene_axis+1:])
        combined[group] = combined.get(group, 0) + values
    return sorted({**data, **combined}.items())


def reports(out, totals, cost, tracks, alignment, entered):
    rows, confusions = [], []
    for (seed, scene, c, kind, state, d, h, k), v in pooled(totals):
        n = int(v[0])
        key = dict(seed=seed, scene=scene, category=c, subset=kind, status=state, distance=d, height=h,
                   step=k, voxels=n)
        measures = {name + '_pct': round(100 * float(x) / n, 6) for name, x in zip(FIELDS, v[1:-35])}
        rows.append(dict(**key, **measures))
        if d == h == 'all':
            for head, hist in [('joint', v[-35:-17]), ('occupied', v[-17:])]:
                if int(hist.sum()) != n:
                    raise ValueError('Incomplete confusion counts')
                confusions.append(dict(**key, head=head, **dict(zip(NAMES, map(int, hist))),
                                       **({'free': 0} if head == 'occupied' else {})))
    reach.write(out / 'summary.csv', rows)
    reach.write(out / 'confusions.csv', confusions)
    costs_out = []
    for (seed, scene, c, name), (n, tp, fp, empty) in pooled(cost):
        costs_out.append(dict(seed=seed, scene=scene, category=c, probe=name, positives=n, tp=tp,
                              fp=fp, fp_on_free=empty, recall_pct=100 * tp / n if n else '',
                              precision_pct=100 * tp / (tp + fp) if tp + fp else ''))
    reach.write(out / 'cost.csv', costs_out)
    reach.write(out / 'tracks.csv', [
        dict(seed=seed, scene=s, category=c, status=state, track=t, frames=n, voxels=count,
             top1=top, occupied_top1=sem, free=free, frames_hit=hit, frames_semantic_hit=hit_sem)
        for (seed, s, c, state, t), (n, count, top, sem, free, hit, hit_sem) in sorted(tracks.items())])
    reach.write(out / 'association.csv', [
        dict(scene=s, category=c, boxes=b, unique_cells=u, visible=v, strata=a, independent=m,
             symmetric_difference=diff, swapped_visible=sv, swapped_class_hits=sm, **dict(zip(NAMES, hist)))
        for (s, c), (b, u, v, a, m, diff, sv, sm, *hist) in pooled(alignment, 0)])
    reach.write(out / 'paired.csv', [
        dict(scene=s, category=c, step=k, entered=n, matched=m)
        for (s, c, k), (n, m) in pooled(entered, 0)])


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records, ids, anchors, strata = support.train_data()
    pack = torch.load(args.cache, map_location='cpu', weights_only=True, mmap=True)
    if ('segs' in pack or args.cache.name != 'v86_rgb.pt' or pack['scenes'] != [r['scene'] for r in records]
            or pack['gt_paths'] != [r['gt_path'] for r in records] or
            (NAMES[4], NAMES[7], NAMES[17]) != ('car', 'pedestrian', 'free')):
        raise ValueError('Expected v86 RGB cache and standard Occ3D layout')
    models, hashes = [], []
    for seed, path in enumerate(sorted(args.checkpoints, key=lambda p: p.name)):
        meta = json.loads((path.parent / 'run.json').read_text())
        cfg = meta['args']
        if (path.name != f'Real_v86_surface_{seed}.pth' or cfg['fold'] != 5 or meta['train'] != ids
                or 'Real_v86_surface' not in cfg['variants'] or Path(cfg['cache']).resolve() != args.cache.resolve()):
            raise ValueError('Expected the two v86_surface checkpoints on the same training split')
        model = bench.RealV7BenchModel('Real_v86_surface', pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models.append(model.cuda().eval())
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    totals = defaultdict(lambda: np.zeros(1 + len(FIELDS) + 35, np.float64))
    cost = defaultdict(lambda: np.zeros(4, np.int64))
    tracks = defaultdict(lambda: np.zeros(7, np.int64))
    alignment = defaultdict(lambda: np.zeros(8 + 18, np.int64))
    entered = defaultdict(lambda: np.zeros(2, np.int64))
    for j in anchors:
        i = ids[j]
        scene = records[i]['scene']
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cuda')
        feat = pack['feats'][i].cuda()
        outputs = [m(feat, pts)[0] for m in models]
        matched = matched_sources(strata, ids, j)
        for (c, k), (n, found) in matched.items():
            entered[scene, c, k] += [n, len(found)]
            entered[scene, c, 0] += [n, len(found)]
        gt = strata.labels[i].numpy()
        valid = strata.masks[i].numpy() & (gt < 18)
        for c in (4, 7):
            alignment[scene, c] += association(strata, i, c, gt, valid)
        for seed, logits in enumerate(outputs):
            probe_frame(logits, strata, i, scene, seed, matched, totals, cost, tracks)
        del outputs, logits
    args.out.mkdir(parents=True, exist_ok=False)
    reports(args.out, totals, cost, tracks, alignment, entered)
    protocol = dict(checkpoint_sha256=hashes, fold=5, anchors=len(anchors), scenes=sorted(set(s for s, _ in alignment)),
                    near='voxel XY radius <20 m', low='z <=0', mid='0.4 through 1.2 m', high='z >=1.6 m',
                    occupied_top1='argmax among 17 nonfree classes at every positive voxel',
                    free_occ_majority='free wins 18 classes but total nonfree probability > 0.5',
                    unique_box='visible GT class in exactly one same-category oriented box',
                    paired_match='actual_real paired entries with visible same-instance source, repeated per target',
                    step_zero='all four steps pooled in paired_match, anchor otherwise',
                    status='anchor status, target moving required only in paired_match',
                    cost='binary support probes on all visible anchor cells. FP includes other classes and free',
                    tracks='counts per track and anchor status. A frame hit requires any correct source voxel')
    (args.out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print('Scored', len(anchors), 'anchors across', len(protocol['scenes']), 'training scenes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs=2, type=Path)
    parser.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
