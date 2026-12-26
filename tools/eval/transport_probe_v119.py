"""Evaluate fixed_flux with a modified current world path on fold-5 training scenes.

The source selector is the frozen student's top-1 voxel prediction. Source
motion and source transport never take a label, visibility mask or box.
The evaluator can then query arbitrary target sites, including all valid
camera-visible voxels, without changing any transport decision.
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
from tools.eval import motion_probe_v119 as probe
from tools.eval.motion_candidate_v102 import metric

fp = probe.old.paths
bench = probe.bench
MODES = ('fixed_flux', 'forward', 'reverse', 'unsigned')
MATCHED = tuple('matched_' + name for name in MODES[1:])
MOBILE = (4, 7)


def normalized(raw):
    p = raw.float()
    return p / p.sum(-1, keepdim=True).clamp_min(1.e-8)


def sources(now):
    label = now.argmax(-1)
    return ((label == 4) | (label == 7)).any(-1).nonzero()


def confidence(p, v):
    """Maximum directional decrease of expected endpoint error at zero."""
    unit = torch.nn.functional.normalize(v, dim=1)
    return ((p @ unit).norm(dim=1) - p[:, 0]).clamp(0., 1.)


def matched_weight(now, xy, velocity, k, weight):
    """Use only capacity that both signs can receive before any departure.

    For each sign, sum the proposed mass arriving at each voxel and compute
    a common scale for competing sources. Take the smaller per-source scale
    across signs. Both signs and their average then fit without truncation.
    """
    nx, ny, nz, _ = now.shape
    delta = torch.round(velocity * (.5 * k / probe.STEP)).long()
    keep = delta.ne(0).any(1)
    for point in (xy + delta, xy - delta):
        keep &= ((point >= 0) & (point < torch.tensor([nx, ny]))).all(1)
    allowed = now.new_zeros(len(xy), nz)
    if not keep.any():
        return allowed
    active = xy[keep]
    peak, cls = now[active[:, 0], active[:, 1]].max(-1)
    proposed = peak * ((cls == 4) | (cls == 7)) * weight[keep, None]
    shared = torch.ones_like(proposed)
    for target in (active + delta[keep], active - delta[keep]):
        dest, take = torch.unique(target[:, 0]*ny + target[:, 1], return_inverse=True)
        demand = now.new_zeros(len(dest), nz).index_add_(0, take, proposed)
        room = now[dest // ny, dest % ny, :, 17]
        shared = torch.minimum(shared, (room / demand.clamp_min(1.e-8))[take])
    allowed[keep] = shared * weight[keep, None]
    return allowed


def shifted(now, xy, velocity, k, mode, weight=None):
    """Transport top-1 car/pedestrian scores at fixed height before ego warping.

    Missing destinations lose their vote. Incoming votes compete for free
    probability, including probability freed by any simultaneous departure.
    A final lookup sentinel protects missing world sites with index -1.
    """
    nx, ny, nz, nc = now.shape
    lookup = torch.full((nx*ny+1,), -1, dtype=torch.long)
    delta = torch.round(velocity * (.5 * k / probe.STEP)).long()
    moving = delta.ne(0).any(-1)
    xy, delta = xy[moving], delta[moving]
    signs = {'forward': (1,), 'reverse': (-1,), 'unsigned': (1, -1)}[mode]
    src = xy[:, 0] * ny + xy[:, 1]
    dst = torch.cat([xy + sign * delta for sign in signs])
    valid = ((dst >= 0) & (dst < torch.tensor([nx, ny]))).all(1)
    dest = dst[valid, 0] * ny + dst[valid, 1]
    ids = torch.unique(torch.cat((src, dest)))
    lookup[ids] = torch.arange(len(ids))
    base = now.reshape(-1, nz, nc)
    result = base[ids]
    current = base[src]
    chosen = current.argmax(-1, keepdim=True) == torch.tensor(MOBILE)
    mass = current[..., list(MOBILE)] * chosen
    if weight is not None:
        scale = weight[:, None] if weight.ndim == 1 else weight
        mass = mass * scale[moving, :, None]
    debit = result.new_zeros(len(ids), nz, 2)
    debit[lookup[src]] = mass
    incoming = torch.zeros_like(debit)
    send = mass.repeat(len(signs), 1, 1) / len(signs)
    incoming.index_add_(0, lookup[dest], send[valid])
    room = result[..., 17] + debit.sum(-1)
    fraction = (room / incoming.sum(-1).clamp_min(1.e-8)).clamp(max=1.)
    delivered = incoming * fraction[..., None]
    result[..., list(MOBILE)] += delivered - debit
    result[..., 17] = (room - delivered.sum(-1)).clamp_min(0.)
    if (not torch.isfinite(result).all() or (result < -1.e-6).any()
            or ((result.sum(-1) - 1.).abs() > 1.e-5).any()):
        raise ValueError('Probability simplex violation')
    stats = dict(columns=len(src), debit=mass.sum().item(),
                 outside=send[~valid].sum().item(), delivered=delivered.sum().item())
    return lookup, result, stats


def fixed(a, b, c, d, head, k):
    """Equivalent to fixed_flux on normalized rows, skipping semantic work on free sites."""
    dual = head.occupancy
    w = dual.routes[k].softmax(0)
    occ = ((a*w[0] + b*w[1]) + (c*w[2] + d*w[3])) * dual.bias.exp()
    labels = occ.argmax(-1)
    keep = labels != 17
    a, b, c, d = [u[keep] for u in (a, b, c, d)]
    w = head.routes[k].softmax(0)
    g, h = head.agreement[k].index_select(1, head.groups)
    s, t = head.direction[k].index_select(1, head.groups)
    change = (a-b) * ((a.amax(1, keepdim=True) > 0) & (b.amax(1, keepdim=True) > 0))
    diff = (c-d) * (d.amax(1, keepdim=True) > 0)
    world = (a*w[0] + b*w[1]) * (g*change.abs() + s*change).exp()
    local = (c*w[2] + d*w[3]) * (h*diff.abs() + t*diff).exp()
    scores = (world + local) * head.bias.exp()
    labels[keep] = scores[:, :17].argmax(-1)
    return labels


def predict(obs, table, selected, head, k, patches):
    """Change A alone, leaving old world B and both ego-relative paths C,D intact."""
    past, now = obs
    nz = now.shape[2]
    now, past = [u.reshape(-1, 18) for u in (now, past)]
    col, z = selected // nz, selected % nz
    i, j = table[col, :2].long().unbind(1)
    a = now[i.clamp_min(0)*nz+z] * (i >= 0)[:, None]
    b = past[j.clamp_min(0)*nz+z] * (j >= 0)[:, None]
    c, d = now[selected], past[selected]
    baseline = fixed(a, b, c, d, head, k)
    labels = [baseline]
    for lookup, revised, _ in patches.values():
        site = lookup[i]
        chosen = site >= 0
        out = baseline.clone()
        if chosen.any():
            live = revised[site[chosen], z[chosen]]
            out[chosen] = fixed(live, b[chosen], c[chosen], d[chosen], head, k)
        labels.append(out)
    return torch.stack(labels)


def load(pack, ids, seed, directory):
    tag = f'{probe.MODEL}_{seed}'
    path = probe.GEOMETRY / (tag + '.pth')
    route = Path('experiment_reports/v109_both') / (tag + '.json')
    meta = json.loads(route.read_text())
    protocol = json.loads((directory / 'protocol.json').read_text())
    weights = json.loads((directory / 'weights.json').read_text())
    scenes = {pack['scenes'][i] for i in ids}
    if (protocol['seed'] != seed or protocol['fold'] != 5 or protocol['train'] != ids
            or set(weights) != scenes or set(meta['train_scenes']) != scenes
            or len(scenes) != 6 or len(ids) != 242 or meta['fold'] != 5 or meta['seed'] != seed
            or meta['sha256'] != probe.digest(path) or meta['model'] != probe.MODEL
            or protocol['hashes'][str(path)] != meta['sha256']
            or protocol['hashes'][str(probe.CACHE)] != probe.digest(probe.CACHE)
            or {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)):
        raise ValueError('Need matching frozen v10.9 RGB student, routes and motion heads')
    fp.check_inputs(meta, pack)
    model = bench.RealV7BenchModel(probe.MODEL, pack['depth_w'], pack['depth_b']).eval()
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    fixed_head = fp.PathHead.restore('fixed_flux', meta['routes']['fixed_flux']).eval()
    v = probe.velocities()
    heads = {}
    for scene, params in weights.items():
        head = probe.Scorer(v)
        if set(params['triple']) != set(dict(head.named_parameters())):
            raise ValueError('Mismatched velocity head')
        head.load_state_dict(dict(cue=head.cue, **{k: torch.tensor(t) for k, t in params['triple'].items()}))
        heads[scene] = head.eval()
    files = [path, route, directory / 'weights.json', directory / 'protocol.json',
             Path(__file__), Path(probe.__file__), Path(fp.__file__)]
    return model, fixed_head, heads, v, meta['ego'], {str(p): probe.digest(p) for p in files}


def estimate(now, desc, history, t, delta, v, head):
    xy = sources(now)
    if not len(xy):
        return xy, now.new_zeros((0, 2)), now.new_zeros(0)
    aligned = probe.align_history(history, t, delta)
    values, weights = [], []
    for points in xy.split(256):
        block = probe.volume(desc, aligned, points, v).half().float()
        p = head(block)
        values.append(probe.spatial_median(p, v))
        weights.append(confidence(p, v))
    return xy, torch.cat(values), torch.cat(weights)


def recheck(visible, table, patches, regions, nz):
    """Outside the union of touched world pillars A is unchanged. The other
    three paths are fixed everywhere. Include all motion strata and audit sites.
    """
    affected = torch.zeros(len(table), dtype=torch.bool)
    for lookup, _, _ in patches.values():
        affected |= lookup[table[:, 0].long()] >= 0
    pieces = [visible[affected[visible // nz]], visible[::257]]
    pieces.extend(torch.as_tensor(row[-1]) for row in regions)
    return torch.unique(torch.cat(pieces))


def confusion(truth, pred, baseline=None):
    ref = truth.astype(np.int32) * 18
    counts = np.stack([np.bincount(ref + p, minlength=324).reshape(18, 18) for p in pred])
    if baseline is not None:
        counts = baseline[None] + counts - counts[:1]
        if (counts < 0).any() or not np.all(counts.sum(2) == baseline.sum(1)[None]):
            raise ValueError('Inconsistent confusion matrix update')
    return counts


def coverage(hist, frames, seed, debit):
    """Track true hits and predicted volume separately by scene and step."""
    scenes = np.array([row['scene'] for row in frames])
    steps = np.array([row['step'] for row in frames])
    for scene in ['all', *sorted(set(scenes))]:
        for k in sorted(set(steps)):
            keep = (steps == k) & ((scenes == scene) if scene != 'all' else True)
            if not keep.any():
                continue
            for mode, cm in zip(MODES + MATCHED, hist[keep].sum(0)):
                for c in MOBILE:
                    tp, gt, predicted = cm[c, c], cm[c].sum(), cm[:, c].sum()
                    yield dict(seed=seed, debit=debit, scene=scene, step=k, method=mode, category=c,
                               gt=gt, predicted=predicted, tp=tp, fp=predicted-tp,
                               precision_pct=100.*tp/predicted if predicted else None,
                               recall_pct=100.*tp/gt if gt else None)


def report(hist, frames, seed):
    scenes = np.array([row['scene'] for row in frames])
    steps = np.array([row['step'] for row in frames])
    for scene in ['all', *sorted(set(scenes))]:
        for k in range(5):
            keep = (steps == k) & ((scenes == scene) if scene != 'all' else True)
            if not keep.any():
                raise ValueError('Missing evaluation frames')
            counts = hist[keep].sum(0)
            for mode, cm in zip(MODES + MATCHED, counts):
                yield dict(seed=seed, scene=scene, step=k, method=mode, frames=int(keep.sum()),
                           visible=int(cm.sum()), **metric(cm))


@torch.inference_mode()
def run(seed, directory, out, limit, conservative=False, reference=None):
    start = time.monotonic()
    modes = MODES + MATCHED if conservative else MODES
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise ValueError('Set CUDA_VISIBLE_DEVICES=-1 for this CPU-only diagnostic')
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    pack = bench.input_cache(probe.CACHE, mmap=True)
    records, ids, anchors, strata = probe.old.support.train_data()
    if pack['gt_paths'] != [r['gt_path'] for r in records] or pack['scenes'] != [r['scene'] for r in records]:
        raise ValueError('Mismatched source data')
    model, head, estimators, v, ego, hashes = load(pack, ids, seed, directory)
    times = fp.frame_times(pack)
    scenes = [pack['scenes'][i] for i in ids]
    if limit:
        anchors = sorted(j for scene in sorted(set(scenes)) for j in
                         [a for a in anchors if scenes[a] == scene][:limit])
    anchors = set(anchors)
    frames3d = anchors if limit else set(range(len(ids)))
    use = frames3d | {j - offset for j in anchors for offset in (1, 2)}
    archived = None
    if reference is not None:
        prior = json.loads((reference / 'protocol.json').read_text())
        if (prior['seed'] != seed or prior['train'] != ids or prior['anchors'] != len(anchors)
                or prior['current_frames'] != len(frames3d) or prior['heads'] != list(MODES)
                or prior.get('conservative', False)):
            raise ValueError('Mismatched baseline archive')
        for key, digest in hashes.items():
            if key != str(Path(__file__)) and prior['hashes'].get(key) != digest:
                raise ValueError('Different input from the baseline archive')
        with (reference / 'frames.csv').open() as f:
            frame_ids = [(r['scene'], int(r['anchor']), int(r['target']), int(r['step']))
                         for r in csv.DictReader(f)]
        archived = np.load(reference / 'counts.npz', allow_pickle=False)['counts']
        hashes[str(reference / 'counts.npz')] = probe.digest(reference / 'counts.npz')
    out.mkdir(exist_ok=False, parents=True)
    probe.write_json(out / 'protocol.json', dict(
        seed=seed, fold=5, anchors=len(anchors), current_frames=len(frames3d), train=ids,
        cpu_threads=torch.get_num_threads(), argv=sys.argv, hashes=hashes, heads=list(modes),
        conservative=conservative, reference=str(reference) if reference else None,
        probabilities='Normalized half-precision frozen posteriors, CPU float32 readout',
        evaluation='Fold-5 train only. All valid camera-mask voxels. Frozen all-scene student and paths.',
        selection='Top-1 car/pedestrian sources. Only velocity head held out the evaluated scene.',
        intervention='World current only. Nominal half-second steps, nearest XY, fixed Z, vacancy capacity.'))
    hist, frames, movement = [], [], []
    groups = defaultdict(lambda: np.zeros(len(modes) + 1, np.int64))
    history = []
    verified = disagreements = 0
    previous_scene = None
    for j, i in enumerate(ids):
        if j not in use:
            continue
        scene = scenes[j]
        if previous_scene != scene:
            previous_scene = scene
            history, previous, old_raw = [], None, None
            print('scene', scene, 'frames/steps', len(frames), 'seconds', round(time.monotonic()-start, 1), flush=True)
        s2e, intrinsics = pack['s2e'][i], pack['K'][i]
        feat = pack['feats'][i].float()
        pts = bench.make_frustum_ego(s2e, intrinsics, 'cpu')
        raw = model.forward_frame(feat, None, pts)[0][0].softmax(-1).half().contiguous()
        now = normalized(raw)
        ctx = model.depth_conv(feat)[:, bench.D_BINS:]
        desc = probe.descriptor(probe.old.columns(raw), ctx, model.lifter.s_vis(ctx), s2e, intrinsics)
        delta = pack['prev2cur'][i]
        odom = delta.numpy() if history else np.eye(4)
        if j in anchors:
            if len(history) != 2:
                raise ValueError('Missing historical observations')
            xy, speed, reliability = estimate(now, desc, history, times[i], delta, v, estimators[scene])
            weight = reliability if conservative else None
            recent = ids[j-2:j+1]
            odom = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                             np.diff([times[r] for r in recent]), ego)
        if j in frames3d:
            if previous is None:
                previous, old_raw = torch.zeros_like(now), torch.zeros_like(raw)
            for k in range(5 if j in anchors else 1):
                table = fp.indices(odom, k, 200, 200, 'cpu')
                patches = {m: shifted(now, xy, speed, k, m, weight) for m in MODES[1:]} if k else {}
                if conservative and k:
                    shared = matched_weight(now, xy, speed, k, weight)
                    for name, m in zip(MATCHED, MODES[1:]):
                        patch = shifted(now, xy, speed, k, m, shared)
                        stats = patch[2]
                        if not np.isclose(stats['debit'], stats['delivered'], rtol=1.e-5, atol=1.e-5):
                            raise ValueError('Asymmetric capacity after matching')
                        patches[name] = patch
                for method, (_, _, stats) in patches.items():
                    movement.append(dict(scene=scene, frame=i, step=k, method=method, candidates=len(xy), **stats))
                # Prediction and transport do not use these labels. Restrict
                # expensive pointwise decoding to the exact evaluation domain.
                target = ids[j+k]
                label = strata.labels[target].flatten()
                visible = (strata.masks[target].flatten() & (label < 18)).nonzero().flatten()
                regions = list(strata.subsets(i, target))
                selected, baseline = visible, None
                if archived is not None:
                    if frame_ids[len(frames)] != (scene, i, target, k):
                        raise ValueError('Inconsistent ordering of archived frames')
                    baseline = archived[len(frames), 0]
                    selected = recheck(visible, table, patches, regions, now.shape[2])
                result = torch.cat([predict((previous, now), table, s, head, k, patches)
                                    for s in selected.split(16384)], 1)
                check = torch.arange(0, len(selected), 257)
                ref = head.decide(fp.query((old_raw, raw), table, selected[check]), k)
                verified += len(check)
                disagreements += int((result[0, check] != ref).sum())
                if disagreements:
                    raise ValueError('Plain CPU baseline differs from fixed_flux reference')
                pred = result.expand(len(modes), -1).numpy()
                counts = confusion(label[selected].numpy(), pred, baseline)
                if not np.all(counts.sum((1, 2)) == len(visible)):
                    raise ValueError('Unexpected camera mask count')
                frames.append(dict(scene=scene, anchor=i, target=target, step=k))
                hist.append(counts)
                for _, cls, status, region, sites in regions:
                    idx = np.searchsorted(selected.numpy(), sites)
                    if not np.array_equal(selected.numpy()[idx], sites):
                        raise ValueError('Missing visible region')
                    hits = (pred[:, idx] == cls).sum(1)
                    for scope in ('all', scene):
                        values = groups[scope, k, cls, status, region]
                        values[0] += len(idx)
                        values[1:] += hits
        history = [(desc, times[i], delta)] + history[:1]
        previous, old_raw = now, raw
    hist = np.stack(hist)
    if len(frames) != len(frames3d)+4*len(anchors):
        raise ValueError('Incomplete evaluation')
    rows = list(report(hist, frames, seed))
    amount = 'partial' if conservative else 'full'
    volume = list(coverage(hist, frames, seed, amount))
    if archived is not None and conservative:
        volume += list(coverage(archived, frames, seed, 'full'))
    regions = [dict(scene=s, step=k, category=c, status=status, region=region,
                    voxels=counts[0], **dict(zip(modes, counts[1:])))
               for (s, k, c, status, region), counts in sorted(groups.items())]
    np.savez_compressed(out / 'counts.npz', counts=hist)
    for name, table in [('frames', frames), ('metrics', rows), ('regions', regions),
                        ('movement', movement), ('coverage', volume)]:
        probe.write_csv(out / (name + '.csv'), table)
    elapsed = time.monotonic()-start
    probe.write_json(out / 'checks.json', dict(reference_sites=verified, different=disagreements, seconds=elapsed))
    for method in modes:
        block = [row for row in rows if row['scene'] == 'all' and row['method'] == method]
        print(method, 'current', round(block[0]['miou17'], 5), 'future',
              *(round(np.mean([r[key] for r in block[1:]]), 5) for key in ('miou17', 'geo', 'car', 'pedestrian')))
    print('seconds', round(elapsed, 1), 'fixed_flux checks', verified, 'different', disagreements, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=(0, 1))
    parser.add_argument('--motion', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--conservative', action='store_true',
                        help='Scale debit by the slope of the posterior distance objective at zero.')
    parser.add_argument('--reference', type=Path,
                        help='Reuse a matched full-debit baseline histogram; rescore all affected sites.')
    parser.add_argument('--anchors-per-scene', type=int, default=0,
                        help='Smoke test only. Zero scores all training frames and all legal anchors.')
    args = parser.parse_args()
    if args.anchors_per_scene < 0:
        parser.error('Need a nonnegative limit')
    run(args.seed, args.motion, args.out, args.anchors_per_scene, args.conservative, args.reference)
