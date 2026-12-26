"""Exploratory mass-matched uncertainty transport on the spatial outer fits.

The median displacement of each source stays fixed. Symmetric off-center
atoms share the minimum capacity on both sides, for both directions and for
the collapsed point control. All six interventions use identical source mass.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import spatial_outer_v130 as spatial
from tools.eval import summarize_motion_v130 as summary

m = spatial.m
tp, fp, probe = m.tp, m.fp, m.probe
SHAPES = ('point', 'spread')
ARMS = (m.MODES[0],) + tuple(shape+'_'+sign for shape in SHAPES for sign in m.MODES[1:])
PAIR = [0, 2, 1, 4, 3]
WEIGHTS = [.5, .125, .125, .125, .125]


def root_moment(prob, velocity, center):
    """Symmetric square root of the 2-D second moment about a given estimate."""
    if (prob.shape != (len(center), len(velocity)) or center.shape[1:] != (2,)
            or velocity.shape[1:] != (2,) or (prob < 0.).any()
            or not torch.allclose(prob.sum(1), prob.new_ones(len(center)), atol=1.e-6)):
        raise ValueError('Invalid posterior')
    residual = velocity.double()[None] - center.double()[:,None]
    moment = (residual.transpose(1,2)*prob.double()[:,None]) @ residual
    a, b, c = moment[:,0,0], moment[:,0,1], moment[:,1,1]
    root_det = (a*c-b*b).clamp_min(0.).sqrt()
    denom = (a+c+2.*root_det).sqrt().clamp_min(1.e-12)
    identity = torch.eye(2, device=center.device, dtype=moment.dtype)
    root = (moment+root_det[:,None,None]*identity)/denom[:,None,None]
    if not torch.isfinite(root).all():
        raise ValueError('Invalid second moment')
    return root.to(center.dtype)


def offsets(velocity, width, k):
    if k not in (1,2,3) or width.shape != (len(velocity), 2, 2):
        raise ValueError('Wrong horizon or uncertainty')
    center = torch.round(velocity*(.5*k/probe.STEP)).long()
    # 2 * extra_seconds = k-1. Offsets are integer and antithetic in pairs.
    a, b = torch.round(width*((k-1)/probe.STEP)).long().unbind(2)
    return torch.stack((center, center+a, center-a, center+b, center-b), 1)


def allocation(now, xy, delta, weight):
    """Per-origin, per-atom, per-height, per-class common mass."""
    nx, ny, nz, nc = now.shape
    peak, cls = now[xy[:,0],xy[:,1]].max(-1)
    mobile = cls[...,None] == torch.tensor(tp.MOBILE)
    base = peak*weight[:,None]*mobile.any(-1)
    proposal = base[:,None,:]*base.new_tensor(WEIGHTS)[None,:,None]
    point = delta[:,:1].expand_as(delta)
    # A ray must fit in all arms, its mirror and the undiffused arm.
    limits = torch.minimum(xy, torch.tensor([nx-1,ny-1])-xy)
    fits = (delta.abs() <= limits[:,None]).all(-1) & delta.ne(0).any(-1)
    fits = fits & fits[:,PAIR] & fits[:,:1]
    proposal = proposal*fits[...,None]
    capacity = torch.ones_like(proposal)
    room = now[...,17].reshape(nx*ny,nz)
    for shape in (point, delta):
        for sign in (1, -1):
            dest = xy[:,None]+sign*shape
            address = (dest[...,0]*ny+dest[...,1]).masked_fill(~fits, 0)
            demand = torch.zeros_like(room)
            demand.index_add_(0, address.flatten(), proposal.flatten(0,1))
            ratio = room/demand.clamp_min(1.e-8)
            capacity = torch.minimum(capacity, ratio[address])
    capacity = torch.minimum(capacity, capacity[:,PAIR])
    shared = proposal*capacity
    if (not torch.equal(shared, shared[:,PAIR]) or not torch.isfinite(shared).all()
            or (shared < 0.).any() or (shared.sum(1) > base+1.e-6).any()):
        raise ValueError('Unequal antithetic mass')
    return shared[...,None]*mobile[:,None], base


def patch(now, xy, delta, mass, mode):
    """Sparse probability update with no discarded mass at the receiving end."""
    nx, ny, nz, nc = now.shape
    signs = {'forward':(1,), 'reverse':(-1,), 'unsigned':(1,-1)}[mode]
    active = mass.sum((-1,-2)) > 0.
    keep = active.any(1)
    source = (xy[keep,0]*ny + xy[keep,1])
    target = torch.cat([(xy[:,None]+sign*delta)[active] for sign in signs])
    if (target < 0).any() or (target >= torch.tensor([nx,ny])).any():
        raise ValueError('Clipped spread destination')
    dest = target[:,0]*ny+target[:,1]
    ids = torch.unique(torch.cat((source, dest)))
    lookup = torch.full((nx*ny+1,), -1, dtype=torch.long)
    lookup[ids] = torch.arange(len(ids))
    result = now.reshape(-1,nz,nc)[ids]
    debit = result.new_zeros((len(ids),nz,2))
    debit[lookup[source]] = mass[keep].sum(1)
    incoming = torch.zeros_like(debit)
    incoming.index_add_(0, lookup[dest], mass[active].repeat(len(signs),1,1)/len(signs))
    if (incoming.sum(2) > result[...,17]+1.e-5).any():
        raise ValueError('Unmatched capacity')
    result[...,list(tp.MOBILE)] += incoming-debit
    result[...,17] += debit.sum(2)-incoming.sum(2)
    if not torch.isfinite(result).all() or (result < -1.e-5).any():
        raise ValueError('Invalid final probability')
    result.clamp_(min=0.)
    if (result.sum(-1)-1.).abs().gt(1.e-5).any():
        raise ValueError('Inconsistent probability simplex')
    return lookup, result, dict(debit=debit.double().sum().item(), delivered=incoming.double().sum().item())


def controls(now, xy, velocity, weight, width, k):
    if (weight < 0.).any() or (weight > 1.).any():
        raise ValueError('Invalid source confidence')
    delta = offsets(velocity, width, k)
    mass, base = allocation(now, xy, delta, weight)
    patches = {}
    for shape, movement in zip(SHAPES, (delta[:,:1].expand_as(delta), delta)):
        for mode in m.MODES[1:]:
            patches[shape+'_'+mode] = patch(now, xy, movement, mass, mode)
    amounts = [r[k] for _, _, r in patches.values() for k in ('debit','delivered')]
    if not np.allclose(amounts, amounts[0], rtol=1.e-6, atol=1.e-6):
        raise ValueError('Unequal mass across arms')
    off = delta.ne(delta[:,:1]).any(2)
    diagnostics = dict(proposed=base.sum().item(), admitted=amounts[0],
                       diffused=mass[off].sum().item(), mass_gap=max(amounts)-min(amounts))
    return patches, diagnostics


def estimate(now, obs, times, v, head):
    xy = tp.sources(now)
    if not len(xy):
        return xy, now.new_zeros((0,2)), now.new_zeros(0), now.new_zeros((0,2,2))
    aligned = probe.align_history(obs.history, times[obs.i], obs.delta)
    values, weights, widths = [], [], []
    for sites in xy.split(256):
        block = probe.volume(obs.desc, aligned, sites, v).half().float()
        prob = head(block)
        center = probe.spatial_median(prob, v)
        values.append(center)
        weights.append(tp.confidence(prob, v))
        widths.append(root_moment(prob, v, center))
    return xy, torch.cat(values), torch.cat(weights), torch.cat(widths)


def restore(d, root, fold, seed, cache_hash):
    directory = root/f'v130_spatial_{fold}_{seed}'
    protocol = json.loads((directory/'protocol.json').read_text())
    protocol.pop('argv')
    ids, anchors = spatial.training_ids(d, fold)
    head = json.loads((directory/'heads.json').read_text())[fold]
    if (protocol['train'] != ids or protocol['train_anchors'] != anchors
            or protocol['fold'] != fold or protocol['seed'] != seed or protocol['epochs'] != 6
            or protocol['hashes'][str(probe.CACHE)] != cache_hash
            or set(head['train']) != set(m.SCENES)-set(m.FOLDS[fold])
            or set(head['test']) != set(m.FOLDS[fold])):
        raise ValueError('Wrong outer models')
    model = m.bench.RealV7BenchModel(probe.MODEL, d.pack['depth_w'], d.pack['depth_b'])
    model = spatial.restore_student(model, protocol, directory)
    fixed = fp.PathHead.restore('fixed_flux', json.loads((directory/'routes.json').read_text())).eval()
    v = probe.velocities()
    motion = probe.Scorer(v)
    motion.load_state_dict(dict(cue=motion.cue, **{k:torch.tensor(t) for k,t in head['parameters'].items()}))
    frames = summary.read_csv(directory/'frames.csv')
    with np.load(directory/'counts.npz', allow_pickle=False) as results:
        original = {int(r['anchor']):h for r,h in zip(frames, results['hist'])}
    hashes = {str(directory/name):probe.digest(directory/name) for name in
              ('protocol.json','student.pth','heads.json','routes.json','counts.npz')}
    return model, fixed, v, motion.eval(), original, hashes


def score_regions(d, obs, k, selected, pred):
    i = obs.i
    for track, c, status, region, cells in d.strata.subsets(i, i+k):
        speed = status
        if status == 'moving':
            if track not in d.strata.box[i] or track not in d.strata.box[i-1]:
                speed = 'missing_history'
            else:
                past = m.displacement(d.strata, i, track, i-1, i)
                speed = 'fast' if np.linalg.norm(past)/(d.times[i]-d.times[i-1]) >= 5. else 'slower'
        idx = np.searchsorted(selected, cells)
        if not np.array_equal(selected[idx], cells):
            raise ValueError('Missing valid target')
        hit = (pred[:,idx]==c).sum(1)
        yield dict(step=k, anchor=i, scene=obs.scene, fold=m.SCENES[obs.scene],
                   track=track, category=c, status=status, speed=speed,
                   region=region, voxels=len(cells), **dict(zip(ARMS, hit)))


def pool_regions(rows):
    groups = defaultdict(list)
    for r in rows:
        scopes = ('all', r['scene'], 'fold-'+r['fold'], 'speed-'+r['speed'])
        for scope in scopes:
            groups[r['step'],scope,r['category'],r['status'],r['region']].append(r)
    for (step,scope,c,status,region), items in sorted(groups.items()):
        totals = {key:sum(r[key] for r in items) for key in ('voxels', *ARMS)}
        rates = {k+'_pct':100.*totals[k]/totals['voxels'] for k in ARMS}
        yield dict(step=step, scope=scope, category=c, status=status, region=region,
                   tracks=len({r['track'] for r in items}), instances=len(items), **totals, **rates)


def pool_metrics(hist, frames, edits):
    for k in (2,3):
        keep = np.array([r['step']==k for r in frames])
        windows = [r for r in frames if r['step']==k]
        for shape in SHAPES:
            index = [0]+[ARMS.index(shape+'_'+s) for s in m.MODES[1:]]
            for row in summary.metrics(hist[keep][:,index], windows, edits[keep][:,:,index]):
                if shape == 'spread' and row['mode'] == 'fixed_flux':
                    continue
                if row['mode'] != 'fixed_flux':
                    row['mode'] = shape+'_'+row['mode']
                yield dict(step=k, **row)


@torch.no_grad()
def run(root, seed, out):
    start = time.monotonic()
    m.initialize(seed)
    if out.exists():
        raise FileExistsError(out)
    d = m.load_data()
    hashes = {str(file):probe.digest(file) for file in
              (probe.CACHE, Path(__file__), Path(m.__file__), Path(m.bench.__file__), Path(tp.__file__))}
    frames, edits, counts, regions = [], [], [], []
    checked, replayed = 0, set()
    for fold in m.FOLDS:
        model, fixed, v, head, prior, sources = restore(d, root, fold, seed, hashes[str(probe.CACHE)])
        hashes.update(sources)
        for obs in m.observe(d, model, m.FOLDS[fold]):
            if obs.j not in d.anchors:
                continue
            old, now = tp.normalized(obs.old), tp.normalized(obs.raw)
            xy, velocity, weight, width = estimate(now, obs, d.times, v, head)
            audit = obs.scene not in replayed
            for k in ((1,2,3) if audit else (2,3)):
                patches, stats = controls(now, xy, velocity, weight, width, k)
                table = fp.indices(obs.odom, k, 200, 200, 'cpu')
                i = obs.i+k
                label = d.strata.labels[i].flatten()
                selected = (d.strata.masks[i].flatten() & (label < 18)).nonzero().flatten()
                pred = torch.cat([tp.predict((old,now), table, pick, fixed, k, patches)
                                  for pick in selected.split(16384)], 1)
                check = fixed.decide(fp.query((obs.old,obs.raw), table, selected[::257]), k)
                if not torch.equal(check, pred[0,::257]):
                    raise ValueError('Original fixed flux differs')
                truth, pred = label[selected].numpy(), pred.numpy()
                hist = tp.confusion(truth, pred)
                if k == 1:
                    if (not np.array_equal(hist[:4], prior[obs.i])
                            or not np.array_equal(pred[1:4], pred[4:])):
                        raise ValueError('Zero-width controls fail to replay the original probe')
                    replayed.add(obs.scene)
                    print('replay', obs.scene, len(frames), round(time.monotonic()-start,1), flush=True)
                    continue
                checked += len(check)
                frames.append(dict(anchor=obs.i, scene=obs.scene, fold=fold, step=k,
                                   target=i, ego=m.ego_group(obs.delta.numpy()), visible=len(selected), **stats))
                counts.append(hist)
                edits.append(np.stack([m.transitions(truth, pred, c) for c in tp.MOBILE]))
                regions.extend(score_regions(d, obs, k, selected.numpy(), pred))
    expected = {(d.ids[j],k) for j in d.anchors for k in (2,3)}
    if (replayed != set(m.SCENES) or len(frames) != len(expected)
            or {(r['anchor'],r['step']) for r in frames} != expected):
        raise ValueError('Unexpected scene coverage')
    hist, edits = np.stack(counts), np.stack(edits)
    out.mkdir(parents=True, exist_ok=False)
    tables = dict(frames=frames, metrics=pool_metrics(hist, frames, edits), regions=pool_regions(regions))
    for name, rows in tables.items():
        probe.write_csv(out/(name+'.csv'), rows)
    np.savez_compressed(out/'counts.npz', hist=hist, transitions=edits)
    mass = {}
    for k in (2,3):
        group = [r for r in frames if r['step']==k]
        mass[k] = {key:float(np.mean([r[key] for r in group])) for key in ('proposed','admitted','diffused')}
    stats = dict(seed=seed, cpu_threads=1, arms=ARMS, steps=[2,3], anchors=len(d.anchors),
                 hashes=hashes, reference_sites=checked, replayed_first_anchor=sorted(replayed),
                 max_mass_gap=max(r['mass_gap'] for r in frames), mean_mass=mass,
                 elapsed=time.monotonic()-start, argv=sys.argv)
    probe.write_json(out/'checks.json', stats)
    print('mass', mass, 'elapsed', stats['elapsed'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--seed', type=int, choices=(0,1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.seed, args.out)
