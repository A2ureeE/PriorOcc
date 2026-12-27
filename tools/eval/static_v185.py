"""CPU-only static 4D fast paths, strict certificates and separate world-only controls."""
from argparse import ArgumentParser
import gc
import json
import math
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import distance_transform_cdt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import structure_v185 as base

check = base.check
TARGET = (11, 15)
MOVING = (2, 3, 4, 5, 6, 7, 9, 10)
EPS = 2.e-5


def dynamic(label):
    return (label >= 2) & (label <= 10) & (label != 8)


def static(label):
    return (label == 11) | (label == 15)


def constants(head):
    """All tables depend only on fixed_flux coefficients. No per-voxel exp."""
    check(head.mode == 'flux' and head.occupancy.mode == 'dual', 'Expected fixed_flux')
    g = head.agreement[:, :, head.groups[:17]]
    d = head.direction[:, :, head.groups[:17]]
    low = head.bias[:17]+(g-d.abs()).clamp_max(0)
    high = head.bias[:17]+(g+d.abs()).clamp_min(0)
    other = high[:, :, None, :].expand(-1, -1, 17, -1)
    other = other.masked_fill(torch.eye(17, dtype=torch.bool), -torch.inf).amax(-1)
    return dict(lower=low.exp(), upper=other.exp(), envelope=high.amax((0, 1)).exp(),
                gw=head.occupancy.routes.softmax(-1), sw=head.routes.softmax(-1),
                gb=head.occupancy.bias.exp(), sb=head.bias[:17].exp())


def distances(mask):
    check(mask.ndim == 2, 'Expected an XY mask')
    if mask.any():
        return torch.from_numpy(distance_transform_cdt(~mask.numpy(), metric='chessboard'))
    return torch.full_like(mask, 100000, dtype=torch.int32)


def describe(p, t):
    """First five scalars suffice for free and simple static certificates.

    A weighted competitor ceiling is optional. The remaining fields describe
    approximate policies only. All are computed once per source, before warps.
    """
    x = p.reshape(-1, 18)
    a = x/x.sum(1, keepdim=True).clamp_min(1.e-8)
    top, ids = a[:, :17].topk(2, 1)
    label = ids[:, 0]
    gate = a*t['gb']
    free = gate[:, 17]-gate[:, :17].amax(1)
    rival = (a[:, :17]*t['envelope']).scatter(1, label[:, None], 0.).amax(1)
    world = (a[:, :17]*t['sb']).argmax(1).masked_fill(free > 0, 17)
    potentially_dynamic = dynamic(world) | (a[:, list(MOVING)].sum(1) >= .25)
    distance = distances(potentially_dynamic.view(200, 200, 16).any(2)).flatten()
    same_id = a.gather(1, world[:, None]).flatten()
    return torch.stack((label.float(), top[:, 0], top[:, 1], a[:, 17], free, rival,
                        world.float(), same_id, distance.repeat_interleave(16).float()), 1)


def bounds(features, t, k, eps=EPS):
    """World-current top class determines a candidate, never the target class."""
    label, first, second, pf, gap, rival, _, _, _ = features.unbind(2)
    c = label[:, 0].long()
    match = label == c[:, None]
    low = match*first
    high = torch.where(match, second, first)
    w = t['gw'][k]
    yes = (gap*w).sum(1) > eps
    nonempty = t['gb'][c]*(low*w).sum(1) > t['gb'][17]*(pf*w).sum(1)+eps
    v = t['sw'][k]
    def blend(x, coeff):
        return ((x*v).view(-1, 2, 2).sum(2)*coeff[k].T[c]).sum(1)
    lower = blend(low, t['lower'])
    upper = blend(high, t['upper'])
    envelope = torch.where(match, rival, torch.maximum(rival, first*t['envelope'][label.long()]))
    upper2 = (envelope*v).sum(1)
    base_ok = nonempty & (lower > upper+eps)
    extra_ok = nonempty & (lower > torch.minimum(upper, upper2)+eps)
    return yes, c, base_ok, extra_ok


def alternatives(features, k):
    """No label, target-camera pose or future observations enter a decision."""
    label = features[:, :, 6].long()
    probability = features[:, :, 7]
    supported = probability > 0
    world = label[:, 0]
    pick = supported[:, 0] & static(world)
    clear = pick & (label[:, 1] == world) & (probability[:, :2].amin(1) >= .5)
    dist = features[:, :, 8].amin(1)
    quiet = dist > 5
    cautious = dist > math.ceil((2.+5.*k*.5)/.4)
    road = (clear & (world == 11)).reshape(-1, 16).any(1).repeat_interleave(16)
    return world, dict(all_world=supported[:, 0], static_world=pick,
                       stable=clear, quiet=clear & quiet, horizon=clear & cautious,
                       whole_road=road, quiet_road=road & quiet, horizon_road=road & cautious)


def probe(core, pair, evidence, t, table, k):
    vectors, labels, policies = [], [], []
    for v in torch.arange(640000).split(16384):
        a, b = table[v//16, :2].long().T*16+v%16
        feature = torch.stack([bank[i.clamp_min(0)]*(i>=0)[:, None]
                               for bank, i in zip((evidence[1], evidence[0], evidence[1], evidence[0]),
                                                  (a, b, v, v))], 1)
        skip, c, fast, extra = bounds(feature, t, k)
        world, actions = alternatives(feature, k)
        winner = core.head.decide(base.train.fp.query(pair, table, v), k)
        check(not ((skip & (winner != 17)) | (extra & (winner != c)) | (fast & ~extra)).any(),
              'An exact bound changed a predicted label')
        focus = static(c)
        wide = (c >= 11) & (c < 17)
        flags = dict(free=skip, static=fast & focus, static_extra=extra & focus,
                     road=extra & (c == 11), manmade=extra & (c == 15), wide=extra & wide,
                     any_top=extra, simple=skip | (fast & focus), merged=skip | (extra & focus),
                     combined_wide=skip | (extra & wide), combined_any=skip | extra)
        vectors.append(torch.stack(list(flags.values()), 1))
        labels.append(torch.stack((winner, world), 1).byte())
        policies.append(torch.stack(list(actions.values()), 1))
    actual, world = torch.cat(labels).long().T
    exact = dict(zip(flags, torch.cat(vectors).T))
    alternate = dict(zip(actions, torch.cat(policies).T))
    return actual, world, exact, alternate


def counts(actual, flags, ids):
    exact, layers = [], []
    for mode, mask in flags.items():
        exact.append(dict(**ids, mode=mode, n=len(mask), selected=int(mask.sum()),
                          pillars=int(mask.view(-1, 16).all(1).sum()),
                          blocks=int(mask.view(-1, 64).all(1).sum())))
    rows = dict(**flags, original_free=actual == 17, original_road=actual == 11,
                original_manmade=actual == 15, original_dynamic=dynamic(actual))
    histogram = {k: v.reshape(-1, 16).sum(0).tolist() for k, v in rows.items()}
    for z in range(16):
        layers.append(dict(**ids, z=z, n=len(actual)//16, **{k: h[z] for k, h in histogram.items()}))
    return exact, layers


def future_labels(ds, i, table, k):
    """Training-scene targets are opened only for retrospective risk accounting."""
    j = ds.indices[i]
    check(ds.infos[j]['forecast']['future_tokens'][k-1] == ds.infos[j+k]['token'],
          'Wrong target timestamp')
    original, known = ds._target(j)
    target, visible = ds._target(j+k)
    valid = torch.from_numpy(visible).flatten()
    truth = torch.from_numpy(target).flatten()
    traffic = valid & dynamic(truth)
    # A visible road column with no visible moving-category object in its
    # current view. A is the model's forecast warp, not the true future pose.
    clean = (known & (original == 11)).any(2) & ~(known & np.isin(original, MOVING)).any(2)
    a = table[:, 0].long()
    road = torch.from_numpy(clean).flatten()[a.clamp_min(0)] & (a >= 0)
    return truth, valid, traffic, traffic & road.repeat_interleave(16)


def risks(actual, world, masks, labels, ids):
    truth, valid, traffic, hazard = labels
    changed = world != actual
    lost = changed & (actual == truth)
    gain = changed & (world == truth)
    out = []
    for mode, mask in masks.items():
        swapped = changed & mask
        out.append(dict(**ids, mode=mode, n=len(mask), selected=int(mask.sum()),
                        pillars=int(mask.view(-1, 16).all(1).sum()), changed=int(swapped.sum()),
                        removed_dynamic=int((swapped & dynamic(actual) & ~dynamic(world)).sum()),
                        removed_car=int((swapped & (actual == 4)).sum()),
                        removed_ped=int((swapped & (actual == 7)).sum()),
                        visible=int(valid.sum()), visible_selected=int((valid & mask).sum()),
                        visible_diff=int((valid & swapped).sum()),
                        visible_correct_lost=int((valid & mask & lost).sum()),
                        visible_correct_gained=int((valid & mask & gain).sum()),
                        traffic=int(traffic.sum()), traffic_selected=int((traffic & mask).sum()),
                        traffic_lost=int((traffic & mask & lost).sum()),
                        traffic_gained=int((traffic & mask & gain).sum()),
                        hazard=int(hazard.sum()), hazard_selected=int((hazard & mask).sum()),
                        hazard_lost=int((hazard & mask & lost).sum()),
                        hazard_gained=int((hazard & mask & gain).sum())))
    return out


def pooled(rows, by):
    result = []
    for value in dict.fromkeys(r[by] for r in rows):
        items = [r for r in rows if r[by] == value]
        nums = {k: sum(int(r[k]) for r in items) for k in items[0]
                if k not in ('scene', 'step', 'seed', by)}
        result.append({by: value, **nums})
    return result


@torch.inference_mode()
def run(root, out):
    check(not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'Choose a fresh CPU-only run')
    start = perf_counter()
    base.windows.worker_init(0)
    ds, _ = base.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    selected = base.anchors(ds)
    identity = dict(index=ds.identity, models={}, inputs={}, threshold=EPS, torch=str(torch.__version__),
                    code={p.name: base.file_hash(p) for p in (Path(__file__), Path(base.__file__),
                          Path(base.train.fp.__file__), Path(base.windows.__file__))})
    entries, levels, records = [], [], []
    for seed in (0, 1):
        core, identity['models'][seed] = base.source(ds, seed)
        t = constants(core.head)
        for i in selected:
            x, source = base.inputs(ds, i)
            check(identity['inputs'].setdefault(ds.tokens[i], source) == source, 'Changed input')
            motion = base.train.fp.ego_motion.extrapolate(x.prev2cur[0], x.gaps[0], 'acceleration')
            pair = tuple(core._frame(frame, False)[0][0].softmax(-1).contiguous()
                         for frame in (x.previous, x.current))
            evidence = tuple(describe(p, t) for p in pair)
            for k in range(1, 5):
                ids = dict(seed=seed, scene=ds.scenes[i], step=k)
                table = base.train.fp.indices(motion, k, 200, 200, 'cpu')
                actual, world, flags, alternate = probe(core, pair, evidence, t, table, k)
                exact, layers = counts(actual, flags, ids)
                entries.extend(exact)
                levels.extend(layers)
                labels = future_labels(ds, i, table, k)
                records.extend(risks(actual, world, alternate, labels, ids))
                print(seed, ds.scenes[i], k,
                      [round(r['selected']/6400., 2) for r in exact],
                      round(perf_counter()-start, 1), flush=True)
            del x, pair, evidence
        del core
        gc.collect()
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA access')
    identity.update(seconds=perf_counter()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows, key in [('exact', entries, 'mode'), ('approx', records, 'mode'), ('height', levels, 'z')]:
        base.save(out/(name+'.csv'), rows)
        base.save(out/(name+'_total.csv'), pooled(rows, key))
    (out/'sources.json').write_text(json.dumps(identity, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'experiment_reports/v185_static')
    run(**vars(parser.parse_args()))
