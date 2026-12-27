"""Compare sparse sensor pairing against two interleavings and two occupancy projections."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sensor_pairs_v206 as s
from tools.eval import measure_metric_v199 as exact

reg, base, require = s.reg, s.base, s.require
MODES = ('full', 'bottom', 'band')


def summarize(mask, fields):
    row = dict(n=int(mask.sum()))
    for key, field in fields.items():
        total = field[mask].sum()
        row[key] = float(total) if field.dtype.kind == 'f' else int(total)
    return row


def point_stats(points, cls, gt, mask):
    """Diagnostic only. Label proxies have already been fixed independently."""
    ids = s.geom.indices(points)
    valid = ids >= 0
    visible = valid & mask.ravel()[ids]
    at = gt.ravel()[ids]
    occupied = visible & (at < 17)
    same = occupied & (s.coarse(at) == cls)
    column = np.where(mask & (gt < 17), s.coarse(gt), -1).reshape(-1, 16)
    present = valid & (cls >= 0) & (column[ids//16] == cls[:, None]).any(1)
    groups = dict(all=valid | ~valid, unknown=cls < 0, dynamic=np.isin(cls, s.DYNAMIC),
                  ped=cls == 7, ground=cls == s.GROUND)
    fields = dict(inside=valid, visible=visible, occupied=occupied, matching=same, column_match=present)
    return {k: summarize(v, fields) for k, v in groups.items()}


def cells(src, occ, first, pairs):
    active = occ.known
    closest = src.nearest()
    valid = closest >= 0
    fit = active & valid & (np.abs(occ.d-closest) <= 1)
    both = valid & active.any(0)
    metric = dict(rays=len(first), first_valid=int((first >= 0).sum()), valid_cells=int(active.any(0).sum()),
                  lidar=int(valid.sum()), has_both=int(both.sum()),
                  no_anchor=int((~valid & ~active.any(0)).sum()), pair_count=len(pairs),
                  compatible=int(fit.any(0).sum()), valid_quadrants=int(active.sum()))
    tags = s.strata(src)
    qn = np.where(src.d >= 0, src.z, 99.).argmin(0)
    winner = src.cls[qn, np.arange(src.cls.shape[1])]
    multi = np.where(src.d >= 0, src.d, 99).min(0)+3 <= src.d.max(0)
    has_dyn = np.isin(src.cls, s.DYNAMIC).any(0)
    has_ground = (src.cls == s.GROUND).any(0)
    m = np.zeros_like(valid)
    m[pairs[:, 0]] = True
    metric.update({key: int(mask.sum()) for key, mask in tags.items()})
    metric.update(sensor_quadrants=int((src.d >= 0).sum()), known_quadrants=int(src.known.sum()),
                  dynamic=int(has_dyn.sum()), ground=int(has_ground.sum()), multidepth=int(multi.sum()),
                  sensor_occ_mixed=int((m & tags['separated']).sum()), occ_pairs_cells=int(m.sum()),
                  dyn_missed_nearest=int((has_dyn & ~np.isin(winner, s.DYNAMIC)).sum()),
                  ped=int((src.cls == 7).any(0).sum()),
                  ped_missed_nearest=int(((src.cls == 7).any(0) & (winner != 7)).sum()))
    return metric


def visibility(src, ray, blocked):
    ok = src.d >= 0
    known = src.known
    delta = src.d-ray.d
    valid = ray.known
    zmatch = valid & (np.abs(delta) <= 1)
    cmatch = valid & known & (src.cls == ray.cls)
    conflict = valid & known & ~cmatch
    edge = s.strata(src)['boundary']
    dynamic = np.isin(src.cls, s.DYNAMIC)
    ground = src.cls == s.GROUND
    fields = dict(visible=valid, behind=valid & (delta > 1), ahead=valid & (delta < -1),
                  depth=zmatch, same=cmatch, conflict=conflict, joint=zmatch & cmatch)
    if blocked is not None:
        fields['blocked'] = blocked
    groups = dict(all=ok, unknown=ok & ~known, dynamic=dynamic, ped=src.cls == 7,
                  ground=ground, edge_dynamic=edge & dynamic, edge_ground=edge & ground,
                  near_dynamic=dynamic & (src.d < 28), far_dynamic=dynamic & (src.d >= 28))
    return {k: summarize(v, fields) for k, v in groups.items()}


def depth_only(src, test):
    """Include unclassified frontmost returns. Single and multi are given unit total mass."""
    single = src.nearest()
    q, i = np.nonzero((test.d >= 0) & (single >= 0))
    cls, z = test.cls[q, i], test.d[q, i]
    ok = src.d[:, i] >= 0
    fit = ok & (np.abs(src.d[:, i]-z) <= 1)
    multi = src.d.max(0)[i] >= single[i]+3
    weights = np.where(ok, 1., 0.)/ok.sum(0)
    m = dict(closest=(np.abs(single[i]-z) <= 1), equal=(fit*weights).sum(0), any=fit.any(0),
             own_q=fit[q, np.arange(len(i))], own_present=ok[q, np.arange(len(i))])
    same = src.d[q, i]
    m['own_or_closest'] = np.abs(np.where(same >= 0, same, single[i])-z) <= 1
    groups = dict(all=np.ones(len(i), bool), mixed=multi, unknown=cls < 0,
                  ground=cls == s.GROUND, dynamic=np.isin(cls, s.DYNAMIC), ped=cls == 7)
    return {k: summarize(v, m) for k, v in groups.items()}


def joint(src, test, occ):
    tags = s.strata(src)
    i, cls, values = s.scores(src, test, occ)
    masks = {k: v[i] for k, v in tags.items()}
    masks.update(dynamic=np.isin(cls, s.DYNAMIC), ped=cls == 7, ground=cls == s.GROUND,
                 edge_dynamic=np.isin(cls, s.DYNAMIC) & masks['gap_boundary'],
                 edge_ground=(cls == s.GROUND) & masks['gap_boundary'])
    return {k: summarize(mask, values) for k, mask in masks.items()}


def compare(a, b, occ, mode, method, add):
    if occ is not None:
        add('depth', (mode, method), depth_only(a, b))
    add('joint', (mode, method), joint(a, b, occ))
    _, groups, values = s.order(a, b)
    add('order', (mode, method), {k: summarize(mask, values) for k, mask in groups.items()})


def replay(reference, table):
    count = 0
    with (reference/'rays.csv').open() as f:
        for row in csv.DictReader(f):
            key = row.pop('split'), row.pop('mode')
            if key[1] not in MODES:
                continue
            require(key in table, 'Missing reference arm')
            for field, value in row.items():
                require(table[key][field] == int(value), 'v199 mismatch '+str((key, field)))
                count += 1
    require(count == len(table)*9, 'Incomplete v199 parity check')
    return count


def save(folder, maps, report):
    headers = dict(points=('split', 'group'), cells=('split', 'mode'))
    for tag in ('visibility', 'depth', 'joint', 'order'):
        headers[tag] = ('split', 'mode', 'test', 'group')
    folder.mkdir(parents=True)
    for tag, records in maps.items():
        rows = [dict(zip(headers[tag], key), **rec) for key, rec in sorted(records.items())]
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (folder/(tag+'.csv')).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')


def run(root, reference, out):
    require(not out.exists(), 'Use a fresh output directory')
    reg.windows.worker_init(0)
    ds, raw = exact.train(root)
    ref = json.loads((reference/'summary.json').read_text())
    require(ds.identity == ref['train'] and len(ds.tokens) == ref['anchors'] and
            reg.digest(Path(base.__file__)) == ref['runner_sha256'] and
            reg.digest(Path(base.g.__file__)) == ref['geometry_sha256'], 'Expected frozen v199 controls')
    boxes = s.annotations(raw)
    tables = defaultdict(lambda: defaultdict(Counter))
    totals = Counter()
    for index, t in enumerate(ds.indices):
        scene, token = ds.scenes[index], ds.tokens[index]
        splits = (scene, ref['light'][scene], 'total')

        def add(tag, prefix, summaries):
            for group, values in summaries.items():
                for split in splits:
                    tables[tag][(split, *prefix, group)].update(values)

        r, (gt, visible) = raw.frame(token), ds.targets(index)
        points, radius = s.scan(r)
        cls, count = s.proxies(points, radius, r['world'][-1], boxes[token])
        add('points', (), point_stats(points, cls, gt, visible))
        totals.update(points=len(points), unknown=int((cls < 0).sum()), boxes=len(boxes[token]),
                      ambiguous=int((count > 1).sum()), anchors=1)
        idx = np.arange(len(points))
        splits_by_point = dict(beam=(idx % 2 == 0), firing=(idx//32 % 2 == 0))
        for mode in MODES:
            bounds, spec = base.geometry(ds, t, r, mode)
            d, c, pairs, _, centre = base.hits(spec, torch.from_numpy(gt), torch.from_numpy(visible))
            occ = s.Slots(s.coarse(c), np.where(c >= 0, d, -1))
            proj = s.projected(points, r, bounds)
            src = s.nearest(proj, cls)
            values = cells(src, occ, centre, pairs)
            for split in splits:
                tables['cells'][(split, mode)].update(values)
            ray, blocked = s.real_rays(src, points, r, gt, visible)
            for name, target, invalid in [('original', ray, blocked), ('quadrant', occ, None)]:
                add('visibility', (mode, name), visibility(src, target, invalid))
                compare(src, target, None, mode, name, add)
            for name, hold in splits_by_point.items():
                even, odd = s.nearest(proj, cls, hold), s.nearest(proj, cls, ~hold)
                both = np.minimum(np.where(even.z > 0, even.z, 99.), np.where(odd.z > 0, odd.z, 99.))
                require(np.array_equal(src.z, np.where(both == 99., 0., both)), 'Recombined sensor mismatch')
                for train, test in ((even, odd), (odd, even)):
                    compare(train, test, occ, mode, name, add)
        if index in (0, 9) or (index+1) % 40 == 0:
            print(index+1, scene, tables['cells'][('total', 'full')]['separated'],
                  tables['order'][('total', 'full', 'firing', 'all')], flush=True)

    checks = replay(reference, tables['cells'])
    for key, v in tables['joint'].items():
        if key[-1] == 'pure':
            require(max(abs(v['paired']-v[k]) for k in ('marginal', 'crossed')) < 1.e-6,
                    'On a single class, permutations must leave joint support unchanged')
    for v in tables['order'].values():
        require(v['both'] == v['correct']+v['reversed']+v['ambiguous'], 'Unaccounted pairs')
    paths = (Path(__file__), Path(s.__file__), Path(s.geom.__file__), Path(reg.__file__),
             Path(base.__file__), Path(base.g.__file__), Path(base.surface.__file__),
             reference/'rays.csv', reference/'summary.json')
    report = dict(train=ds.identity, light=ref['light'], modes=MODES, totals=totals,
                  lidarseg_index=(raw.meta/'lidarseg.json').exists(), lidarseg_dir=(root/'lidarseg').exists(),
                  raw_ground_epsilon_m=.20, min_dynamic_above_box_base_m=.20, min_range_proxy_m=2.,
                  separation_bins=3, depth_tolerance_bins=1, reference_matches=checks,
                  sha256={path.name: reg.digest(path) for path in paths})
    save(out, tables, report)
    print(totals, checks)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path, default=Path('experiment_reports/v199_coverage'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(), args.reference, args.out)
