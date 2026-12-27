"""Paired sensor hold-outs and v173 projection checks. No model or development frames."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_pairs_v206 as prior, depth_event_v209 as ev

s, base, reg, require = prior.s, prior.base, prior.reg, prior.require
MODES = ('horizontal', 'vertical', 'own', 'opposite')
CONTROLS = prior.MODES
SCREENS = ('open_horizontal', 'open_own', *ev.MODES)


def routes(src, test):
    """Only source geometry and query quadrant for each prediction. Class is used to score groups."""
    single = src.nearest()
    q, i = np.nonzero((test.d >= 0) & (single >= 0))
    y, z = test.cls[q, i], test.d[q, i]
    fields = dict(nearest=np.abs(single[i]-z) <= 1)
    bins = torch.from_numpy(src.d)
    for mode in MODES:
        pred = ev.candidates(bins, mode).numpy()[q, i]
        fields[mode] = np.abs(np.where(pred < 88, pred, single[i])-z) <= 1
    mixed = src.d.max(0)[i]-single[i] >= 3
    groups = dict(all=np.ones(len(i), bool), mixed=mixed, dynamic=np.isin(y, ev.MOVABLE),
                  car=y == 4, ped=y == 7, ground=y == s.GROUND,
                  mixed_car=mixed & (y == 4), mixed_ped=mixed & (y == 7))
    return {k: prior.summarize(mask, fields) for k, mask in groups.items()}


def screen(src, test, occ, mode):
    """Prior approval uses only source depths and occupancy. Held-out points are diagnostics."""
    d, c = occ.d, occ.cls
    anchor, use = ev.selection(torch.from_numpy(src.d), (torch.from_numpy(d), torch.from_numpy(c)),
                               mode.removeprefix('open_'), guard=not mode.startswith('open_'))
    a = anchor.numpy()
    use = use.numpy()
    q, i = np.nonzero(use)
    winner = np.where(src.d >= 0, src.z, 99.).argmin(0)
    near = src.cls[winner[i], i]
    y, z = test.cls[q, i], test.d[q, i]
    cls, target = c[q, i], d[q, i]
    valid, labeled = z >= 0, y >= 0
    cls_match = y == cls
    anchor_match = valid & (np.abs(a[i]-z) <= 1)
    target_match = valid & (np.abs(target-z) <= 1)
    fields = dict(returns=valid, labeled=labeled, anchor=anchor_match, extra=target_match,
                  class_ok=cls_match, class_and_extra=cls_match & target_match,
                  class_and_anchor=cls_match & anchor_match,
                  anchor_dynamic=np.isin(near, ev.MOVABLE), anchor_car=near == 4,
                  anchor_ped=near == 7, anchor_ground=near == s.GROUND,
                  anchor_unknown=near < 0)
    groups = dict(all=np.ones(len(i), bool), car=cls == 4, ped=cls == 7,
                  crossing=(c[:, i] == s.GROUND).any(0))
    rows = {}
    for group, mask in groups.items():
        values = prior.summarize(mask, fields)
        values['cells'] = int(np.unique(i[mask]).size)
        rows[group] = values
    return rows


def save(path, tables, headers, info):
    path.mkdir(parents=True)
    for table, records in tables.items():
        rows = [dict(zip(headers[table], k), **v) for k, v in sorted(records.items())]
        with (path/(table+'.csv')).open('w', newline='') as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    (path/'summary.json').write_text(json.dumps(info, sort_keys=True, indent=2)+'\n')


def run(root, ref, out):
    require(not out.exists(), 'Use a fresh output directory')
    reg.windows.worker_init(0)
    ds, raw = prior.exact.train(root)
    ref_info = json.loads((ref/'summary.json').read_text())
    require(ds.identity == ref_info['train'] and ref_info['modes'] == list(CONTROLS),
            'Unexpected v206 training data or grids')
    for src in (prior, s, reg, base, base.g, base.surface):
        p = Path(src.__file__)
        require(ref_info['sha256'][p.name] == reg.digest(p), 'v206 source drift')
    boxes = s.annotations(raw)
    projector = ev.Projector(ds)
    tables = defaultdict(lambda: defaultdict(Counter))
    stats = Counter()
    for index, t in enumerate(ds.indices):
        scene, token = ds.scenes[index], ds.tokens[index]
        splits = (scene, ref_info['light'][scene], 'total')

        def add(name, prefix, records, stages):
            for k, v in records.items():
                for level in stages:
                    tables[name][(level, *prefix, k)].update(v)

        r, (gt, vis) = raw.frame(token), ds.targets(index)
        pts, radius = s.scan(r)
        cls, _ = s.proxies(pts, radius, r['world'][-1], boxes[token])
        sensor = (token, ds._lidar[t], ds._k[t], ds._s2e[t])
        near, bins = ev.unpack(projector.frame(*sensor))
        baseline = ds.frame(*sensor)
        require(torch.equal(baseline, near), 'v173 nearest camera Z changed')
        stats.update(frames=1, exact_cells=near.numel())
        idx = np.arange(len(pts))
        for grid in CONTROLS:
            bounds, spec = base.geometry(ds, t, r, grid)
            d, c, *_ = base.hits(spec, torch.from_numpy(gt), torch.from_numpy(vis))
            occ = s.Slots(s.coarse(c), np.where(c >= 0, d, -1))
            projected = s.projected(pts, r, bounds)
            src = s.nearest(projected, cls)
            if grid == 'full':
                stats.update(fp32_slots=bins.numel(), fp32_bin_diff=int((src.d != bins.numpy()).sum()))
            for mode in SCREENS:
                add('screen', (grid, 'all', mode), screen(src, src, occ, mode), splits)
            for name, split in [('beam', idx % 2 == 0), ('firing', idx//32 % 2 == 0)]:
                a, b = s.nearest(projected, cls, split), s.nearest(projected, cls, ~split)
                for source, test in [(a, b), (b, a)]:
                    add('directions', (grid, name), routes(source, test), splits)
                    for mode in SCREENS:
                        add('screen', (grid, name, mode), screen(source, test, occ, mode),
                            splits if grid == 'full' else ('total',))
        if index == 0 or (index+1) % 60 == 0:
            print(index+1, stats, tables['screen'][('total','full','all','horizontal','all')], flush=True)
    checks = 0
    with (ref/'depth.csv').open() as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in ('split', 'mode', 'test', 'group'))
            if key not in tables['directions']:
                continue
            v = tables['directions'][key]
            require(v['n'] == int(row['n']) and v['nearest'] == int(row['closest']) and
                    v['own'] == int(row['own_or_closest']), 'Failed v206 replay')
            checks += 3
    require(checks == 9*3*2*5*3 and stats['frames'] == ref_info['totals']['anchors'],
            'Missing hold-out controls')
    headers = dict(directions=['split', 'grid', 'test', 'group'],
                   screen=['split', 'grid', 'test', 'mode', 'group'])
    paths = (Path(__file__), Path(ev.__file__), Path(ev.windows.__file__),
             Path(ev.windows.adapter['__file__']), ref/'depth.csv', ref/'summary.json')
    report = dict(train=ds.identity, geometry=stats, checks=checks,
                  sha256={p.name: reg.digest(p) for p in paths})
    save(out, tables, headers, report)
    print(stats, checks)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--ref', type=Path, default=Path('experiment_reports/v206_pairs'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    run(args.root.resolve(), args.ref, args.out)
