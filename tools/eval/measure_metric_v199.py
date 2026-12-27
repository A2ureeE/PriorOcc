"""Independent supplement to coverage_v199. Replay full and bottom controls in the same loop."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import coverage_v199 as check, metric_v199 as metric

cov, reg, g = check.cov, check.reg, check.g
require = reg.require


def train(root):
    version = 'v1.0-mini'
    table = reg.windows.raw.read_index(root, version)
    ds = reg.windows.StudentWindows(root, version, 'train', table)
    return ds, reg.Raw(root, ds)


def run(root, reference, out):
    require(not out.exists(), 'Use a fresh output directory')
    reg.windows.worker_init(0)
    ds, raw = train(root)
    ref = json.loads((reference/'summary.json').read_text())
    require(ref['train'] == ds.identity and ref['geometry_sha256'] == reg.digest(Path(g.__file__)) and
            ref['runner_sha256'] == reg.digest(Path(check.__file__)), 'Mismatched v199 coverage data')
    moving = cov.Moving(raw)
    angles, inverse, frames = defaultdict(list), {}, []
    rays, classes, objects, distortion = (defaultdict(Counter) for _ in range(4))
    for i, t in enumerate(ds.indices):
        scene, token = ds.scenes[i], ds.tokens[i]
        r, (gt, visible) = raw.frame(token), ds.targets(i)
        cloud = reg.lidar(r)
        ids = np.flatnonzero(visible & (gt < 17))
        xyz, labels = cov.centres(ids), gt.ravel()[ids]
        owner, kinds = moving.owners(token, r['world'][6], ids, xyz, labels)
        context = ids, labels, owner, kinds
        rt, k = ds._s2e[t], r['K']
        field = cov.in_image(xyz, r['s2e'], cov.camera_grid(k, 'full'))
        proposed, w = metric.edges(k, rt, return_weights=True)
        check.exposure(angles, proposed, k)
        splits = (scene, ref['light'][scene], 'total')
        observations = {}
        for mode in (*g.MODES, 'metric'):
            if mode == 'metric':
                grid = proposed
            else:
                grid = g.edges(k, rt, mode)
            error, retained = np.sum([metric.squared_error(z, h) for z, h in zip(grid, w)], axis=0)
            check.aggregate_row(distortion, dict(error=float(error), mass=float(retained)),
                                [(s, mode) for s in splits])
            if mode not in ('full', 'bottom', 'metric'):
                continue
            if mode == 'metric':
                spec = g.ray_inputs(k, rt, grid)
                if scene not in inverse:
                    inverse[scene] = check.inverse_error(r, grid, spec, False)
            else:
                _, spec = check.geometry(ds, t, r, mode)
            projection = cov.in_image(xyz, r['s2e'], cov.camera_grid(k, 'bottom')) if mode == 'bottom' else field
            observations[mode] = check.measure(r, cloud, torch.from_numpy(gt), torch.from_numpy(visible),
                                               grid, spec, context, projection)
        masks = {name: np.isin(labels, group) for name, group in cov.GROUPS.items()}
        for mode, (ray, groups, targets, mask) in observations.items():
            check.aggregate_row(rays, ray, [(s, mode) for s in splits])
            frame = dict(scene=scene, light=ref['light'][scene], token=token, mode=mode, **ray)
            for name, row in groups.items():
                for baseline in ('full', 'bottom'):
                    ref_hit = observations[baseline][3]
                    row['gained_'+baseline] = int((masks[name] & mask & ~ref_hit).sum())
                    row['lost_'+baseline] = int((masks[name] & ~mask & ref_hit).sum())
                check.aggregate_row(classes, row, [(s, mode, name) for s in splits])
                if name in ('pedestrian', 'dyn8', 'manmade', 'road'):
                    frame[name] = row['first_covered']
            for name, target in targets.items():
                row = cov.movement(target, observations['full'][2][name])
                bottom = cov.movement(target, observations['bottom'][2][name])
                row.update(gained_bottom=bottom['gained'], lost_bottom=bottom['lost'])
                check.aggregate_row(objects, row, [(s, mode, name) for s in splits])
                if name in ('pedestrian', 'dyn8'):
                    frame['moving_'+name] = row['first_covered']
            if mode == 'metric':
                frames.append(frame)
        if i % 60 == 0:
            print(i+1, classes['total', 'metric', 'pedestrian']['first_covered'], flush=True)

    copied = Counter()
    tables = dict(rays=rays, classes=classes, moving=objects)
    for name, table in tables.items():
        with (reference/(name+'.csv')).open() as file:
            for row in csv.DictReader(file):
                if row['mode'] not in ('full', 'bottom'):
                    continue
                key = (row.pop('split'), row.pop('mode'))
                if 'group' in row:
                    key += (row.pop('group'),)
                require({k: int(v) for k, v in row.items()} == dict(table[key]), 'Different control counts')
                copied[name] += len(row)
    require(all(copied[k] > 0 for k in tables), 'Missing control data')
    out.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        records = [dict(split=k[0], mode=k[1], **(dict(group=k[2]) if len(k) == 3 else {}), **v)
                   for k, v in sorted(table.items()) if k[1] == 'metric']
        cov.write_rows(out/(name+'.csv'), records)
    cov.write_rows(out/'frames.csv', frames)
    cov.write_rows(out/'displacement.csv',
                   [dict(split=s, mode=tag, weighted_squared_displacement=row['error'],
                         weight_kept=row['mass']/distortion[s, 'full']['mass'],
                         fraction_of_full=row['error']/distortion[s, 'full']['error'])
                    for (s, tag), row in sorted(distortion.items())])
    report = dict(train=ds.identity, modes=['metric'], baseline_fields_repeated=copied,
                  metric_sha256=reg.digest(Path(metric.__file__)), runner_sha256=reg.digest(Path(__file__)),
                  baseline_sha256=reg.digest(reference/'summary.json'), inverse=inverse,
                  angles={k: reg.stats(v) for k, v in angles.items()})
    (out/'summary.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
    print(classes['total', 'metric', 'pedestrian'], objects['total', 'metric', 'pedestrian'])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=Path('experiment_reports/v199_coverage'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.reference, args.out)
