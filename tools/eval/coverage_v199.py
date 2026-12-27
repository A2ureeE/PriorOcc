"""Use only the six training scenes to measure fixed-budget, full-FOV vertical grids."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import coverage_v197 as cov, grid_v199 as g

reg, surface = cov.reg, cov.surface
EXPERIMENT = (*g.MODES, 'angular_torso', 'angular_band')
require = reg.require


def geometry(ds, t, raw, mode):
    angular = mode.startswith('angular_')
    name = mode.removeprefix('angular_')
    s2e, k = ds._s2e[t], raw['K']
    bounds = g.edges(k, s2e, name)
    if name in g.BASELINES:
        # Preserve the exact v197 coordinate rounding on all reference arms.
        scaled = ds._k[t].copy()
        if name != 'full':
            scaled[:, 1, :] *= 396/256
            scaled[:, 1, 2] += .5*(396/256-1)-(70 if name == 'center' else 140)
        p = reg.windows.adapter['frustum'](torch.from_numpy(s2e)[None],
                                         torch.from_numpy(scaled)[None], 'cpu')
        corner = p[:, :, :1, :1]
        dx = (p[:, :, :1, 1:2]-corner)*.25
        dy = (p[:, :, 1:2, :1]-corner)*.25
        return bounds, (p, dx, -dy, dy)
    return bounds, g.ray_inputs(k, s2e, bounds, angular)


def hits(spec, gt, visible):
    """Trace four true quadrant centres. Do not extrapolate from an adjacent row."""
    p, dx, low, high = spec
    first_d, main = surface.first_hit(p, gt, visible, cov.GRID)
    distances, categories, voxels = [], [], []
    for delta in g.offsets(dx, low, high):
        points = p+delta
        d, c = surface.first_hit(points, gt, visible, cov.GRID)
        active = (c >= 0).nonzero().flatten()
        cam, row, col = active//704, active//44 % 16, active % 44
        xyz = points[cam, d[active], row, col]
        ijk = torch.floor((xyz-xyz.new_tensor(cov.ORIGIN))/.4).long()
        ids = (ijk[:, 0]*200+ijk[:, 1])*16+ijk[:, 2]
        require(torch.equal(gt.flatten()[ids].long(), c[active]) and visible.flatten()[ids].all(),
                'Inconsistent first-hit reconstruction')
        distances.append(d)
        categories.append(c)
        voxels.append(ids)
    depth, label = torch.stack(distances), torch.stack(categories)
    return (depth.numpy(), label.numpy(), surface.hit_pairs(depth, label).numpy(),
            torch.cat(voxels).numpy(), main.numpy())


def inverse_error(raw, bounds, spec, angular):
    """Reproject centre and quadrant samples at both depth endpoints on all six cameras."""
    p, dx, low, high = spec
    worst = Counter()
    for i, delta in enumerate((0, *g.offsets(dx, low, high))):
        points = p[:, [0, -1]]
        if i:
            points = points + delta[:, [0, -1]]
        px = (.5, .25, .25, .75, .75)[i]
        py = (.5, .25, .75, .25, .75)[i]
        ypos = g.vertical_samples(raw['K'], bounds, angular)[int(py*4)-1]
        for j, camera in enumerate(points.numpy()):
            k, R = raw['K'][j], raw['s2e'][j]
            xyz = reg.transform(np.linalg.inv(R), camera.reshape(-1, 3)).reshape(2, 16, 44, 3)
            x, y, z = np.moveaxis(xyz @ k.T, -1, 0)
            native_x, native_y = x/z+.5, y/z+.5
            if angular:
                angle = lambda v: np.arctan((v-.5-k[1, 2])/k[1, 1])
                actual = g.row_coordinates(angle(bounds[j]), angle(native_y))
            else:
                actual = g.row_coordinates(bounds[j], native_y)
            errors = dict(x_px=np.abs(native_x-(np.arange(44)+px)*1600/44).max(),
                          y_px=np.abs(native_y-ypos[j, :, None]).max(),
                          row_number=np.abs(actual-(np.arange(16)+py)[:, None]).max(),
                          camera_z_m=np.abs(z-np.array([1.25, 44.75])[:, None, None]).max())
            for key, error in errors.items():
                worst[key] = max(worst[key], float(error))
    require(worst['row_number'] < 1.e-3 and worst['camera_z_m'] < 1.e-3, 'Failed inverse projection')
    return worst


def measure(raw, cloud, gt, visible, grid, spec, obs, projected):
    ids, labels, owner, boxes = obs
    d, c, pairs, targets, centre = hits(spec, gt, visible)
    z = g.depths(cloud, raw['s2e'], raw['K'], grid).ravel()
    valid = c >= 0
    lidar = z > 0
    compatible = valid & lidar & (np.abs(d-reg.bins(z)) <= 1)
    rays = dict(rays=centre.size, first_valid=int((centre >= 0).sum()), valid_cells=int(valid.any(0).sum()),
                lidar=int(lidar.sum()), has_both=int((valid.any(0) & lidar).sum()),
                no_anchor=int((~valid.any(0) & ~lidar).sum()), pair_count=len(pairs),
                compatible=int(compatible.any(0).sum()), valid_quadrants=int(valid.sum()))
    supported = np.unique(targets)
    hit_mask = np.isin(ids, supported)
    by_class, by_object = {}, {}
    for name, group in cov.GROUPS.items():
        chosen = np.isin(labels, group)
        q = np.isin(c, group)
        unique = int((hit_mask & chosen).sum())
        by_class[name] = dict(visible=int(chosen.sum()), in_frame=int((chosen & projected).sum()),
                         first_covered=unique, main_hits=int(np.isin(centre, group).sum()),
                         quadrant_hits=int(q.sum()), effective_cells=int(q.any(0).sum()),
                         compatible_cells=int((q & compatible).any(0).sum()),
                         pairs=int(np.isin(pairs[:, 3:], group).any(1).sum()),
                         repeated_quadrants=int(q.sum())-unique)
        if name in ('dyn8', 'pedestrian', 'cycle', 'car', 'bus_truck'):
            by_object[name] = dict(boxes=int(np.isin(boxes, group).sum()),
                                  visible=cov.objects(owner, ids, boxes, group),
                                  in_frame=cov.objects(owner, ids[projected], boxes, group),
                                  first_covered=cov.objects(owner, supported, boxes, group))
    require(by_class['all']['first_covered'] == len(supported) and
            by_class['all']['effective_cells'] == rays['valid_cells'], 'Inconsistent hit coverage')
    return rays, by_class, by_object, hit_mask


def exposure(stats, grid, k):
    """Record native pixel heights and angular widths along each camera's central column."""
    angles = np.rad2deg(np.arctan((grid-.5-k[:, 1, 2, None])/k[:, 1, 1, None]))
    for key, array in [('row_px', np.diff(grid)), ('row_deg', np.diff(angles)),
                       ('total_deg', angles[:, -1]-angles[:, 0])]:
        values = stats[key]
        values.extend(array.ravel().tolist())



def aggregate_row(table, row, keys):
    for split in keys:
        table[split].update(row)


def check_v197(folder, tables):
    comparisons = Counter()
    mismatches = []
    for name, (table, groups) in tables.items():
        with (folder/(name+'.csv')).open() as f:
            for row in csv.DictReader(f):
                key = (row.pop('scene'), row.pop('mode'))
                if groups:
                    key += (row.pop('group'),)
                for field, expected in row.items():
                    comparisons[name] += 1
                    actual = table[key][field]
                    if int(expected) != actual:
                        mismatches.append((name, key, field, int(expected), int(actual)))
    require(not mismatches, 'Disagrees with v197: '+str(mismatches[:3]))
    return comparisons


def run(root, out, baseline):
    require(not out.exists(), 'Use a new output directory')
    reg.windows.worker_init(0)
    version = 'v1.0-mini'
    table = reg.windows.raw.read_index(root, version)
    ds = reg.windows.StudentWindows(root, version, 'train', table)
    del table
    source = json.loads((baseline/'summary.json').read_text())
    require(source['train'] == ds.identity and source['sha256'] == reg.digest(Path(cov.__file__))
            and source['registration_sha256'] == reg.digest(Path(reg.__file__))
            and source['targets_sha256'] == reg.digest(Path(surface.__file__)), 'Mismatched v197 data or math')
    raw = reg.Raw(root, ds)
    require(source['annotation_sha256'] == reg.digest(raw.meta/'sample_annotation.json'),
            'Annotation file changed')
    moving = cov.Moving(raw)
    scenes = {v['name']: v for v in reg.by_id(raw.meta/'scene.json').values() if v['name'] in ds.ordered_scenes}
    light = {key: ('night' if 'night' in info['description'].lower() else 'day') for key, info in scenes.items()}
    logs = {key: len({row['log_token'] for scene, row in scenes.items() if light[scene] == key})
            for key in set(light.values())}
    rays, classes, objects = (defaultdict(Counter) for _ in range(3))
    frames, exposure_stats, checked = [], defaultdict(lambda: defaultdict(list)), {}
    for i, t in enumerate(ds.indices):
        token, scene = ds.tokens[i], ds.scenes[i]
        r, (gt, visible) = raw.frame(token), ds.targets(i)
        cloud = reg.lidar(r)
        ids = np.flatnonzero(visible & (gt < 17))
        xyz, labels = cov.centres(ids), gt.ravel()[ids]
        owner, kinds = moving.owners(token, r['world'][6], ids, xyz, labels)
        context = ids, labels, owner, kinds
        projected = {mode: cov.in_image(xyz, r['s2e'], cov.camera_grid(r['K'], mode)) for mode in g.BASELINES}
        masks = {name: np.isin(labels, target) for name, target in cov.GROUPS.items()}
        observations = {}
        for mode in EXPERIMENT:
            grid, spec = geometry(ds, t, r, mode)
            exposure(exposure_stats[mode], grid, r['K'])
            if (scene, mode) not in checked:
                checked[scene, mode] = inverse_error(r, grid, spec, mode.startswith('angular_'))
            observations[mode] = measure(r, cloud, torch.from_numpy(gt), torch.from_numpy(visible),
                                          grid, spec, context, projected.get(mode, projected['full']))
        splits = (scene, light[scene], 'total')
        for mode, (ray, groups, targets, mask) in observations.items():
            aggregate_row(rays, ray, [(s, mode) for s in splits])
            frame = dict(scene=scene, light=light[scene], token=token, mode=mode, **ray)
            for name, row in groups.items():
                for ref in ('full', 'bottom'):
                    reference = observations[ref][3]
                    row['gained_'+ref] = int((masks[name] & mask & ~reference).sum())
                    row['lost_'+ref] = int((masks[name] & ~mask & reference).sum())
                aggregate_row(classes, row, [(s, mode, name) for s in splits])
                if name in ('pedestrian', 'dyn8', 'manmade', 'road'):
                    frame[name] = row['first_covered']
            for name, target in targets.items():
                entry = cov.movement(target, observations['full'][2][name])
                bottom = cov.movement(target, observations['bottom'][2][name])
                entry.update(gained_bottom=bottom['gained'], lost_bottom=bottom['lost'])
                aggregate_row(objects, entry, [(s, mode, name) for s in splits])
                if name in ('pedestrian', 'dyn8'):
                    frame['moving_'+name] = entry['first_covered']
            frames.append(frame)
        if i % 30 == 0:
            print(i+1, scene, {mode: classes['total', mode, 'pedestrian']['first_covered']
                               for mode in EXPERIMENT}, flush=True)

    reference = check_v197(baseline, {'classes': (classes, True), 'moving': (objects, True)})
    require(dict(source['totals']) == {k: dict(rays['total', k]) for k in g.BASELINES},
            'Different original ray totals')

    def as_rows(table):
        return [dict(split=k[0], mode=k[1], **(dict(group=k[2]) if len(k) == 3 else {}), **v)
                for k, v in sorted(table.items())]

    for (split, mode, name), row in classes.items():
        for ref in ('full', 'bottom'):
            origin = classes[split, ref, name]
            require(row['first_covered']-origin['first_covered'] == row['gained_'+ref]-row['lost_'+ref],
                    'Unpaired voxel coverage')
    report = dict(train=ds.identity, anchors=len(ds), light=light, distinct_logs=logs, modes=EXPERIMENT,
                  baseline_fields_repeated=reference, baseline_sha256=reg.digest(baseline/'summary.json'),
                  geometry_sha256=reg.digest(Path(g.__file__)), runner_sha256=reg.digest(Path(__file__)),
                  inverse_worst={k: max(row[k] for row in checked.values())
                                 for k in next(iter(checked.values()))}, inverse_scene_modes=len(checked),
                  angles={name: {key: reg.stats(rows) for key, rows in table.items()}
                          for name, table in exposure_stats.items()})
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (('rays', rays), ('classes', classes), ('moving', objects)):
        cov.write_rows(out/(name+'.csv'), as_rows(data))
    cov.write_rows(out/'frames.csv', frames)
    (out/'summary.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')
    for mode in EXPERIMENT:
        print(mode, [classes['total', mode, k]['first_covered']
                     for k in ('all', 'dyn8', 'pedestrian', 'manmade', 'road')],
              [objects['total', mode, k]['first_covered'] for k in ('dyn8', 'pedestrian')], flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, default=Path('experiment_reports/v197_coverage'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.out, args.baseline)
