"""Train-only test of v221 role assignment on v211 rays. No training."""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import json
import resource
import sys

import numpy as np
import torch

from tools.eval import archive_v211 as cache, donor_v224 as d, rays_v224 as rays
from tools.eval import ground_v190 as ground, score_v190 as sites, inspect_v210 as audit
from tools.eval import temporal_grid_v203 as tracks, registration_v197 as reg
from tools.eval import summary_v208 as writer


def triples(events, members, departed, gt, preds, groups, x):
    for key, (floor, body) in events:
        j, _, _, _, track, origin, kind, _ = key
        if kind != 'departed' or origin != 'source' or track not in members:
            continue
        status, pos, neg = members[track]
        if status != 'moving' or not len(pos) or not len(neg):
            continue
        p, r = departed[track]
        sub = sites.selection(groups[j])
        q = np.flatnonzero(x['visible'][sub] & x['support'][sub])+sub.start
        gap = x['projected'][q]-floor
        if not np.array_equal(x['ground'][q], floor) or (gap < 1).any():
            raise ValueError('Wrong vertical alignment')
        for mode, pred in preds.items():
            entry = (pred[pos] == 4).sum()
            lower, clear = pred[p] == gt[p], pred[r] == 17
            joint = lower & clear
            counts = {}
            for h in (1, 2, 3):
                use = gap == h if h < 3 else gap >= 3
                counts['gap'+str(h)] = int(use.sum())
                counts['joint'+str(h)] = int(joint[use].sum())
            yield dict(track=track, donor=mode, columns=len(p), entered=len(pos), vacated=len(neg),
                       entry=entry, lower=lower.sum(), clear=clear.sum(), joint=joint.sum(),
                       triple=entry/len(pos)*joint.mean(), **counts)


def summarize(rows):
    for (scene, step, donor, control, group), rec in sorted(rows.items()):
        n = rec['n']
        yield dict(scene=scene, step=step, donor=donor, control=control, group=group, n=int(n),
                   margin=(rec['foreground']-rec['background'])/n,
                   weighted=rec['weighted_margin']/rec['min_mass'],
                   **{k: v/n for k, v in rec.items() if k != 'n'})


@torch.inference_mode()
def run(opt):
    if torch.cuda.is_available() or opt.out.exists():
        raise ValueError('CPU and fresh directory required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    modules = (d, rays, rays.role, rays.space, ground, sites, audit, audit.fit, tracks, reg, writer, cache)
    source = {Path(m.__file__).name: writer.digest(m.__file__) for m in modules}
    pack, ids, anchors, e, files = ground.load('train')
    data = SimpleNamespace(pack=pack, ids=ids, strata=e, anchors=anchors)
    root = Path('experiment_reports/v190')
    folder = Path('work_dirs/v190_sites')
    groups, x = sites.sites(root, folder, 'train')
    scenes = sorted({pack['scenes'][i] for i in ids})
    events = audit.prior.scheduled(data, scenes, groups, x)
    tokens = {i: files[i].parent.name for i in ids}
    raw = reg.Raw(files[ids[0]].parents[3], SimpleNamespace(infos=[dict(token=t) for t in tokens.values()]))
    actor = tracks.Tracks(raw)
    table, fpn = cache.load('train')
    loc = {token: j for j, token in enumerate(table['tokens'])}
    with np.load(cache.ref.ar.BACKBONE, allow_pickle=False) as z:
        w, b = torch.from_numpy(z['depth_w']), torch.from_numpy(z['depth_b'])
    xyz = d.centres(np.arange(d.SIZE))
    @lru_cache(8)
    def geometry(t):
        token = tokens[t]
        frame = raw.frame(token)
        world = frame['world'][-1]
        if not np.allclose(world, e.pose[t], rtol=0., atol=.001):
            raise ValueError('Reference time mismatch')
        return d.geometry(world, actor.boxes[token])
    @lru_cache(2)
    def rays_at(t):
        j = loc[tokens[t]]
        if table['scenes'][j] != pack['scenes'][t]:
            raise ValueError('Wrong camera')
        return rays.build(table['K'][j], table['lidar'][j], fpn[j], w, b)
    def visible(t):
        return d.visible(e.labels[t].numpy(), e.masks[t].numpy())
    rows, joint, checks = defaultdict(lambda: defaultdict(float)), [], []
    order = sorted(anchors)
    if opt.smoke:
        order = [next(i for i in order if pack['scenes'][i] == s) for s in scenes]
    for n, i in enumerate(order):
        scene = pack['scenes'][i]
        for step in (1, 2):
            t, u = i+step, i+step*2
            if any(raw.samples[tokens[v]]['next'] != tokens[v+1] for v in range(i, u)):
                raise ValueError('Not symmetric frames')
            fields = d.proposals(geometry(t), geometry(i), visible(i), geometry(u), visible(u), xyz)
            path = rays_at(t)
            mass, plans, proof = rays.allocate(path, fields)
            # Only now use the recipient visibility and labels.
            gt, selected, areas = audit.fit.targets(data, i, step)
            picks = selected.numpy()
            batch = events.get((i, step), ())
            masks, members, departed = audit.strata(gt, picks, areas, batch)
            def dense(mask):
                a = np.zeros(d.SIZE, bool)
                a[picks] = mask
                return a
            pair = rays.labels(e.labels[t].numpy().ravel(), e.masks[t].numpy().ravel(), path.slot,
                               dense(masks['car_low_known'] | masks['car_low_other']),
                               dense(masks['car_low_known']), dense(masks['entered']))
            for record in rays.score(mass, plans, pair):
                key = tuple(record.pop(a) for a in ('donor', 'control', 'group'))
                for name in (scene, 'all'):
                    total = rows[(name, step, *key)]
                    for k, v in record.items():
                        total[k] += float(v)
            preds = {k: v[picks] for k, v in fields.items()}
            for item in triples(batch, members, departed, gt, preds, groups, x):
                joint.append(dict(scene=scene, step=step, anchor=i, **item))
            checks.append(dict(anchor=i, step=step, target=tokens[t], n=len(pair[0]), **proof))
        if n%20 == 0:
            print(n+1, scene, len(joint), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    if not opt.smoke:
        for step, expected in [(1, (55, 320, 2881, 31972, 8530)), (2, (53, 320, 3107, 34333, 8757))]:
            chosen = [r for r in joint if r['step'] == step and r['donor'] == 'ego']
            sizes = (len({r['track'] for r in chosen}), len(chosen),
                     *(sum(r[k] for r in chosen) for k in ('columns', 'entered', 'vacated')))
            if sizes != expected:
                raise ValueError(('Wrong v210 support', sizes))
    opt.out.mkdir(parents=True)
    writer.write(opt.out/'rays.csv.gz', list(summarize(rows)))
    if joint:
        writer.write(opt.out/'tracks.csv.gz', joint)
    info = dict(code=writer.digest(__file__), inputs=source, smoke=opt.smoke,
                camera=writer.digest(cache.REPORT), sites=writer.digest(folder/'train/sites.npz'),
                records=checks, outputs={f.name: writer.digest(f) for f in sorted(opt.out.iterdir())})
    with (opt.out/'checks.json').open('x') as f:
        json.dump(info, f, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v224'))
    cli.add_argument('--smoke', action='store_true')
    run(cli.parse_args())
