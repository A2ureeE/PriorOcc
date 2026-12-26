"""Measure latent depth/class assignments on jointly retained held-out pairs."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import score_flat_v153 as score
from tools.eval import direction_v151 as direction

b, m, probe, fit = score.b, score.m, score.probe, score.fit


def match(pixel, depth, pairs, n, bins):
    lookup = torch.full((n, bins), -1, dtype=torch.long)
    lookup[pixel, depth] = torch.arange(len(pixel))
    if int((lookup >= 0).sum()) != len(pixel):
        raise ValueError('Duplicate retained depth')
    p, da, db = pairs[:, :3].unbind(1)
    a, b_ = lookup[p, da], lookup[p, db]
    return a, b_, (a >= 0) & (b_ >= 0)


def compare(raw, pairs, n, bins):
    """Exclude any pair missing a depth in any model, without comparing scores."""
    matches = {name: match(pixel, depth, pairs, n, bins)
               for name, (_, pixel, mass, depth) in raw.items()}
    common = torch.stack([x[2] for x in matches.values()]).all(0)
    p, da, db, ca, cb = pairs[common].unbind(1)
    if (da == db).any() or (ca == cb).any():
        raise ValueError('Not an inter-depth and inter-class pair')
    out = {}
    for name, (probs, _, mass, _) in raw.items():
        a, b_, valid = matches[name]
        a, b_ = a[common], b_[common]
        q, ray = probs['clean'].double(), probs['ray'].double()
        if not torch.equal(ray[a], ray[b_]):
            raise ValueError('Shared marginal does not tie on a retained pair')
        diff = .5*((q[a, ca]-q[a, cb])+(q[b_, cb]-q[b_, ca]))
        moved = .5*((q-ray).abs().sum(1)*mass.double()).sum()
        out[name] = dict(pairs=len(pairs), eligible=int(valid.sum()), common=len(p),
                         win=int((diff > 1.e-6).sum()), tie=int((diff.abs() <= 1.e-6).sum()),
                         margin_sum=float(diff.sum()), retained=float(mass.double().sum()),
                         moved=float(moved))
    return out


def pool(rows):
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ('model', 'index', 'scene', 'seed')}
    for k in ('win', 'tie', 'margin_sum'):
        total[k+'_avg'] = total[k]/total['common'] if total['common'] else None
    total['moved_fraction'] = total['moved']/total['retained'] if total['retained'] else None
    return total


@torch.inference_mode()
def run(folders, out):
    start = fit.now()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    d = m.load_data()
    models, files, test = {}, [], None
    for root in folders:
        protocol = score.load_json(root/'student.json')['protocol']
        recipe = protocol['original']
        ref = Path(protocol['reference'])
        original = score.load_json(ref/'student.json')['protocol']
        fit.verify.changes(original, recipe)
        seed = recipe['seed']
        if (test is not None and test != recipe['test_scenes']) or (seed, 'flat') in models:
            raise ValueError('Need paired models with different seeds and identical holdouts')
        test = recipe['test_scenes']
        if (recipe['hashes'][str(probe.CACHE)] != probe.digest(probe.CACHE)
                or set(test) & set(recipe['train_scenes'])
                or fit.s.training_ids(d, recipe['fold'])[0] != recipe['train']):
            raise ValueError('Unexpected held-out feature or training support')
        for name, path, meta in [('joint', ref, original), ('flat', root, protocol)]:
            models[seed, name] = score.read_student(d, path, meta)
            files.extend((path/'student.json', path/'student.pth'))
    rows = []
    for i in d.ids:
        scene = d.pack['scenes'][i]
        if scene not in test:
            continue
        x = d.pack['feats'][i]
        pts = b.make_frustum_ego(d.pack['s2e'][i], d.pack['K'][i], 'cpu')
        # Capture before the averaging hook, including for the flat-trained model.
        raw = {key: direction.trial(model, x, pts) for key, model in models.items()}
        _, pairs = b.surface.surface_targets(pts, d.strata.labels[i], d.strata.masks[i], b.GRID_CFG)
        per_model = compare(raw, pairs, len(x)*b.FH*b.FW, b.D_BINS)
        for (seed, name), stats in per_model.items():
            rows.append(dict(seed=seed, model=name, index=i, scene=scene, **stats))
        del raw
        fit.max_memory()
    records = []
    for (seed, name) in sorted(models):
        for scene in ['all', *test]:
            group = [r for r in rows if r['seed'] == seed and r['model'] == name and
                     (scene == 'all' or r['scene'] == scene)]
            records.append(dict(seed=seed, model=name, scene=scene, frames=len(group), **pool(group)))
    out.mkdir(parents=True)
    probe.write_csv(out/'frames.csv', rows)
    probe.write_csv(out/'summary.csv', records)
    files.extend([Path(__file__), Path(direction.__file__), Path(direction.mixed.__file__),
                  Path(direction.check.__file__), Path(score.__file__), Path(b.surface.__file__)])
    probe.write_json(out/'manifest.json', dict(argv=sys.argv, started=start, ended=fit.now(),
                     cpu_threads=torch.get_num_threads(), max_rss_bytes=fit.max_memory(),
                     labels={str(i): probe.digest(d.pack['gt_paths'][i]) for i in d.ids
                             if d.pack['scenes'][i] in test},
                     sha256={str(p): probe.digest(p) for p in files},
                     outputs={p.name: probe.digest(p) for p in sorted(out.iterdir())}))
    for row in records:
        if row['scene'] == 'all':
            print(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fits', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    run(args.fits, args.out)
