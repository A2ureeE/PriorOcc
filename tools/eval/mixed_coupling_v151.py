"""Map changes of v14.5 interventions to training-only v9.6 first-hit strata."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_coupling_v151 as check

ar, op = check.ar, check.op
b = ar.b
MODEL = 'Real_v96_both'
GROUPS = ('all', 'absent', 'single', 'mixed', 'paired')
DISTANCES = ('ray', 'rank', 'reverse', 'order')
OUT = Path('experiment_reports/v151_frozen')


def matched(mass, moved, count, labels, width):
    """Match within each frame, camera row and retained-depth count."""
    key = (np.arange(len(labels))//width)*(int(count.max())+1) + count
    def totals(mask, value):
        return np.bincount(key[mask], weights=value[mask], minlength=int(key.max())+1)
    mixed, single = labels > 1, labels == 1
    w, v = totals(mixed, mass), totals(single, mass)
    weight = np.minimum(w, v)
    hit = weight > 0
    def sum_at(mask, base):
        return float((weight[hit]*totals(mask, moved)[hit]/base[hit]).sum())
    return dict(matched_mass=float(weight.sum()), matched_mixed=sum_at(mixed, w),
                matched_single=sum_at(single, v))


def audit(captured, labels, paired, width=44):
    q, mass, pid, n, column, ncol = captured
    if labels.shape != (n,) or paired.shape != (n,) or (paired & (labels < 2)).any():
        raise ValueError('Support strata are misaligned')
    w = mass.double()
    projection = {mode: op.intervene(mode, *captured).double() for mode in check.MODES[1:]}
    clean = q.double()
    def total(x):
        return torch.zeros(n, 17, dtype=torch.float64).index_add_(0, pid, x*w[:, None])
    def per_ray(x, y):
        return torch.bincount(pid, weights=.5*w*(x-y).abs().sum(1), minlength=n).numpy()
    base = total(clean)
    raw = torch.bincount(pid, weights=w, minlength=n).numpy()
    count = torch.bincount(pid, minlength=n).numpy()
    row = dict(live=len(pid), rays=int((count > 0).sum()),
               clean_norm=float((clean.sum(1)-1.).abs().max()))
    moved = {}
    for mode, value in projection.items():
        if not torch.isfinite(value).all() or value.min() < 0.:
            raise ValueError('Invalid conditional distribution')
        row[mode+'_class_error'] = float((total(value)-base).abs().max())
        row[mode+'_norm'] = float((value.sum(1)-1.).abs().max())
        moved[mode] = per_ray(clean, value)
    row['max_class_error'] = max(row[m+'_class_error'] for m in projection)
    avg = .5*(projection['rank']+projection['reverse'])
    row['midpoint_gap'] = float((avg-projection['ray']).abs().max())
    moved['order'] = per_ray(projection['rank'], projection['reverse'])
    masks = dict(all=np.ones(n, bool), absent=labels == 0, single=labels == 1,
                 mixed=labels > 1, paired=paired)
    for name, take in masks.items():
        row[name+'_cells'] = int(take.sum())
        row[name+'_mass'] = float(raw[take].sum())
        for mode, values in moved.items():
            row[name+'_'+mode] = float(values[take].sum())
    row['partition_error'] = max(abs(row['all_'+k]-sum(row[g+'_'+k] for g in ('absent','single','mixed')))
                                 for k in ('mass', *DISTANCES))
    row.update(matched(raw, moved['order'], count, labels, width))
    return row


def combine(rows):
    def ratio(x, y):
        return x/y if y else None
    record = dict(frames=len(rows))
    for k in rows[0]:
        if k in ('scene', 'index', 'seed', 'token'):
            continue
        values = [row[k] for row in rows]
        record[k] = max(values) if k.endswith(('_norm', '_error', '_gap')) else sum(values)
    for name in GROUPS:
        m = record[name+'_mass']
        record[name+'_mass_share'] = ratio(m, record['all_mass'])
        for mode in DISTANCES:
            x = record[name+'_'+mode]
            record[name+'_'+mode+'_share'] = ratio(x, record['all_'+mode])
            record[name+'_'+mode+'_rate'] = ratio(x, m)
    for g in ('mixed', 'single'):
        record['matched_'+g+'_rate'] = ratio(record['matched_'+g], record['matched_mass'])
    return record


class BeforePooling(Exception):
    """Stop once the model has selected, clipped and classified every live sample."""


def capture(model, x, points):
    values = []
    def accept(*args):
        values.append(args)
        raise BeforePooling
    if getattr(model, 'live_transform', None) is not None:
        raise ValueError('A transform is already installed')
    model.live_transform = accept
    try:
        model.forward_frame(x, None, points)
    except BeforePooling:
        pass
    finally:
        model.live_transform = None
    if len(values) != 1:
        raise ValueError('Expected exactly one accepted support')
    return values[0]


def save(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(out, seeds):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    start = datetime.now(timezone.utc).isoformat()
    pack = b.input_cache(ar.BASE, mmap=True)
    ids, dev = b.scene_split(pack['scenes'], 5)
    scenes = sorted({pack['scenes'][i] for i in ids})
    if (len(ids) != 242 or len(scenes) != 6 or set(ids) & set(dev)
            or {'segs', 'teacher', 'layout', 'subcell_labels'} & set(pack)):
        raise ValueError('Expected only the six fold-5 training scenes')
    files = [Path(__file__), Path('tests/test_mixed_coupling_v151.py'), Path(check.__file__),
             Path(op.__file__), Path('tools/eval/audit_live_pairing.py'), Path(b.__file__),
             Path(b.pv7.__file__), Path(b.surface.__file__), Path('work_dirs/v96_geometry/run.json')]
    models = {}
    for seed in seeds:
        file = Path('work_dirs/v96_geometry')/f'{MODEL}_{seed}.pth'
        spec = Path('experiment_reports/v96_both')/f'{MODEL}_{seed}.json'
        files += [file, spec]
        b.verify_fold(file, 5)
        meta = json.loads(spec.read_text())
        if (meta['model'] != MODEL or meta['seed'] != seed or meta['fold'] != 5 or
                meta['sha256'] != ar.digest(file) or sorted(meta['train_scenes']) != scenes):
            raise ValueError('Wrong frozen feature student')
        model = b.RealV7BenchModel(MODEL, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True), strict=True)
        if model.requires_prior:
            raise ValueError('A teacher would be required')
        models[seed] = model.eval()
    rows, references = [], []
    for j, i in enumerate(ids):
        scene = pack['scenes'][i]
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != scene:
            raise ValueError('Mismatched training target')
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        features = pack['feats'][i]
        frozen = {s: capture(model, features, points) for s, model in models.items()}
        with np.load(path, allow_pickle=False) as target:
            y, pairs = b.surface.surface_targets(points, torch.from_numpy(target['semantics']),
                                                torch.from_numpy(target['mask_camera'].astype(bool)), b.GRID_CFG)
        labels = (y > 0).sum(1).flatten().numpy()
        paired = np.zeros(len(labels), dtype=bool)
        paired[pairs[:, 0].numpy()] = True
        references.append([i, path.parent.name, check.digest_tensor(features), ar.digest(path)])
        for s in seeds:
            values = audit(frozen[s], labels, paired)
            rows.append(dict(seed=s, scene=scene, index=i, token=path.parent.name, **values))
        if j % 24 == 0 or j == len(ids)-1:
            print(j+1, 'training frames', scene, rows[-1]['max_class_error'], flush=True)
    grouped = []
    for seed in (*seeds, 'all'):
        for scene in (*scenes, 'all'):
            subset = [r for r in rows if (seed == 'all' or r['seed'] == seed)
                      and (scene == 'all' or r['scene'] == scene)]
            grouped.append(dict(seed=seed, scene=scene, **combine(subset)))
    combined = grouped[-1]
    if (combined['mixed_cells'] != 82697*len(seeds) or combined['absent_cells'] != 278855*len(seeds)
            or combined['partition_error'] > 1.e-7):
        raise ValueError('Unexpected support partition')
    out.mkdir()
    save(out/'frames.csv', rows)
    save(out/'scenes.csv', grouped)
    meta = dict(started=start, ended=datetime.now(timezone.utc).isoformat(), argv=sys.argv, seeds=seeds,
                device='cpu', threads=torch.get_num_threads(), torch=torch.__version__, numpy=np.__version__,
                python=sys.version, combined=combined, inputs=references,
                sha256={str(f.resolve().relative_to(Path.cwd())): ar.digest(f) for f in files},
                outputs={name: ar.digest(out/name) for name in ('frames.csv', 'scenes.csv')})
    (out/'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print('Checked', len(rows), 'frame-model pairs,', combined['live'], 'accepted depths')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= {0, 1}:
        parser.error('Choose unique model seeds 0 or 1')
    run(args.out, args.seeds)
