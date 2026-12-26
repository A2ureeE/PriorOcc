"""Compare the two order directions against training-only projected first hits."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import mixed_coupling_v151 as mixed

check, b, ar, op = mixed.check, mixed.b, mixed.ar, mixed.op
OUT = Path('experiment_reports/v151_direction')


def credit(pred, pid, mass, depth, hits, pairs, bins):
    """A pixel carries unit total weight divided over its visible quadrants."""
    d, y = hits
    n = y.size(1)
    lookup = torch.full((n, bins), -1, dtype=torch.long)
    lookup[pid, depth] = torch.arange(len(pid))
    if (lookup >= 0).sum() != len(pid):
        raise ValueError('Duplicate depth on one ray')
    live = y >= 0
    first = y.max(0).values
    multi = live.any(0) & (first != y.masked_fill(~live, 17).min(0).values)
    single = live.any(0) & ~multi
    q, pix = torch.where(live)
    match = lookup[pix, d[q, pix]]
    admit = match >= 0
    take = match[admit]
    cls, pix = y[q[admit], pix[admit]], pix[admit]
    weights = 1./live.sum(0)[pix].double()
    evidence = weights*mass[take].double()
    out = {}
    for name, mask in [('single', single), ('mixed', multi)]:
        selected = mask[pix]
        out[name+'_cells'] = int(mask.sum())
        out[name+'_admitted'] = float(weights[selected].sum())
        out[name+'_exposure'] = float(evidence[selected].sum())
        for policy, probabilities in pred.items():
            value = evidence*probabilities[take, cls].double()
            out[name+'_'+policy] = float(value[selected].sum())
    ray, da, db, ca, cb = pairs.unbind(1)
    a, b_ = lookup[ray, da], lookup[ray, db]
    both = (a >= 0) & (b_ >= 0)
    a, b_, ca, cb = [item[both] for item in (a, b_, ca, cb)]
    out.update(pairs=len(pairs), live_pairs=int(both.sum()))
    for policy, probabilities in pred.items():
        pa, pb = probabilities[a].double(), probabilities[b_].double()
        j = torch.arange(len(a))
        margin = .5*((pa[j, ca]-pa[j, cb])+(pb[j, cb]-pb[j, ca]))
        out[policy+'_margin'] = float(margin.sum())
        out[policy+'_positive'] = int((margin > 1.e-6).sum())
        out[policy+'_tie'] = int((margin.abs() <= 1.e-6).sum())
    return out


def pool(rows):
    total = {k: sum(r[k] for r in rows) for k in rows[0] if k not in ('scene', 'index', 'seed')}
    def ratio(x, d):
        return x/d if d else None
    for name in ('single', 'mixed'):
        count = total[name+'_cells']
        delta = total[name+'_rank']-total[name+'_reverse']
        total[name+'_delta'] = delta
        total[name+'_delta_per_cell'] = ratio(delta, count)
        total[name+'_delta_per_exposure'] = ratio(delta, total[name+'_exposure'])
        total[name+'_coverage'] = ratio(total[name+'_admitted'], count)
        for policy in check.MODES:
            total[name+'_'+policy+'_per_cell'] = ratio(total[name+'_'+policy], count)
    for policy in check.MODES:
        for metric in ('margin', 'positive', 'tie'):
            key = policy+'_'+metric
            total[key+'_rate'] = ratio(total[key], total['live_pairs'])
    return total


def trial(model, x, pts):
    """Read depth once from the actual lift and independently verify the support."""
    original = model.lifter.forward_marginal
    dp = []
    def observe(*args, **kwargs):
        output = original(*args, **kwargs)
        dp.append(output[0])
        return output
    with patch.object(model.lifter, 'forward_marginal', observe):
        live = mixed.capture(model, x, pts)
    if len(dp) != 1:
        raise ValueError('Missing depth output')
    q, mass, pid, _, column, _ = live
    weight, identity, col, depth = check.selected(pts, dp[0], b.GRID_CFG)
    if not all(torch.equal(x, y) for x, y in ((mass, weight), (pid, identity), (column, col))):
        raise ValueError('Inconsistent depth index')
    pred = {mode: op.intervene(mode, *live) for mode in check.MODES[1:]}
    pred['clean'] = q
    return pred, pid, mass, depth


@torch.inference_mode()
def run(prior, out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    start = datetime.now(timezone.utc).isoformat()
    prior_meta = json.loads((prior/'summary.json').read_text())
    if prior_meta['seeds'] != [0, 1]:
        raise ValueError('Expected both spatial checkpoints')
    pack = b.input_cache(ar.BASE, mmap=True)
    ids, dev = b.scene_split(pack['scenes'], 5)
    if (set(ids) & set(dev) or len(ids) != 242 or
            [i for i, *_ in prior_meta['inputs']] != list(ids)):
        raise ValueError('Unexpected train partition')
    models = {}
    for seed in prior_meta['seeds']:
        file = Path('work_dirs/v96_geometry')/f'{mixed.MODEL}_{seed}.pth'
        if ar.digest(file) != prior_meta['sha256'][str(file)]:
            raise ValueError('Wrong frozen weights')
        model = b.RealV7BenchModel(mixed.MODEL, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(file, map_location='cpu', weights_only=True), strict=True)
        models[seed] = model.eval()
    rows = []
    for j, (i, token, features_hash, target_hash) in enumerate(prior_meta['inputs']):
        x = pack['feats'][i]
        path = Path(pack['gt_paths'][i])
        if (check.digest_tensor(x) != features_hash or path.parent.name != token or
                path.parent.parent.name != pack['scenes'][i] or ar.digest(path) != target_hash):
            raise ValueError('Changed input')
        pts = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        raw = {s: trial(model, x, pts) for s, model in models.items()}
        with np.load(path, allow_pickle=False) as gt:
            _, pairs, hits = b.surface.surface_targets(pts, torch.from_numpy(gt['semantics']),
                torch.from_numpy(gt['mask_camera'].astype(bool)), b.GRID_CFG, return_hits=True)
        for seed, output in raw.items():
            values = credit(*output, hits, pairs, b.D_BINS)
            rows.append(dict(seed=seed, scene=pack['scenes'][i], index=i, **values))
        if j % 32 == 0:
            print(j+1, 'training frames', flush=True)
    scenes = sorted({r['scene'] for r in rows})
    grouped = []
    for seed in (0, 1, 'all'):
        for scene in (*scenes, 'all'):
            subset = [r for r in rows if (seed == 'all' or seed == r['seed'])
                      and (scene == 'all' or scene == r['scene'])]
            grouped.append(dict(seed=seed, scene=scene, **pool(subset)))
    combined = grouped[-1]
    if (combined['mixed_cells'] != prior_meta['combined']['mixed_cells'] or
            combined['single_cells'] != prior_meta['combined']['single_cells'] or
            combined['ray_tie'] != combined['live_pairs']):
        raise ValueError('Incorrect pair or reference support')
    out.mkdir()
    mixed.save(out/'frames.csv', rows)
    mixed.save(out/'scenes.csv', grouped)
    files = [Path(__file__), Path('tests/test_direction_v151.py'), Path(mixed.__file__),
             Path(check.__file__), Path(op.__file__), Path(b.__file__), Path(b.pv7.__file__),
             Path(b.surface.__file__), prior/'summary.json']
    meta = dict(started=start, ended=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                device='cpu', threads=torch.get_num_threads(), torch=torch.__version__, numpy=np.__version__,
                python=sys.version, combined=combined,
                sha256={str(f.resolve().relative_to(Path.cwd())): ar.digest(f) for f in files},
                outputs={name: ar.digest(out/name) for name in ('frames.csv', 'scenes.csv')})
    (out/'summary.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    print('Scored', len(rows), 'frame-model pairs and', combined['live_pairs'], 'paired quadrants')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, default=mixed.OUT)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    run(args.prior, args.out)
