"""Pair the dual and class-only controls on identical tensors, before GT filtering."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp


def compare(base, candidate, target, mask):
    if base.shape != candidate.shape or target.shape != mask.shape or base.shape != mask.shape:
        raise ValueError('Mismatched voxel grids')
    changed = candidate != base
    valid = mask.astype(bool) & (target < 18)
    selected = changed & valid
    return dict(voxels=base.size, mask_flips=int(((base == 17) != (candidate == 17)).sum()),
                visible=int(valid.sum()), changed=int(selected.sum()),
                fixed=int((selected & (candidate == target)).sum()),
                harmed=int((selected & (base == target)).sum()),
                on_free=int((selected & (target == 17)).sum()))


@torch.no_grad()
def audit(args):
    from tools.eval.path_kernel import prepare, predict
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bench = fp.tr.bench
    pack, _, ids, labels, masks = bench.load_mini(args.cache, 5)
    scenes, anchors = fp.tr.fc.chronology(pack, ids)
    rows = []
    for path in args.checkpoints:
        bench.verify_fold(path, 5)
        meta = json.loads((args.paths / (path.stem + '.json')).read_text())
        fp.check_inputs(meta, pack)
        if (meta['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest() or
                meta['fold'] != 5 or set(meta['train_scenes']) & set(scenes)):
            raise ValueError('Inconsistent weights or split')
        routes = meta['routes']
        fixed = [m for m in fp.FIXED if m in routes]
        if not fixed:
            raise ValueError('Missing fixed occupancy controls')
        base = routes[fixed[0]]['occupancy']
        if any(routes[m]['occupancy'] != base for m in fixed) or routes.get('dual',base) != base:
            raise ValueError('Expected a common occupancy control')
        configs = {m: prepare(fp.PathHead.restore(m, r).eval().cuda())
                   for m, r in dict(routes, dual=base).items()}
        model = bench.RealV7BenchModel(meta['model'], pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        model.eval().cuda()
        for j, obs, delta in fp.observations(model, pack, ids, meta.get('ego','inertia')):
            first = not j or scenes[j] != scenes[j-1]
            predictions = {m: predict(obs, delta, cfg, first).cpu().numpy()
                           for m, cfg in configs.items()}
            for k in range(5 if j in anchors else 1):
                t = ids[j+k]
                for m in fixed:
                    stats = compare(predictions['dual'][k], predictions[m][k],
                                    labels[t].numpy(), masks[t].numpy())
                    rows.append(dict(seed=meta['seed'], scene=scenes[j], anchor=ids[j],
                                     step=k, method=m, **stats))
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for method in sorted({r['method'] for r in rows}):
        for current in (True, False):
            block = [r for r in rows if r['method'] == method and (r['step'] == 0) == current]
            print(method, '3D' if current else '4D', len(block),
                  {k: sum(r[k] for r in block) for k in stats})
    if any(r['mask_flips'] for r in rows):
        raise ValueError('Binary decisions changed on identical inputs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints', nargs='+', type=Path)
    ap.add_argument('--cache', type=Path, default=fp.tr.bench.CACHE_FILE)
    ap.add_argument('--paths', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    audit(ap.parse_args())
