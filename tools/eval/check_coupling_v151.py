"""Independent CPU replay of v14.5 ray coupling on real training RGB windows."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_rgb_coupling as op
from tools.eval import rgb_archive as ar
from tools.eval import stream_trained_camera as live
from tools.eval.check_priorocc_v7_images import normalized

MODES = ('clean', 'ray', 'rank', 'reverse')
WORK = Path('work_dirs/v131_finetune/open')
OUT = Path('experiment_reports/v151_check')


def selected(pts, probs, grid):
    """Reconstruct accepted camera/depth/row/column tuples directly from the frustum."""
    n, bins, h, w = probs.shape
    candidate = probs > (1./bins)
    candidate.scatter_(1, probs.argmax(1, keepdim=True), True)
    cam, depth, row, col = torch.where(candidate)
    xyz = pts[cam, depth, row, col]
    x0, x1, dx = grid['x']
    y0, y1, dy = grid['y']
    z0, z1, _ = grid['z']
    nx, ny = round((x1-x0)/dx), round((y1-y0)/dy)
    ix, iy = ((xyz[:, 0]-x0)/dx).floor().long(), ((xyz[:, 1]-y0)/dy).floor().long()
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (xyz[:, 2] >= z0) & (xyz[:, 2] < z1)
    pid = (cam*h+row)*w+col
    return tuple(x[valid] for x in (probs[cam, depth, row, col], pid, iy*nx+ix, depth))


def grouped(x, pixel, count):
    return np.stack([np.bincount(pixel, weights=col, minlength=count) for col in x.T], axis=1)


def reference(q, mass, pixel, count, depth, bins):
    """FP64 reference indexed by physical depth. No prefix shared between rays."""
    q, mass = q.astype(np.float64), mass.astype(np.float64)
    order = np.argsort(pixel, kind='stable')
    if (np.any((np.diff(pixel[order]) == 0) & (np.diff(depth[order]) <= 0))
            or np.any((depth < 0) | (depth >= bins))):
        raise ValueError('Invalid depth order')
    table = np.zeros((count, bins), dtype=np.float64)
    table[pixel, depth] = mass
    total = table.sum(1)
    u = (2.*table.cumsum(1)[pixel, depth]-mass)/total[pixel]-1.
    base = grouped(mass[:, None]*q, pixel, count)
    ray = base[pixel]/total[pixel, None]
    tilt = grouped((mass*u)[:, None]*q, pixel, count)/np.maximum(base, 1.e-25)
    tilt /= np.maximum(np.abs(tilt).max(1, keepdims=True), 1.e-3)
    delta = u[:, None]*tilt[pixel]
    return dict(clean=q, ray=ray, rank=ray*(1.+delta), reverse=ray*(1.-delta)), base


def measure(q, mass, pixel, count, column, ncol, depth, bins):
    if (q.shape != (len(mass), 17) or not len(mass) or (mass <= 0).any() or
            not torch.isfinite(mass).all() or (pixel < 0).any() or (pixel >= count).any()):
        raise ValueError('Invalid accepted RGB samples')
    saved = [v.clone() for v in (q, mass, pixel, column)]
    actual = {'clean': q.double().numpy()}
    for name in MODES[1:]:
        actual[name] = op.intervene(name, q, mass, pixel, count, column, ncol).double().numpy()
    if any(not torch.equal(x, y) for x, y in zip(saved, (q, mass, pixel, column))):
        raise ValueError('Input changed in place')
    w, pid = mass.double().numpy(), pixel.numpy()
    ref, base = reference(actual['clean'], w, pid, count, depth.numpy(), bins)
    n = np.bincount(pid, minlength=count)
    def max_abs(x):
        return float(np.abs(x).max())
    def moved(x, y):
        return float((.5*w*np.abs(x-y).sum(1)).sum()/w.sum())
    row = dict(live=len(w), rays=int((n > 0).sum()), multi_rays=int((n > 1).sum()),
               retained_mass=float(w.sum()), max_depths=int(n.max()),
               midpoint_gap=max_abs(.5*(actual['rank']+actual['reverse'])-actual['ray']),
               rank_to_ray=moved(actual['rank'], actual['ray']),
               reverse_to_ray=moved(actual['reverse'], actual['ray']),
               rank_to_reverse=moved(actual['rank'], actual['reverse']))
    for name, x in actual.items():
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite probability')
        difference = np.abs(x-actual['clean'])
        stats = dict(norm_error=max_abs(x.sum(1)-1.), min=float(x.min()), max=float(x.max()),
                     class_mass_error=max_abs(grouped(x*w[:, None], pid, count)-base),
                     reference_gap=max_abs(x-ref[name]), moved=moved(x, actual['clean']),
                     changed_mass=float(w[difference.max(1) > 1.e-6].sum()/w.sum()),
                     winner_mass=float(w[x.argmax(1) != actual['clean'].argmax(1)].sum()/w.sum()))
        row.update({name+'_'+k: v for k, v in stats.items()})
    return row


def aggregate(rows):
    """Max errors over all accepted samples. Fractions use retained mass weights."""
    weight = np.array([r['retained_mass'] for r in rows])
    result = dict(windows=len(rows))
    for k in rows[0]:
        if k in ('scene', 'seed', 'index', 'token', 'rgb_sha256', 'q_sha256'):
            continue
        values = [r[k] for r in rows]
        if k in ('live', 'rays', 'multi_rays', 'retained_mass'):
            result[k] = sum(values)
        elif k.endswith(('_moved', '_changed_mass', '_winner_mass')) or '_to_' in k:
            result[k] = float(np.average(values, weights=weight))
        elif k.endswith('_min'):
            result[k] = min(values)
        else:
            result[k] = max(values)
    return result


def anchor_rows():
    src = ar.b.input_cache(ar.BASE, mmap=True)
    pack = {k: src[k] for k in ('K', 's2e', 'scenes', 'gt_paths', 'has_prev')}
    del src
    train, dev = ar.b.scene_split(pack['scenes'], 5)
    windows = ar.Windows(pack, 'train', verify=True)
    scenes, valid = ar.fp.tr.fc.chronology(pack, train)
    if (len(valid) != 206 or len(train) != 242 or len(dev) != 162 or set(train) & set(dev) or
            windows.ids != [train[j] for j in valid] or windows.foreground is not None):
        raise ValueError('Unexpected train window set')
    chosen = {}
    for j in valid:
        chosen.setdefault(scenes[j], train[j])
    if len(chosen) != 6:
        raise ValueError('Missing training scene')
    rows = []
    for scene, index in sorted(chosen.items()):
        row = windows.rows[index]
        token = Path(pack['gt_paths'][index]).parent.name
        if (row['token'] != token or not row['image_valid'][1] or
                not all(torch.equal(row[k][1], pack[k][index]) for k in ('s2e', 'K'))):
            raise ValueError('Camera token or geometry mismatch')
        rgb, pose, k = (row[key][1].clone() for key in ('rgb', 's2e', 'K'))
        if rgb.shape != (6, 256, 704, 3) or rgb.dtype != torch.uint8:
            raise ValueError('Expected six archived RGB images')
        rows.append((scene, index, token, rgb, pose, k))
    return rows


def digest_tensor(x):
    return hashlib.sha256(memoryview(x.contiguous().numpy())).hexdigest()


@torch.inference_mode()
def evaluate(core, sample, seed):
    scene, index, token, rgb, pose, k = sample
    points = ar.b.make_frustum_ego(pose, k, 'cpu')
    feat = core.encoder(normalized(rgb, 'cpu'))
    captured = []
    def collect(q, mass, pixel, count, column, ncol):
        captured.append((q, mass, pixel, count, column, ncol))
        return q
    if getattr(core.spatial, 'live_transform', None) is not None:
        raise ValueError('A transform was already installed')
    core.spatial.live_transform = collect
    try:
        dp = core.spatial.forward_frame(feat, None, points)[1]
    finally:
        core.spatial.live_transform = None
    if len(captured) != 1 or dp.shape != (6, 88, 16, 44):
        raise ValueError('Expected one six-camera lift')
    q, mass, pixel, count, column, ncol = captured[0]
    keep, ids, cols, depths = selected(points, dp, ar.b.GRID_CFG)
    if (count != 4224 or ncol != 40000 or not torch.equal(mass, keep)
            or not torch.equal(ids, pixel) or not torch.equal(cols, column)):
        raise ValueError('Live support differs from explicitly clipped depth bins')
    if len(torch.unique(pixel//(16*44))) != 6:
        raise ValueError('No accepted sample in a view')
    result = measure(q, mass, pixel, count, column, ncol, depths, dp.shape[1])
    return dict(seed=seed, scene=scene, index=index, token=token, rgb_sha256=digest_tensor(rgb),
                q_sha256=digest_tensor(q), depth_norm_error=float((dp.double().sum(1)-1.).abs().max()),
                **result)


def run(work, out, seeds):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    start = datetime.now(timezone.utc).isoformat()
    samples = anchor_rows()
    print('Verified training anchors', [(s, i) for s, i, *_ in samples], flush=True)
    scenes = [sample[0] for sample in samples]
    files = [Path(__file__), Path('tests/test_check_coupling_v151.py'), Path(op.__file__),
             Path(ar.__file__), Path(ar.b.__file__), Path(ar.b.pv7.__file__), Path(live.__file__),
             Path('tools/eval/audit_live_pairing.py'), Path('tools/eval/check_priorocc_v7_images.py'),
             ar.MANIFEST, Path(ar.core.__file__)]
    rows = []
    for seed in seeds:
        checkpoint = work/f'student_{seed}.pt'
        file = checkpoint.with_suffix('.json')
        files += [checkpoint, file]
        meta = json.loads(file.read_text())
        if (meta['mode'] != 'open' or meta['model'] != live.train.BASE_MODEL or meta['seed'] != seed
                or meta['fold'] != 5 or meta['train_anchors'] != 206 or meta['teacher'] is not None
                or sorted(meta['train_scenes']) != scenes or meta['windows'] != ar.digest(ar.MANIFEST)):
            raise ValueError('Wrong checkpoint provenance')
        core = live.load_core(checkpoint, meta)
        if core.spatial.requires_prior or any(p.device.type != 'cpu' for p in core.parameters()):
            raise ValueError('Expected teacher-free CPU checkpoint')
        for sample in samples:
            item = evaluate(core, sample, seed)
            rows.append(item)
            print(seed, item['scene'], item['live'], 'samples', item['rank_norm_error'],
                  item['rank_class_mass_error'], item['midpoint_gap'], item['rank_moved'], flush=True)
        del core
    out.mkdir()
    with (out/'per_anchor.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    reports = {str(seed): aggregate([r for r in rows if r['seed'] == seed]) for seed in seeds}
    summary = dict(started=start, ended=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                   seeds=seeds, device='cpu', precision='float32 forward, float64 independent checks',
                   threads=torch.get_num_threads(), visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                   torch=torch.__version__, numpy=np.__version__, python=sys.version,
                   sha256={str(f.resolve().relative_to(Path.cwd())): ar.digest(f) for f in files},
                   table_sha256=ar.digest(out/'per_anchor.csv'), by_seed=reports, combined=aggregate(rows))
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print('Verified', len(rows), 'six-camera CPU samples')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, default=WORK)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= {0, 1}:
        parser.error('Choose unique open model seeds 0 or 1')
    run(args.work, args.out, args.seeds)
