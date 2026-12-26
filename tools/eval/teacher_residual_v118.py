"""Can a frozen teacher explain errors left by a frozen RGB student?

CPU diagnostic on fold-5 training frames only. The students have seen all six
scenes. Only the linear residual probes leave one scene out. The probes use
existing surface supervision and do not change the student or evaluate 3D IoU.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import city_supervision as cs
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.audit_camera_transfer import maps
from tools.eval.audit_pedestrian_prior import load_models
from tools.eval.decompose_priorocc_iou import NAMES


RIDGE = 1e-4
TEACHER_GROUPS = (cs.CITY_MOVABLE, cs.CITY_STATIC,
                  tuple(i for i in range(19) if i not in cs.CITY_MOVABLE + cs.CITY_STATIC))
MISSING = tuple(i for i in range(17) if i not in cs.SHARED)
STUDENT = 'Real_v106_plain'
SEEDS = (0, 1)
CACHE = Path('work_dirs/v86_rgb.pt')
TEACHER = Path('work_dirs/v106_teacher.pt')
MODELS = Path('work_dirs/v106_geometry')


def check_probabilities(x):
    if (not np.isfinite(x).all() or x.min() < 0 or
            not np.allclose(x.sum(-1), 1., rtol=0, atol=2e-6)):
        raise ValueError('Expected finite probability vectors on visible support')


def simplex(scores):
    """Euclidean projection onto the unit simplex, independently per cell."""
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Invalid class scores')
    ranked = np.sort(scores, axis=1)[:, ::-1]
    cuts = (np.cumsum(ranked, axis=1) - 1.) / np.arange(1, scores.shape[1]+1)
    return np.maximum(scores - cuts.max(1, keepdims=True), 0.)


def teacher_blocks(q):
    """Operate on the full camera before selecting cells with target support."""
    if q.ndim != 4 or q.shape[-1] != 19 or q.shape[2] % 2:
        raise ValueError('Expected camera, row, even width, teacher classes')
    check_probabilities(q)
    coarse = np.empty_like(q)
    for ids in TEACHER_GROUPS:
        coarse[..., ids] = q[..., ids].mean(-1, keepdims=True)
    fine = q - coarse
    return dict(row=np.broadcast_to(q.mean(2, keepdims=True), q.shape),
                shift=np.roll(q, q.shape[2]//2, axis=2),
                coarse=coarse, fine=fine, shift_fine=np.roll(fine, q.shape[2]//2, axis=2))


def student_context(p):
    """Exploratory stronger baseline, computed without teacher or target access."""
    check_probabilities(p)
    cameras, rows, width, _ = p.shape
    row = np.broadcast_to(p.mean(2, keepdims=True), p.shape)
    local = torch.nn.functional.avg_pool2d(
        torch.from_numpy(p).movedim(-1, 1), 3, stride=1, padding=1, count_include_pad=False)
    camera = np.eye(cameras, dtype=p.dtype)[:, None, None, :]
    height = np.eye(rows, dtype=p.dtype)[None, :, None, :]
    u = np.linspace(-1., 1., width, dtype=p.dtype)[None, None, :, None]
    position = [np.broadcast_to(v, (*p.shape[:3], v.shape[-1])) for v in (camera, height, u, u*u)]
    return np.concatenate([row, local.movedim(1, -1).numpy(), p*p, np.sqrt(p), *position], axis=-1)


def design(p, blocks, context=None):
    """Identical student calibration across arms. Coarse and fine are orthogonal."""
    check_probabilities(p)
    z = np.log(np.maximum(p, 1e-12))
    base = np.column_stack((np.ones(len(p)), p, (z-z.mean(1, keepdims=True))/10.))
    if context is not None:
        base = np.column_stack((base, context))
    order = ('row', 'shift', 'coarse', 'fine', 'shift_fine')
    x = np.column_stack([base] + [blocks[k] for k in order])
    if x.shape[1] != base.shape[1] + 19*len(order) or not np.isfinite(x).all():
        raise ValueError('Bad teacher feature shape or value')
    ids = dict(zip(order, np.split(np.arange(base.shape[1], x.shape[1]), len(order))))
    student = np.arange(base.shape[1])
    row = np.r_[student, ids['row']]
    coarse = np.r_[row, ids['coarse']]
    arms = dict(student=student, row=row, shift=np.r_[row, ids['shift']], coarse=coarse,
                shift_fine=np.r_[coarse, ids['shift_fine']], aligned=np.r_[coarse, ids['fine']])
    return x, arms


def moments(x, residual):
    return len(x), x.T @ x, x.T @ residual


def held_out_fit(by_scene, held, ids):
    """Sum other scenes directly. No target from the excluded scene is needed."""
    if held not in by_scene or len(by_scene) < 2:
        raise ValueError('Expected a named held-out scene and at least one fit scene')
    n, gram, rhs = zip(*(v for k, v in by_scene.items() if k != held))
    g = sum(gram)[np.ix_(ids, ids)] + np.eye(len(ids))*RIDGE*sum(n)
    return np.linalg.solve(g, sum(rhs)[ids])


def totals(y, p):
    """One-vs-rest terms sum to the expected multiclass Brier score.

    y is a first-hit mixture. Negative terms penalize false positives on every
    cell, even in held-out scenes lacking a particular category entirely.
    """
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError('Expected paired cells and probabilities')
    check_probabilities(y)
    check_probabilities(p)
    pred = p.argmax(1)
    positive = (y*(1.-p)**2).sum(0)
    negative = ((1.-y)*p**2).sum(0)
    return dict(mass=y.sum(0), pred=np.bincount(pred, minlength=y.shape[1]),
                hit=np.bincount(pred, weights=y[np.arange(len(y)), pred], minlength=y.shape[1]),
                positive_loss=positive, negative_loss=negative, brier=positive+negative)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def collect(meta):
    pack = b.input_cache(CACHE, mmap=True)
    train, dev = b.scene_split(pack['scenes'], 5)
    if (len(train) != 242 or len(dev) != 162 or set(train) & set(dev) or
            {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)):
        raise ValueError('Expected fold-5 RGB features only')
    models = load_models(MODELS, CACHE, pack, train, dev, (STUDENT,))
    city, teacher_sha = cs.load(TEACHER, train, pack['gt_paths'])
    meta['sha256'][str(TEACHER)] = teacher_sha
    meta['train'] = train
    meta['targets'] = []
    data = {}
    for i in train:
        scene = pack['scenes'][i]
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != scene:
            raise ValueError('Scene and projection token disagree')
        meta['targets'].append([i, scene, path.parent.name, digest(path)])
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(path, allow_pickle=False) as gt:
            y, _ = b.surface.surface_targets(points, torch.from_numpy(gt['semantics']),
                                              torch.from_numpy(gt['mask_camera'].astype(bool)),
                                              b.GRID_CFG)
        y = y.movedim(1, -1).numpy()
        live = y.sum(-1) > 0
        features = pack['feats'][i].float()
        frame = {'y': y[live]}
        for seed in SEEDS:
            p = maps(models[STUDENT, seed], features)['context'].movedim(1, -1).numpy()
            frame[seed] = p[live]
            if meta['context']:
                frame['context', seed] = student_context(p)[live]
        q = cs.distribution(city[i][0]).movedim(1, -1).numpy()
        frame.update({k: v[live] for k, v in teacher_blocks(q).items()})
        for key, value in frame.items():
            data.setdefault(scene, {}).setdefault(key, []).append(value)
    if len(data) != 6:
        raise ValueError('Expected six distinct training scenes')
    for scene, parts in data.items():
        data[scene] = {k: np.concatenate(v) for k, v in parts.items()}
        print(scene, len(data[scene]['y']), 'visible cells', flush=True)
    return data


def evaluate(data, seed, meta, weights):
    by_scene = {}
    for scene, d in data.items():
        p = d[seed].astype(np.float64)
        x, arms = design(p, d, d.get(('context', seed)))
        by_scene[scene] = moments(x, d['y'] - p)
    stats = {}
    for scene, d in data.items():
        p = d[seed].astype(np.float64)
        y = d['y'].astype(np.float64)
        x, arms = design(p, d, d.get(('context', seed)))
        for name, ids in {'raw': None, **arms}.items():
            key = f's{seed}_{scene}_{name}'
            if ids is None:
                pred = p
            else:
                w = held_out_fit(by_scene, scene, ids)
                weights[key] = w
                pred = simplex(p + x[:, ids] @ w)
            meta['prediction_sha256'][key] = hashlib.sha256(pred.tobytes()).hexdigest()
            stats[scene, name] = totals(y, pred)
    for name in ('raw', *arms):
        values = [stats[scene, name] for scene in data]
        stats['all', name] = {k: sum(v[k] for v in values) for k in values[0]}
    return stats


def rows(data, seed, stats):
    groups = {'all': tuple(range(17)), 'no_direct': MISSING, 'movable': cs.DYNAMIC,
              **{name: (i,) for i, name in enumerate(NAMES)}}
    for (scene, name), values in stats.items():
        n = sum(len(d['y']) for s, d in data.items() if scene in ('all', s))
        for group, ids in groups.items():
            raw = {k: v[list(ids)].sum() for k, v in values.items()}
            gains = {f'gain_vs_{ref}': (stats[scene, ref]['brier'][list(ids)].sum()-raw['brier'])/n
                     for ref in ('student', 'row', 'shift', 'coarse', 'shift_fine')}
            yield dict(seed=seed, scene=scene, arm=name, group=group, cells=n, **raw,
                       brier_per_cell=raw['brier']/n,
                       recall=raw['hit']/raw['mass'] if raw['mass'] else None,
                       precision=raw['hit']/raw['pred'] if raw['pred'] else None, **gains)


def run(out, context=False):
    if out.exists():
        raise FileExistsError(out)
    out.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    files = [Path(__file__), Path(b.__file__), Path(cs.__file__), Path(b.surface.__file__),
             Path('tools/eval/audit_camera_transfer.py'), Path('tools/eval/audit_pedestrian_prior.py'),
             Path('tests/test_teacher_residual_v118.py'), Path('experiment_reports/v106_teacher_cache.json'),
             MODELS/'run.json', CACHE, *(MODELS/f'{STUDENT}_{seed}.pth' for seed in SEEDS)]
    meta = dict(started=datetime.now(timezone.utc).isoformat(), argv=sys.argv, device='cpu',
                torch=torch.__version__, numpy=np.__version__, python=sys.version,
                env={k: os.getenv(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONHASHSEED',
                                              'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                fold=5, seeds=SEEDS, ridge=RIDGE, no_direct=MISSING, context=context,
                sha256={str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files},
                prediction_sha256={})
    data = collect(meta)
    results, weights = [], {}
    for seed in SEEDS:
        stats = evaluate(data, seed, meta, weights)
        results.extend(rows(data, seed, stats))
    with (out/'scores.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=results[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    np.savez_compressed(out/'weights.npz', **weights)
    meta['outputs'] = {k: digest(out/k) for k in ('scores.csv', 'weights.npz')}
    meta['ended'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    for r in results:
        if r['scene'] == 'all' and r['group'] in ('all', 'pedestrian', 'no_direct'):
            print(r['seed'], r['arm'], r['group'], 'Brier', round(r['brier_per_cell'], 8),
                  'gain vs student', round(r['gain_vs_student'], 8))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--context', action='store_true', help='Also condition on nearby student predictions and position')
    args = parser.parse_args()
    default = 'v118_context' if args.context else 'v118_residual'
    run(args.out or Path('experiment_reports')/default, args.context)
