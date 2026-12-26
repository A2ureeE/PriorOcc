"""Leave-one-training-scene-out RGB head test with train-only teacher supervision.

All arms fit fresh linear classifiers on the same frozen RGB features. The
primary comparison redistributes existing supervision. The optional secondary
comparison also teaches within-group classes on unsupported training cells.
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
import time
from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval import city_supervision as cs
from tools.eval import foreground_transfer as guard
from tools.eval import teacher_response as tr
from tools.eval.decompose_priorocc_iou import NAMES


RGB = Path('work_dirs/v86_rgb.pt')
TEACHER = Path('work_dirs/v106_teacher.pt')
SHARED_MOVABLE = tuple(k for k in cs.DYNAMIC if k in cs.SHARED)
MISSING = tuple(k for k in range(17) if k not in cs.SHARED)
ARMS = {'plain': (False, 'surface'), 'coarse': (True, 'surface'),
        'aligned': (True, 'aligned'), 'wrong': (True, 'wrong'),
        'aligned_only': (False, 'aligned'), 'wrong_only': (False, 'wrong')}
EXTRA = {'within': (True, 'within'), 'within_row': (True, 'within_row'),
         'within_wrong': (True, 'within_wrong')}
MECHANISMS = {'v117_within': (True, 'table'), 'v117_expected': (True, 'table'),
              'within_hard': (True, 'hard_members'), 'within_visible': (True, 'visible'),
              'within_unsupported': (True, 'unsupported'), 'within_plain': (False, 'within'),
              'within_surface': (True, 'truth')}
SEEDS = (0, 1)
EPOCHS = 6


def split(indices, scenes, held):
    train = [i for i in indices if scenes[i] != held]
    test = [i for i in indices if scenes[i] == held]
    if not train or not test or len(set(train+test)) != len(indices):
        raise ValueError('Expected disjoint, nonempty train and held-out indices')
    return train, test


def features(x):
    if x.ndim != 4 or x.shape[1] != 256 or not torch.isfinite(x).all():
        raise ValueError('Expected finite frozen RGB features')
    return F.normalize(x.float().movedim(1, -1).contiguous(), dim=-1) * 16.


def rank_weights(q, y):
    """Double the weighted midrank. Tied evidence gets identical weights."""
    if (q.shape != y.shape or q.ndim != 1 or not len(y) or (y <= 0).any()
            or not torch.isfinite(q).all() or not torch.isfinite(y).all()):
        raise ValueError('Expected finite scores and strictly positive target masses')
    _, inverse = torch.unique(q, sorted=True, return_inverse=True)
    masses = torch.zeros(int(inverse.max())+1, dtype=torch.float64)
    masses.scatter_add_(0, inverse, y.double())
    return ((2*masses.cumsum(0)-masses)/masses.sum())[inverse].to(y.dtype)


def reweight(y, q, wrong):
    if (y.ndim != 4 or y.size(1) != 17 or q.shape != (len(y), 19, *y.shape[2:])
            or q.size(3) % 2):
        raise ValueError('Misaligned surface or teacher')
    if wrong:
        q = q.roll(q.size(3)//2, 3)
    target = y.clone()
    for k in SHARED_MOVABLE:
        evidence = q[:, [j for j, v in cs.TABLE.items() if v == k]].sum(1)
        for camera in range(len(y)):
            mass = y[camera, k]
            take = mass > 0
            if take.any():
                target[camera, k][take] *= rank_weights(evidence[camera][take], mass[take])
    if not torch.allclose(target.sum((2, 3)), y.sum((2, 3)), rtol=2e-6, atol=1e-6):
        raise ValueError('Per-camera class mass changed')
    return target


def within_targets(q):
    """Row control keeps moving evidence per cell and class totals per row."""
    pooled = torch.stack([q[:, [j for j, v in cs.TABLE.items() if v == k]].sum(1)
                          for k in SHARED_MOVABLE], 1)
    hist = pooled.sum(3, keepdim=True)
    row = pooled.sum(1, keepdim=True) * (hist/hist.sum(1, keepdim=True).clamp_min(1e-12))
    if (not torch.allclose(row.sum(1), pooled.sum(1), atol=1e-6, rtol=2e-6) or
            not torch.allclose(row.sum(3), pooled.sum(3), atol=1e-6, rtol=2e-6)):
        raise ValueError('Row control changed a margin')
    return pooled, row, pooled.roll(pooled.size(3)//2, 3)


def within_loss(z, target):
    return -(target*z[:, SHARED_MOVABLE].log_softmax(1)).sum(1).mean()


class TrainingFrame(NamedTuple):
    x: torch.Tensor
    surface: torch.Tensor
    count: int
    hard: torch.Tensor
    aligned: torch.Tensor
    wrong: torch.Tensor
    within: Optional[torch.Tensor] = None
    within_row: Optional[torch.Tensor] = None
    within_wrong: Optional[torch.Tensor] = None
    table: Optional[torch.Tensor] = None
    hard_members: Optional[torch.Tensor] = None
    visible: Optional[torch.Tensor] = None
    unsupported: Optional[torch.Tensor] = None
    truth: Optional[torch.Tensor] = None


def inner_tables(train, y, city, scenes):
    """Each of five fit scenes uses a table estimated on its other four."""
    return tr.fit({i: y[i] for i in train}, {i: city[i] for i in train}, scenes)


def prepare_train(train, x, y, city, extended=False, inner_scenes=None):
    frames = {}
    tables = None if inner_scenes is None else inner_tables(train, y, city, inner_scenes)
    for i in train:
        hard, soft = (cs.distribution(t) for t in city[i])
        count = int((y[i].sum(1) > 0).sum())
        if not count or not torch.isfinite(hard).all() or not torch.isfinite(soft).all():
            raise ValueError('Empty target or invalid teacher')
        extra = within_targets(soft) if extended or tables is not None else ()
        if tables is not None:
            visible = y[i].sum(1, keepdim=True) > 0
            extra += (tables[inner_scenes[i]], within_targets(hard)[0],
                      extra[0]*visible, extra[0]*~visible, y[i][:, SHARED_MOVABLE])
        frames[i] = TrainingFrame(x[i], y[i], count, hard,
                                  reweight(y[i], soft, False), reweight(y[i], soft, True), *extra)
    return frames


def loss(z, target, count, hard, surface, within=None):
    # Do not normalize target per cell after mass redistribution.
    term = -(target*z.log_softmax(1)).sum()/count
    if hard is not None:
        term = term + guard.loss(z, hard, surface, 'both')
    if within is not None:
        term = term + within_loss(z, within)
    return .25*term


def training_loss(z, frame, arm):
    """Every arm keeps the original placement and coefficient of surface CE."""
    if arm in ('v117_within', 'v117_expected'):
        base = loss(z, frame.surface, frame.count, None, frame.surface)
        return base + .25*tr.loss(z, frame.hard, frame.surface, frame.table, arm.split('_')[1])
    coarse, target = {**ARMS, **EXTRA, **MECHANISMS}[arm]
    labels = getattr(frame, target) if arm in ARMS else frame.surface
    fine = None if arm in ARMS else getattr(frame, target)
    return loss(z, labels, frame.count, frame.hard if coarse else None, frame.surface, fine)


def fit(frames, seed, arm):
    _, target = {**ARMS, **EXTRA, **MECHANISMS}[arm]
    if any(getattr(f, target) is None for f in frames.values()):
        raise ValueError('Missing training signal for '+arm)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = torch.nn.Linear(256, 17)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*len(frames))
    curve = []
    for _ in range(EPOCHS):
        total = 0.
        for i in rng.permutation(list(frames)):
            frame = frames[i]
            z = model(frame.x).movedim(-1, 1)
            value = training_loss(z, frame, arm)
            opt.zero_grad(set_to_none=True)
            value.backward()
            opt.step()
            sched.step()
            total += value.item()
        if not np.isfinite(total):
            raise ValueError('Nonfinite training objective')
        curve.append(total/len(frames))
    return model.eval(), curve


@torch.inference_mode()
def predict(model, x):
    """No labels, teacher, frame identifier or prior student in this path."""
    return model(x).softmax(-1)


def average_precision(y, p):
    """Weighted average precision at distinct thresholds, including all ties."""
    mass = y.sum(dtype=np.float64)
    if mass <= 0:
        return None
    order = np.argsort(-p, kind='stable')
    sorted_scores = p[order]
    end = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(p)-1]
    tp = np.cumsum(y[order], dtype=np.float64)[end]
    return (np.diff(np.r_[0., tp]) @ (tp/(end+1)))/mass


def class_scores(y, p):
    """First-hit mass counts. Groups sum correct individual class decisions."""
    if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 17 or not len(y):
        raise ValueError('Expected paired 17-class cells')
    for a in (y, p):
        if (not np.isfinite(a).all() or a.min() < 0
                or not np.allclose(a.sum(1), 1., rtol=0., atol=2e-6)):
            raise ValueError('Expected finite probability vectors')
    predicted = p.argmax(1)
    n = len(y)
    mass = y.sum(0, dtype=np.float64)
    pred = np.bincount(predicted, minlength=17)
    hit = np.bincount(predicted, weights=y[np.arange(n), predicted], minlength=17)
    vegetation = np.bincount(predicted, weights=y[:, 16], minlength=17)
    vegetation[16] = 0.
    pos = (y*(1.-p)**2).sum(0, dtype=np.float64)
    neg = ((1.-y)*p**2).sum(0, dtype=np.float64)
    groups = {'all': tuple(range(17)), 'movable': cs.DYNAMIC, 'no_direct': MISSING,
              'shared_movable': SHARED_MOVABLE, 'vru': (2, 6, 7),
              **{name: (k,) for k, name in enumerate(NAMES)}}
    results = {}
    for name, ids in groups.items():
        m, k, tp, fp_veg, a, brier_neg = [v[list(ids)].sum() for v in
                                         (mass, pred, hit, vegetation, pos, neg)]
        union = m + k - tp
        results[name] = dict(cells=n, mass=m, pred=k, tp=tp, fp=k-tp, fn=m-tp,
                             fp_from_vegetation=fp_veg, positive_loss=a, negative_loss=brier_neg,
                             brier=(a+brier_neg)/n, recall=tp/m if m else None,
                             precision=tp/k if k else None, iou=tp/union if union else None,
                             ap=average_precision(y[:, ids[0]], p[:, ids[0]]) if len(ids)==1 else None)
    return results


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def load(meta):
    pack = b.input_cache(RGB, mmap=True)
    indices, dev = b.scene_split(pack['scenes'], 5)
    if (len(indices) != 242 or len(dev) != 162 or set(indices) & set(dev) or
            {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)):
        raise ValueError('Expected fold-5 RGB inputs')
    rgb_info = json.loads(Path('experiment_reports/v86_rgb_cache.json').read_text())
    if hashlib.sha256(memoryview(pack['feats'].numpy())).hexdigest() != rgb_info['features_sha256']:
        raise ValueError('Unexpected frozen RGB features')
    city, teacher_sha = cs.load(TEACHER, indices, pack['gt_paths'])
    meta['sha256'][str(TEACHER)] = teacher_sha
    meta['targets'] = []
    x, y = {}, {}
    for i in indices:
        scene = pack['scenes'][i]
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != scene:
            raise ValueError('Target scene mismatch')
        meta['targets'].append([i, scene, path.parent.name, digest(path)])
        x[i] = features(pack['feats'][i])
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(path, allow_pickle=False) as gt:
            y[i], _ = b.surface.surface_targets(points, torch.from_numpy(gt['semantics']),
                                                torch.from_numpy(gt['mask_camera'].astype(bool)),
                                                b.GRID_CFG)
    return indices, pack['scenes'], x, y, city


def report(writer, seed, arm, scene, target, prediction):
    scores = class_scores(target, prediction)
    for group, row in scores.items():
        writer.writerow(dict(seed=seed, arm=arm, scene=scene, group=group, **row))
    ped = scores['pedestrian']
    print(seed, scene, arm, 'all', round(scores['all']['brier'], 6),
          'ped', round(ped['brier'], 7), 'tp', round(ped['tp'], 1), 'fp', round(ped['fp'], 1),
          'AP', None if ped['ap'] is None else round(ped['ap'], 4), flush=True)


def supervision_summary(frames):
    """Quantify how much teacher evidence differs, without looking at predictions."""
    mass = np.zeros(4, dtype=np.float64)
    for f in frames.values():
        q = f.within
        mass += [q.double().sum().item(),
                 (q.sum(1)*(f.surface.sum(1) == 0)).double().sum().item(),
                 .5*(q-f.within_row).abs().double().sum().item(),
                 .5*(q-f.within_wrong).abs().double().sum().item()]
    return dict(total=mass[0], unsupported_share=mass[1]/mass[0],
                row_moved_share=mass[2]/mass[0], wrong_moved_share=mass[3]/mass[0])


def run(out, extended=False, replicate=False, mechanisms=False):
    out.mkdir()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    extended = extended or replicate or mechanisms
    arms = {**ARMS, **EXTRA} if extended else ARMS
    seeds = (2, 3) if replicate else SEEDS
    if replicate:
        arms = {k: arms[k] for k in ('plain', 'coarse', *EXTRA)}
    if mechanisms:
        arms = MECHANISMS
        seeds = (0, 1, 2, 3)
    files = [Path(__file__), Path(b.__file__), Path(cs.__file__), Path(guard.__file__),
             Path(b.surface.__file__), Path('tools/eval/decompose_priorocc_iou.py'),
             Path('tools/generate_2d_seg_labels.py'), Path('tests/test_learn_teacher_v122.py'),
             Path('experiment_reports/v86_rgb_cache.json'), Path('experiment_reports/v106_teacher_cache.json'),
             Path(tr.__file__), RGB]
    meta = dict(started=datetime.now(timezone.utc).isoformat(), argv=sys.argv, device='cpu',
                torch=torch.__version__, numpy=np.__version__, python=sys.version,
                env={k: os.getenv(k) for k in ('CUDA_VISIBLE_DEVICES', 'PYTHONHASHSEED',
                                              'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')},
                fold=5, arms=arms, seeds=seeds, epochs=EPOCHS, shared_movable=SHARED_MOVABLE,
                sha256={str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files},
                folds={}, runs={})
    indices, scenes, x, y, city = load(meta)
    held_scenes = sorted({scenes[i] for i in indices})
    if len(held_scenes) != 6:
        raise ValueError('Expected six training scenes')
    targets, predictions, weights = [], {(s, a): [] for s in seeds for a in arms}, {}
    metric_keys = next(iter(class_scores(np.eye(17), np.eye(17)).values())).keys()
    with (out/'scores.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['seed', 'arm', 'scene', 'group', *metric_keys],
                                lineterminator='\n')
        writer.writeheader()
        for held in held_scenes:
            train, test = split(indices, scenes, held)
            meta['folds'][held] = dict(train=train, test=test)
            frames = prepare_train(train, x, y, city, extended, scenes if mechanisms else None)
            if extended:
                meta['folds'][held]['within_summary'] = supervision_summary(frames)
            if mechanisms:
                meta['folds'][held]['inner_fit'] = {
                    s: sorted({scenes[i] for i in train} - {s}) for s in sorted({scenes[i] for i in train})}
            target = torch.cat([y[i].movedim(1, -1).reshape(-1, 17) for i in test])
            visible = target.sum(1) > 0
            targets.append(target[visible].numpy())
            for (seed, arm), per_scene in predictions.items():
                start = time.perf_counter()
                model, curve = fit(frames, seed, arm)
                duration = time.perf_counter()-start
                p = torch.cat([predict(model, x[i]).reshape(-1, 17) for i in test])
                key = f'{held}_{seed}_{arm}'
                weights[key] = torch.cat([model.weight, model.bias[:, None]], 1).detach().numpy()
                meta['runs'][key] = dict(curve=curve, seconds=duration,
                                         prediction_sha256=hashlib.sha256(memoryview(p.numpy())).hexdigest())
                per_scene.append(p[visible].numpy())
                report(writer, seed, arm, held, targets[-1], per_scene[-1])
                stream.flush()
            del frames
        target = np.concatenate(targets)
        for (seed, arm), per_scene in predictions.items():
            report(writer, seed, arm, 'all', target, np.concatenate(per_scene))
    np.savez_compressed(out/'weights.npz', **weights)
    meta['outputs'] = {name: digest(out/name) for name in ('scores.csv', 'weights.npz')}
    meta['ended'] = datetime.now(timezone.utc).isoformat()
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


@torch.inference_mode()
def replay(folder):
    """Reconstruct every full-grid test prediction without teacher or labels."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta = json.loads((folder/'manifest.json').read_text())
    archive = folder/'weights.npz'
    if digest(archive) != meta['outputs'][archive.name] or digest(RGB) != meta['sha256'][str(RGB)]:
        raise ValueError('Changed head weights or RGB cache')
    pack = b.input_cache(RGB, mmap=True)
    indices, _ = b.scene_split(pack['scenes'], 5)
    held_scenes = sorted({pack['scenes'][i] for i in indices})
    model = torch.nn.Linear(256, 17).eval()
    checked = set()
    with np.load(archive, allow_pickle=False) as weights:
        for scene in held_scenes:
            train, test = split(indices, pack['scenes'], scene)
            fold = meta['folds'][scene]
            if (train, test) != (fold['train'], fold['test']):
                raise ValueError('Changed leave-one-scene-out split')
            x = [features(pack['feats'][i]) for i in test]
            for seed in meta['seeds']:
                for arm in meta['arms']:
                    key = f'{scene}_{seed}_{arm}'
                    w = torch.from_numpy(weights[key])
                    model.weight.copy_(w[:, :256])
                    model.bias.copy_(w[:, 256])
                    p = torch.cat([predict(model, f).reshape(-1, 17) for f in x])
                    digest_p = hashlib.sha256(memoryview(p.numpy())).hexdigest()
                    if digest_p != meta['runs'][key]['prediction_sha256']:
                        raise ValueError('Prediction mismatch for '+key)
                    checked.add(key)
        if not checked or checked != set(weights.files) or checked != set(meta['runs']):
            raise ValueError('Incomplete replay')
    print(len(checked), 'full-grid predictions matched from RGB features and saved heads')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--extended', action='store_true', help='Add the within-group comparisons')
    group.add_argument('--replicate', action='store_true', help='Repeat five within-group arms with seeds 2 and 3')
    group.add_argument('--mechanisms', action='store_true', help='Separate response, support and target effects')
    group.add_argument('--replay', type=Path, help='Verify existing predictions using RGB and weights alone')
    args = parser.parse_args()
    if args.replay:
        if args.out:
            parser.error('Use --replay alone')
        replay(args.replay)
    else:
        default = ('v122_mechanisms' if args.mechanisms else 'v122_replicate' if args.replicate
                   else 'v122_extended' if args.extended else 'v122_learn')
        run(args.out or Path('experiment_reports')/default, args.extended, args.replicate, args.mechanisms)
