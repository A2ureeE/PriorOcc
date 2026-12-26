"""Paired v10.6 camera-logit audit before depth lifting on fold-5 development RGB.

No teacher or occupancy prediction enters the camera map. The scoring proxy
is at least one visible pedestrian among four first surface hits. Pure means
all *valid* hits are pedestrians. Each camera cell counts once, assigned to
the nearest pedestrian hit voxel's ego XY range. Also report recall weighted
by pedestrian share among valid hits, as in audit_camera_transfer.

The change in P(ped) is decomposed exactly per cell into moving-group mass
and P(ped | movable) contributions by the symmetric product identity. These
are descriptions of model outputs, not causal effects on voxel IoU. Counts
in mean rows are per-seed averages. Blank values indicate no denominator.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
from tools.eval.audit_camera_transfer import maps
from tools.eval.audit_pair_boundaries import samples
from tools.eval.city_supervision import DYNAMIC
from tools.eval.decompose_priorocc_iou import NAMES

PED = 7
MODELS = ('Real_v106_plain', 'Real_v106_binary', 'Real_v106_prob')
SEEDS = (0, 1)


def first_surfaces(points, gt, mask, grid):
    depth, label = b.surface.quadrant_hits(points, gt, mask, grid)
    q, index = torch.where(label == PED)
    _, ijk, cls, visible = samples(points, q, index, depth[q, index], gt, mask, grid)
    if not (visible & (cls == PED)).all():
        raise ValueError('First-hit reconstruction failed')
    xy = [grid[axis][0] + (ijk[:, k].double() + .5)*grid[axis][2]
          for k, axis in enumerate('xy')]
    radius = np.full(label.shape[1], np.inf)
    np.minimum.at(radius, index.numpy(), torch.hypot(*xy).numpy())
    return label.T.numpy(), radius


def select(label, radius, predictions):
    """Retain the positive cells, with false positives tallied on other valid cells."""
    valid = (label >= 0).sum(1)
    count = (label == PED).sum(1)
    keep = count > 0
    negative = (valid > 0) & ~keep
    if (label.shape != (len(radius), 4) or not np.array_equal(keep, np.isfinite(radius))
            or (label < -1).any() or (label >= 17).any()):
        raise ValueError('Invalid quadrant labels or ranges')
    result = dict(target_share=count[keep] / valid[keep], radius=radius[keep], labels=label[keep])
    backgrounds = Counter(negative=int(negative.sum()))
    for key, p in predictions.items():
        if (p.shape != (len(radius), 17) or not np.isfinite(p).all()
                or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1.e-6, rtol=0)):
            raise ValueError('Expected aligned camera class probabilities')
        backgrounds[key] = int((p[negative].argmax(1) == PED).sum())
        result[key] = p[keep].astype(np.float64)
    return result, backgrounds


def factors(p):
    movable = p[:, DYNAMIC].sum(1)
    if (movable <= 0).any():
        raise ValueError('Undefined conditional pedestrian probability')
    return movable, p[:, PED] / movable


def scores(plain, p, target_share, labels):
    """Compute within-seed transitions on identical cells, never from net counts."""
    if not len(p):
        raise ValueError('Need nonempty support')
    old, new = plain.argmax(1), p.argmax(1)
    hit, was = new == PED, old == PED
    lost, gained = was & ~hit, hit & ~was
    a0, c0 = factors(plain)
    a, c = factors(p)
    group = (a-a0)*(c+c0)*.5
    share = (c-c0)*(a+a0)*.5
    np.testing.assert_allclose(group + share, p[:, PED]-plain[:, PED], atol=1.e-12, rtol=0.)
    other_visible = ((labels == new[:, None]).any(1) & ~hit)
    moving = np.isin(new, DYNAMIC)
    data = dict(cells=len(p), ped_target_mass=target_share.sum(), top1=int(hit.sum()),
                recall_pct=100*hit.mean(), mass_recall_pct=100*target_share[hit].sum()/target_share.sum(),
                p_ped=p[:, PED].mean(), p_movable=a.mean(), p_ped_given_movable=c.mean(),
                p_car=p[:, 4].mean(), p_road=p[:, 11].mean(), p_sidewalk=p[:, 13].mean(),
                top1_among_movable_pct=100*(p[:, DYNAMIC].argmax(1)==DYNAMIC.index(PED)).mean(),
                top1_other_movable=int((moving & ~hit).sum()), top1_static=int((~moving).sum()),
                top1_other_visible=int(other_visible.sum()),
                lost_from_plain=int(lost.sum()), gained_from_plain=int(gained.sum()),
                lost_to_other_visible=int((lost & other_visible).sum()),
                lost_to_movable=int((lost & moving).sum()),
                gained_from_movable=int((gained & np.isin(old, DYNAMIC)).sum()),
                delta_p_ped=(p[:, PED]-plain[:, PED]).mean(),
                delta_via_movable=group.mean(), delta_via_share=share.mean())
    for i, n in enumerate(NAMES):
        if i != PED:
            data['as_'+n] = int((new == i).sum())
            data['lost_to_'+n] = int((lost & (new == i)).sum())
            data['gained_from_'+n] = int((gained & (old == i)).sum())
    return data


def summarize(scene, frames, variants=MODELS):
    combined = {k: np.concatenate([data[k] for data, _ in frames]) for k in frames[0][0]}
    bg = Counter()
    for _, counts in frames:
        bg.update(counts)
    target, radius = combined['target_share'], combined['radius']
    all_cells = np.ones(len(target), dtype=bool)
    for group, support in [('all', all_cells), ('pure', target == 1.), ('mixed', target < 1.)]:
        for region, near in [('all', all_cells), ('0-20', radius < 20),
                             ('20-40', (radius >= 20) & (radius < 40)), ('40+', radius >= 40)]:
            take = support & near
            if not take.any():
                continue
            for name in variants:
                rows = []
                for seed in SEEDS:
                    row = scores(combined[variants[0], seed][take], combined[name, seed][take],
                                 target[take], combined['labels'][take])
                    # These diagnostics use all supported non-pedestrian camera cells.
                    # Restrict them to the unstratified rows to avoid false attribution.
                    neg, fp, precision = None, None, None
                    if group == region == 'all':
                        neg, fp = bg['negative'], bg[name, seed]
                        if row['top1'] + fp:
                            precision = 100*row['top1'] / (row['top1'] + fp)
                    rows.append(dict(**row, nonped_cells=neg, nonped_as_ped=fp,
                                     precision_any_ped_pct=precision))
                avg = {k: None if any(r[k] is None for r in rows) else np.mean([r[k] for r in rows])
                       for k in rows[0]}
                for seed, row in zip((*SEEDS, 'mean'), (*rows, avg)):
                    yield dict(model=name, seed=seed, scene=scene, group=group, range_xy_m=region, **row)


def load_models(directory, cache, pack, train, dev, variants=MODELS):
    meta = json.loads((directory / 'run.json').read_text())
    if (meta['train'] != train or meta['val'] != dev or meta['args']['fold'] != 5
            or Path(meta['args']['cache']).resolve() != cache.resolve()
            or not set(variants) <= set(meta['args']['variants'])):
        raise ValueError('Run and RGB cache disagree')
    models = {}
    for name in variants:
        for seed in SEEDS:
            path = directory / f'{name}_{seed}.pth'
            if path.name not in meta['checkpoints']:
                raise ValueError('Missing checkpoint digest')
            b.verify_fold(path, 5)
            model = b.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
            if model.requires_prior or model.net.split_route != 'both':
                raise ValueError('Expected v10.6 RGB student')
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            models[name, seed] = model.eval()
    return models


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    pack = b.input_cache(args.cache, mmap=True)
    train, dev = b.scene_split(pack['scenes'], 5)
    if (len(dev) != 162 or len(train) != 242 or set(train) & set(dev)
            or {'segs', 'layout', 'subcell_labels', 'teacher'} & set(pack)):
        raise ValueError('Expected fold-5 RGB-only features')
    variants = MODELS
    models = load_models(args.models, args.cache, pack, train, dev)
    if getattr(args,'transfer',None):
        models.update(load_models(args.transfer,args.cache,pack,train,dev,b.TRANSFER_STUDENTS))
        variants += b.TRANSFER_STUDENTS
    groups = {'all': []}
    for i in dev:
        scene = pack['scenes'][i]
        feat = pack['feats'][i].float()
        predictions = {k: maps(model, feat)['context'].movedim(1, -1).reshape(-1, 17).numpy()
                       for k, model in models.items()}
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != scene:
            raise ValueError('Scene mismatch')
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(path, allow_pickle=False) as gt:
            label, radius = first_surfaces(points, torch.from_numpy(gt['semantics']),
                                           torch.from_numpy(gt['mask_camera'].astype(bool)), b.GRID_CFG)
        result = select(label, radius, predictions)
        groups['all'].append(result)
        groups.setdefault(scene, []).append(result)
    rows = [r for scene, frames in groups.items() for r in summarize(scene, frames, variants)]
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'rows across', len(dev), 'development frames')
    for row in rows:
        if row['scene'] == row['group'] == row['range_xy_m'] == 'all':
            print(*(row[k] for k in list(row)[:13]), row['nonped_as_ped'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--models', type=Path, default=Path('work_dirs/v106_geometry'))
    parser.add_argument('--transfer', type=Path, help='Also replay the protected foreground variants')
    parser.add_argument('--out', type=Path, default=Path('experiment_reports/v106_pedestrian_prior.csv'))
    run(parser.parse_args())
