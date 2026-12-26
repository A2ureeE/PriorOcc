"""Stride-16 camera boundary localization on the six v10.6 training scenes.

Measure v106_edge's TV between adjacent 16px cells, never two subcells of
the same cell. Compare frozen plain logits with the 19-way soft teacher and
hard counts, plus a one-cell displacement in either direction along the
tested axis. No wrapping, camera crossing or displacement of the GT.

One trial is one interface. All methods use exactly the same sites. Centre
truth compares the two centre rays. Seam truth requires either of the two
facing quadrant pairs to exhibit an edge. Both centre rays and all four
facing rays must have visible first hits, including for the shifted controls'
unshifted truth. A semantic edge is a change in class, depth is >=2 m of
camera depth difference. Pedestrian and car positives touch a static class
on the opposite side. The other visible interfaces are negatives.

Rank at a fixed 10% interface budget per reported scope. Resolve ties by
expected selection under uniform random tie breaking. Also test a fixed
equal average of student and soft-teacher percentile ranks, a diagnostic
of complementary information that is never fed to a model. Students were
trained on these scenes. This estimates neither validation IoU nor causality.

The local test is stricter. Require both adjacent interfaces visible by the
same rule. Only the middle interface may have the target transition. Compare
its raw TV to both immediate neighbours. Under a uniform random permutation
the expected peak rate is 1/3 and the mean pairwise win rate is 1/2.
"""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import city_supervision as city, eval_real_nuscenes_v7 as b
from tools.eval.audit_camera_transfer import maps

TARGETS = ('semantic', 'depth_ge_2m', 'pedestrian_static', 'car_static')
METHODS = ('soft19', 'hard19', 'plain_0', 'plain_1')
SHIFTS = ('aligned', 'minus16', 'plus16')
GAP_BINS = 4


def edge_tv(q, dim):
    """Same axes and equation as city_supervision.edge_loss."""
    if dim not in (2, 3) or q.ndim != 4:
        raise ValueError('Use the height or width of a batch of camera distributions')
    return .5*q.diff(dim=dim).abs().sum(1)


def maps_by_method(raw, plain):
    hard, soft = raw
    if (hard.shape != soft.shape or soft.shape[1] != 19 or (hard.sum(1) != 64).any()
            or not torch.isfinite(soft).all() or (soft < 0).any()
            or (soft.float().sum(1)-1).abs().max() > .002):
        raise ValueError('Invalid Cityscapes distributions')
    return (city.distribution(soft), city.distribution(hard), *plain)


def event(a, c, da, dc):
    """Last dimension is the task. First dimension enumerates facing pairs."""
    valid = ((a >= 0) & (c >= 0)).all(0)
    moving = torch.tensor(city.DYNAMIC, device=a.device)
    static_a = (a >= 0) & ~torch.isin(a, moving)
    static_c = (c >= 0) & ~torch.isin(c, moving)
    changes = [a != c, (da-dc).abs() >= GAP_BINS]
    for cls in (7, 4):
        changes.append(((a == cls) & static_c) | ((c == cls) & static_a))
    return valid, torch.stack([e.any(0) & valid for e in changes], -1)


def trial(qs, centre, quadrants, dim):
    """Align interior TV maps and GT. Quadrant order is TL, BL, TR, BR."""
    n, _, h, w = qs[0].shape
    if (len(qs) != len(METHODS) or min(h,w) < 4 or
            any((q.shape[0], *q.shape[-2:]) != (n,h,w) for q in qs)):
        raise ValueError('Need four equally sized camera grids')
    # For a horizontal step, compare TR with TL and BR with BL.
    # For a vertical step, compare BL with TL and BR with TR.
    left, right = ([2,3], [0,1]) if dim == 3 else ([1,3], [0,2])
    def compare(hits, start, end):
        d, y = (x.reshape(-1, n, h, w).movedim(dim, -1) for x in hits)
        return event(y[start,...,:-1], y[end,...,1:], d[start,...,:-1], d[end,...,1:])
    cv, cy = compare(centre, [0], [0])
    sv, sy = compare(quadrants, left, right)
    visible = cv & sv
    take = visible[...,1:-1]
    truth = torch.stack((cy, sy), -2)
    local = ((visible[...,:-2] & visible[...,2:])[...,None,None]
             & ~truth[...,:-2,:,:] & truth[...,1:-1,:,:] & ~truth[...,2:,:,:])
    channels = []
    for q in qs:
        tv = edge_tv(q, dim).movedim(dim-1, -1)
        channels.extend([tv[...,1:-1][take], tv[...,:-2][take], tv[...,2:][take]])
    return torch.stack(channels, 1).numpy(), truth[...,1:-1,:,:][take].numpy(), local[take].numpy()


def peak_rate(x):
    """Columns are aligned, previous and next TV. Split exact ties equally."""
    if not len(x):
        return None, None
    winner = x == x.max(1, keepdims=True)
    centre = x[:, :1]
    sides = x[:, 1:]
    return (winner[:,0] / winner.sum(1)).mean(), ((centre > sides) + .5*(centre == sides)).mean()


def rank_top(scores, budget):
    """One-based tie-averaged rank and inclusion probability for top k."""
    if not 0 < budget <= len(scores) or not np.isfinite(scores).all():
        raise ValueError('Expected finite scores and nonempty budget')
    order = np.argsort(scores, kind='stable')
    x = scores[order]
    start = np.r_[0, np.flatnonzero(x[1:] != x[:-1])+1]
    end = np.r_[start[1:], len(x)]
    rank = np.empty(len(x), np.float64)
    rank[order] = np.repeat((start+end+1)*.5, end-start)
    threshold = x[-budget]
    mass = (scores > threshold).astype(np.float64)
    tied = scores == threshold
    mass[tied] = (budget-mass.sum())/tied.sum()
    return rank, mass


def metric(rank, mass, positives, budget):
    n, p = len(rank), len(positives)
    tp = mass[positives].sum()
    auc = (rank[positives].sum()-p*(p+1)/2)/(p*(n-p)) if 0 < p < n else None
    return dict(interfaces=n, positive=p, prevalence=p/n, auroc=auc,
                budget=budget, expected_tp=tp, precision=tp/budget, recall=tp/p if p else None)


def report(scene, axis, scores, truth, local):
    n = len(scores)
    if not n:
        return
    if (scores.shape != (n, len(METHODS)*len(SHIFTS)) or truth.shape != (n, 2, len(TARGETS))
            or local.shape != truth.shape or np.any(local & ~truth)):
        raise ValueError('Unexpected interface dimensions')
    budget = max(1, n//10)
    positives = {(proxy, target): np.flatnonzero(truth[:, i, j])
                 for i, proxy in enumerate(('centre','seam')) for j, target in enumerate(TARGETS)}
    isolated = {(proxy, target): np.flatnonzero(local[:, i, j])
                for i, proxy in enumerate(('centre','seam')) for j, target in enumerate(TARGETS)}
    def output(method, shift, rank, mass):
        for (proxy, target), positive in positives.items():
            sites = isolated[proxy, target]
            peak = pairwise = None
            if shift == 'aligned' and method in METHODS:
                start = METHODS.index(method)*3
                peak, pairwise = peak_rate(scores[sites, start:start+3])
            yield dict(scene=scene, axis=axis, proxy=proxy, target=target, method=method, shift=shift,
                       **metric(rank, mass, positive, budget), isolated=len(sites),
                       isolated_peak_rate=peak, isolated_win_rate=pairwise)
    soft = {}
    for k, name in enumerate(METHODS):
        for j, shift in enumerate(SHIFTS):
            rank, mass = rank_top(scores[:, k*3+j], budget)
            yield from output(name, shift, rank, mass)
            if name == 'soft19':
                soft[shift] = rank
            elif name.startswith('plain_') and shift == 'aligned':
                for probe, teacher_rank in soft.items():
                    # Equivalent to averaging percentiles since supports are identical.
                    pair = rank_top(rank+teacher_rank, budget)
                    yield from output('rank_blend_'+name[-1], probe, *pair)


def load_students(pack, train, cache, directory, digest):
    meta = json.loads((directory/'run.json').read_text())
    if (meta['train'] != train or meta['args']['fold'] != 5 or
            Path(meta['args']['cache']).resolve() != cache.resolve() or
            meta['teacher_sha256'] != digest):
        raise ValueError('Teacher and student runs disagree')
    models = []
    for seed in (0,1):
        path = directory/f'Real_v106_plain_{seed}.pth'
        b.verify_fold(path, 5)
        model = b.RealV7BenchModel('Real_v106_plain', pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        if model.requires_prior:
            raise ValueError('Expected RGB-only plain student')
        models.append(model.eval())
    return models


@torch.inference_mode()
def collect(args):
    torch.set_num_threads(1)
    pack = b.input_cache(args.cache, mmap=True)
    train, dev = b.scene_split(pack['scenes'], 5)
    if (len(train) != 242 or set(train) & set(dev) or 'segs' in pack
            or b.D_STEP*GAP_BINS != 2. or b.DOWNSAMPLE != 16):
        raise ValueError('Expected aligned training RGB and the v10.6 grid')
    teacher, digest = city.load(args.teacher, train, pack['gt_paths'])
    models = load_students(pack, train, args.cache, args.models, digest)
    groups = defaultdict(list)
    for i in train:
        scene = pack['scenes'][i]
        feat = pack['feats'][i].float()
        plain = [maps(model, feat)['context'] for model in models]
        qs = maps_by_method(teacher[i], plain)
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != scene:
            raise ValueError('Unexpected frame identity')
        points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        with np.load(path, allow_pickle=False) as ref:
            gt = torch.from_numpy(ref['semantics'])
            visible = torch.from_numpy(ref['mask_camera'].astype(bool))
        centre = b.surface.first_hit(points, gt, visible, b.GRID_CFG)
        quadrants = b.surface.quadrant_hits(points, gt, visible, b.GRID_CFG)
        for dim, axis in [(2,'y'), (3,'x')]:
            data = trial(qs, centre, quadrants, dim)
            for key in (('all','xy'), ('all',axis), (scene,'xy')):
                groups[key].append(data)
    rows = []
    for (scene, axis), parts in groups.items():
        print('Scoring', scene, axis, flush=True)
        rows.extend(report(scene, axis, *(np.concatenate(x) for x in zip(*parts))))
    return rows


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = collect(args)
    with args.out.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote', len(rows), 'rows')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--teacher', type=Path, default=Path('work_dirs/v106_teacher.pt'))
    cli.add_argument('--cache', type=Path, default=Path('work_dirs/v86_rgb.pt'))
    cli.add_argument('--models', type=Path, default=Path('work_dirs/v106_geometry'))
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v110_edge_localization.csv'))
    run(cli.parse_args())
