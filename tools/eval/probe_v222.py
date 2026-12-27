"""Does paired teacher evidence help beyond its occupied gate and ray totals?

Current training images only. The student, projection and every comparison
share exactly the same active support. This measures possible local updates
at a common starting point and never fits or evaluates a new model.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import archive_v211 as cache, train_v196 as raster, check_coupling_v151 as support
from tools.eval import contrast_v222 as contrast, protocol_v214 as core
from tools.eval import capture_v192 as logs, summary_v208 as summary
from tools.eval.probe_v166 import digest as tensor_hash

ar, a, b = core.ar, core.transfer, core.b
require, digest = cache.require, ar.digest
OUT = Path('experiment_reports/v222')
ARMS = ('clean', *contrast.MODES)


def now():
    return datetime.now(timezone.utc).isoformat()


def setup(smoke):
    source = b.input_cache(ar.BASE, mmap=True)
    tr, _ = b.scene_split(source['scenes'], 5)
    models, signatures = [], []
    for seed in (0, 1):
        path, _, meta = core.views.train.origin(seed, source, tr)
        model = ar.core.CameraStudentCore(core.views.train.BASE_MODEL, ar.BACKBONE)
        model.spatial.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        models.append(model.spatial.eval())
        signatures.append(meta['sha256'])
    del model
    pack = {key: source[key] for key in ('gt_paths', 'scenes', 'has_prev', 'K', 's2e')}
    del source
    data = core.cam.Windows(pack, 'train', 'cubic_bgr')
    raster.check_inputs(data, pack, 'train', 'cubic_bgr', data.input_sha)
    core.attach(data, pack)
    table, fpn = cache.load('train')
    require(json.loads(core.REPORT.read_text())['trunk'] == digest(cache.REPORT), 'Wrong FPN source')
    locations = {t: i for i, t in enumerate(table['tokens'])}
    train_logs = logs.protocol()[0]
    plan = []
    for scene in sorted(train_logs):
        indices = [j for j in data.ids if pack['scenes'][j] == scene]
        for numerator in ((1,) if smoke else (1, 3, 5, 7)):
            i = indices[len(indices)*numerator//8]
            token = data.rows[i]['token']
            j = locations[token]
            require(table['scenes'][j] == scene and np.allclose(
                table['lidar'][j], data.rows[i]['s2e'][1].numpy(), rtol=1.e-5, atol=1.e-5),
                'Wrong frame or camera')
            plan.append(dict(scene=scene, log=train_logs[scene], index=i, token=token, fpn=j))
    require(len(plan) == len(set(item['index'] for item in plan)) == (6 if smoke else 24),
            'Invalid training plan')
    meta = dict(warm_start=signatures, supervision=data.teacher_sha256, raster=data.input_sha,
                fpn=digest(cache.REPORT), logs=digest(logs.LOGS), windows=digest(ar.MANIFEST))
    return models, data, fpn, plan, meta


def student(spatial, features, points, verify):
    with torch.no_grad():
        raw = spatial.depth_conv(features)
    layer = spatial.lifter
    dp, sv, alpha, u, v = layer.forward_marginal(raw[:, :a.D], raw[:, a.D:])
    joint = sv, alpha, u, v, layer
    with torch.no_grad():
        mass, pixel, _, depth = support.selected(points, dp, b.GRID_CFG)
        cam, local = pixel//a.HW, pixel%a.HW
        xyz = points.view(6, a.D, a.HW, 3)[cam, depth, local]
    q = layer.compute_live_joint_q(sv, None, alpha, u, v, cam, depth, pixel, local, a.D, a.HW)
    sites = a.Points(q, mass, pixel, a.COUNT, depth, xyz)
    if verify:
        from unittest.mock import patch
        capture = a.Capture()
        with torch.no_grad(), patch.object(spatial, 'live_transform', capture, create=True):
            output = spatial.forward_frame(features, None, points)
            require(torch.equal(dp, output[1]) and all(
                torch.equal(getattr(capture.sites, k), getattr(sites, k))
                for k in ('q', 'mass', 'pixel', 'depth', 'xyz')), 'Different real retained support')
    return joint, sites, dp, raw


def observations(points, row, sites):
    hd, hc = b.surface.quadrant_hits(points, row['gt'][0], row['mask'][0], b.GRID_CFG)
    index = torch.full((a.COUNT, a.D), -1, dtype=torch.long)
    index[sites.pixel, sites.depth] = torch.arange(len(sites.q))
    sel, px = (hc >= 0).nonzero(as_tuple=True)
    depths = hd[sel, px]
    labels = hc[sel, px]
    act = index[px, depths]
    kept = act >= 0
    same = hc.amax(0) == hc.masked_fill(hc < 0, 17).amin(0)
    pairs = b.surface.hit_pairs(hd, hc)
    p, da, db, ca, cb = pairs.unbind(1)
    pa, pb = index[p, da], index[p, db]
    both = (pa >= 0) & (pb >= 0)
    require(both.any() and kept.any(), 'Expected visible endpoints')
    gt = (act[kept], depths[kept], labels[kept], pa[both], pb[both], ca[both], cb[both])
    return gt, pairs, px, depths, same[px[kept]]


@torch.no_grad()
def score(q, gt, same):
    loc, _, label, i, j, c, d = gt
    active = q[loc].double()
    correct = q[loc, label].double()
    pos = q[i, c].double().log()+q[j, d].double().log()
    neg = q[i, d].double().log()+q[j, c].double().log()
    odds = pos-neg
    results = dict(first=len(label), pairs=len(i), swapped_nll=float(F.softplus(-odds).sum()),
                   wins=float(((odds > 2.e-6).double()+.5*(odds.abs() <= 2.e-6)).sum()),
                   margin=float(odds.sum()), paired_log=float(pos.sum()))
    masks = dict(all=torch.ones_like(same), same=same, mixed=~same, car=label == 4, ped=label == 7,
                 dynamic=torch.isin(label, torch.tensor([2, 3, 4, 5, 6, 7, 9, 10])))
    for key, use in masks.items():
        results[key+'_n'] = int(use.sum())
        results[key+'_correct'] = int((active.argmax(1)[use] == label[use]).sum())
        results[key+'_log'] = float(correct[use].log().sum())
        results[key+'_brier'] = float((1.-2.*correct[use]+active[use].square().sum(-1)).sum())
    return results


def evaluate(scene, row, spatial, features, teacher, first):
    points = ar.adapter.frustum(row['s2e'][None, 1], row['K'][None, 1], 'cpu')
    pack, sites, dp, raw = student(spatial, features, points, first)
    q = sites.q
    scores, _ = teacher.lookup([row['token']], sites)
    variants, metadata = contrast.targets(sites, scores)
    params = contrast.parameters(pack[-1])
    grads = {}
    # Derive every distillation target and parameter gradient before touching labels.
    for key, candidate in variants.items():
        grads[key], metadata[key]['loss'] = contrast.project_gradient(pack, sites, candidate, params)
    gt, pairs, px, depths, same = observations(points, row, sites)
    act, _, labels, *_ = gt
    endpoint = -q[act, labels].log().mean()
    pair = b.surface.pair_loss(pack, pairs, a.D, a.HW)
    depth = -dp.permute(0, 2, 3, 1).reshape(-1, a.D)[px, depths].log().mean()
    for key, objective in zip(contrast.TRUTH, (endpoint, pair, depth)):
        if key == 'depth':
            # The depth update shares U and V, but its own scale_d replaces
            # j_scale. Its component along j_scale is structurally zero.
            require(torch.autograd.grad(depth, params[-1], retain_graph=True,
                                        allow_unused=True)[0] is None, 'Unexpected shared gain')
            grads[key] = F.pad(contrast.gradient(objective, params[:-1]), (0, 1))
        else:
            grads[key] = contrast.gradient(objective, params)
    out = []
    for name, pred in dict(clean=q, **variants).items():
        out.append(dict(**scene, mode=name, **score(pred, gt, same)))
    stats = dict(**scene, n=len(q), pixel=tensor_hash(sites.pixel), q=tensor_hash(q),
                 teacher=tensor_hash(scores), first_count=len(px), pairs=len(pairs),
                 gain=float(pack[-1].j_scale.detach()),
                 grad_norm={k: float(g.norm()) for k, g in grads.items()}, targets=metadata)
    if first:
        stats['response'] = {k: contrast.marginal_response(pack, sites, dp, raw, grads[k], gt)
                             for k in contrast.MODES}
        for k in contrast.MODES:
            expected = float((grads[k]@grads['surface'])/grads[k].norm())
            measured = stats['response'][k]['surface_log']
            require(abs(expected-measured) < 5.e-4*(1.+abs(expected)),
                    'Finite-difference mismatch in log-score response')
    return out, stats, grads


def agreement(data):
    """Other-log means are equal-weighted by log, each with the same initial weights."""
    out = []
    for seed in (0, 1):
        records = [(key, val) for key, val in data if key['seed'] == seed]
        logs0 = sorted({key['log'] for key, _ in records})
        require(len(logs0) == 4, 'Unexpected log count')
        for info, values in records:
            other = [log for log in logs0 if log != info['log']]
            for name in (*contrast.MODES, *contrast.TRUTH):
                grad = values[name]
                past = [torch.stack([r[name] for key, r in records if key['log'] == log]).mean(0)
                        for log in other]
                for region, vector in (('own', grad), ('other_logs', torch.stack(past).mean(0))):
                    row = dict(**info, mode=name, donors=region, norm=float(vector.norm()))
                    for criterion in (*contrast.TRUTH, 'paired', 'flat'):
                        base = values[criterion]
                        row['cos_'+criterion] = contrast.cosine(vector, base)
                        row['descent_'+criterion] = float((vector@base)/vector.norm())
                    out.append(row)
    return out


def aggregate(rows, agreement_rows):
    data = []
    for seed in (0, 1):
        for mode in ARMS:
            selected = [r for r in rows if r['seed'] == seed and r['mode'] == mode]
            res = dict(seed=seed, mode=mode)
            for qty, n in [('wins', 'pairs'), ('margin', 'pairs'), ('swapped_nll', 'pairs'),
                           ('paired_log', 'pairs')]+[(group+'_'+metric, group+'_n')
                                                     for group in ('all', 'same', 'mixed', 'car', 'ped', 'dynamic')
                                                     for metric in ('correct', 'log', 'brier')]:
                total = sum(r[n] for r in selected)
                res[n] = total
                res[qty] = sum(r[qty] for r in selected)/total if total else None
            data.append(res)
    directions = []
    for mode in (*contrast.MODES, *contrast.TRUTH):
        for source in ('own', 'other_logs'):
            cases = [v for v in agreement_rows if v['mode'] == mode and v['donors'] == source]
            by = sorted({v['log'] for v in cases})
            for criterion in (*contrast.TRUTH, 'paired', 'flat'):
                item = dict(mode=mode, donors=source, target=criterion)
                for key in ('cos_', 'descent_'):
                    values = [np.mean([v[key+criterion] for v in cases if v['log'] == log]) for log in by]
                    item[key+'mean'] = np.mean(values)
                    item[key+'positive_logs'] = sum(v > 0 for v in values)
                    item[key+'positive_windows'] = sum(v[key+criterion] > 0 for v in cases)
                    for z in (0, 1):
                        item[key+'seed'+str(z)] = np.mean([np.mean(
                            [v[key+criterion] for v in cases if v['log'] == log and v['seed'] == z])
                            for log in by])
                directions.append(item)
    return data, directions


def main(args):
    if args.out.exists() or torch.cuda.is_available() or (args.smoke and args.out == OUT):
        raise ValueError('Use a new CPU-only output')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start = now()
    modules = (contrast, a, cache, cache.table, core, core.cam, b, b.pv7, b.pv6, b.surface, ar, ar.adapter,
               logs, summary, raster, support)
    files = {Path(m.__file__).name: digest(Path(m.__file__)) for m in modules}
    models, data, fpn, plan, meta = setup(args.smoke)
    result, measurements, vectors = [], [], []
    for j, item in enumerate(plan):
        row = data.rows[item['index']]
        for z, model in enumerate(models):
            key = dict(**item, seed=z)
            rows, scalar, grads = evaluate(key, row, model, fpn[item['fpn']], data.teacher214, j == 0)
            result.extend(rows)
            measurements.append(scalar)
            vectors.append((key, grads))
        gc.collect()
        print(j+1, item['scene'], item['index'], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              flush=True)
    align = agreement(vectors)
    pooled, gradients = aggregate(result, align)
    args.out.mkdir(parents=True)
    summary.write(args.out/'scores.csv.gz', result)
    summary.write(args.out/'directions.csv.gz', align)
    summary.write(args.out/'aggregate.csv', pooled)
    summary.write(args.out/'agreement.csv', gradients)
    report = dict(start=start, end=now(), torch=str(torch.__version__), argv=sys.argv, smoke=args.smoke,
                  sources=files, code=digest(Path(__file__)), device='cpu', threads=1,
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, archive=meta,
                  measurements=measurements, outputs={p.name: digest(p) for p in sorted(args.out.iterdir())})
    with (args.out/'checks.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--smoke', action='store_true')
    main(cli.parse_args())
