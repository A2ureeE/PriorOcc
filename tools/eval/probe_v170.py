"""Read the actual 2D, depth and retained conditional outputs before the BEV reduction.

CPU FP32 on the four development scenes, using only the six current RGBs and
camera geometry. Each frozen student exposes compact diagnostics. Projections
of the camera-visible occupancy labels are created only after this computation.
No label, fitted correction, teacher or cached RGB feature enters the model.
"""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_coupling_v151 as check, summarize_v166 as cross
from tools.eval import protocol_v166 as protocol

ar, stream = check.ar, check.live
train, bench = stream.train, ar.b
VERSION = dict(before='v131', reflect='v150', **{k: 'v166' for k in protocol.DESIGN})
WORK = Path('work_dirs/v170_probe')
HW = 16*44


def dataset():
    src = bench.input_cache(ar.BASE, mmap=True)
    pack = {k: src[k] for k in ('K', 's2e', 'scenes', 'gt_paths', 'has_prev')}
    del src
    fit, val = bench.scene_split(pack['scenes'], 5)
    if (list(val) != [i for r in cross.audit.CASES.values() for i in r] or
            len(fit) != 242 or set(fit) & set(val) or
            {s: [i for i in val if pack['scenes'][i] == s] for s in cross.audit.SCENES}
            != {s: list(r) for s, r in cross.audit.CASES.items()}):
        raise ValueError('Unexpected development set')
    if json.loads(Path('experiment_reports/v131_audit.json').read_text())['input_manifest'] != ar.digest(ar.MANIFEST):
        raise ValueError('Wrong RGB archive')
    test = ar.Windows(pack, 'test', verify=True)
    ar.geometry(pack, test)
    if test.ids != list(val) or test.foreground is not None:
        raise ValueError('Wrong test inputs')
    return pack, test


def paths(name, seed):
    return Path('work_dirs')/(VERSION[name]+'_finetune')/name/f'student_{seed}.pt'


def frozen(name, seed):
    file = paths(name, seed)
    info = json.loads(file.with_suffix('.json').read_text())
    ref = json.loads(paths('reflect', seed).with_suffix('.json').read_text())
    shared = {}
    cross.verify(ref, 'reflect', seed, shared)
    if name != 'before':
        cross.verify(info, name, seed, shared)
    elif (info['mode'] != 'before' or info['seed'] != seed or info['epochs'] != 0 or info['training']):
        raise ValueError('Invalid initial student')
    fields = ('windows', 'model', 'batch', 'samples', 'fold', 'teacher', 'train_anchors',
              'train_scenes', 'backbone_origin', 'spatial_origin', 'route_origin', 'ego')
    if (any(info[k] != ref[k] for k in fields) or ref['windows'] != ar.digest(ar.MANIFEST)
            or ref['backbone_origin'] != ar.digest(ar.BACKBONE)
            or ref['spatial_origin'] != ar.digest(train.TRAIN/f'{train.BASE_MODEL}_{seed}.pth')
            or ref['route_origin'] != ar.digest(train.REFERENCE/f'{train.BASE_MODEL}_{seed}.json')):
        raise ValueError('Changed source')
    model = stream.load_core(file, info)
    mean = protocol.DESIGN.get(name, (False,))[0]
    if (model.training or model.projector is not None or model.spatial.requires_prior
            or getattr(model.spatial, 'live_transform', None) is not (protocol.ray_mean if mean else None)):
        raise ValueError('Invalid lift or attached teacher')
    if name == 'before':
        expected = torch.load(train.TRAIN/f'{train.BASE_MODEL}_{seed}.pth', map_location='cpu', weights_only=True)
        found = model.spatial.state_dict()
        if set(found) != set(expected) or any(not torch.equal(found[k], v) for k, v in expected.items()):
            raise ValueError('Initial spatial state differs from training source')
        source = train.new_model(train.BASE_MODEL).encoder.state_dict()
        weights = model.encoder.state_dict()
        if set(weights) != set(source) or any(not torch.equal(weights[k], v) for k, v in source.items()):
            raise ValueError('Initial encoder differs from training source')
    return model, info


class Captured(Exception):
    """Exit as soon as both the internal and actual delivered evidence are known."""


def evidence(model, frame):
    spatial = model.spatial
    rule = getattr(spatial, 'live_transform', None)
    orig = spatial.lifter.forward_marginal
    marginal, live = [], []

    def store(*args, **kwargs):
        result = orig(*args, **kwargs)
        marginal.append(result)
        return result

    def accept(q, mass, pixel, count, column, columns):
        actual = q if rule is None else rule(q, mass, pixel, count, column, columns)
        live.append((q, actual, mass, pixel, count, column, columns))
        raise Captured

    with patch.object(spatial.lifter, 'forward_marginal', store), patch.object(
            spatial, 'live_transform', accept, create=True):
        try:
            model._frame(frame, False)
        except Captured:
            pass
    if len(marginal) != 1 or len(live) != 1:
        raise ValueError('Missing marginal or actual lift')
    dp, anchor, _, u, v = marginal[0]
    raw, actual, mass, pixel, count, column, columns = live[0]
    weights, pix, col, depth = check.selected(frame.points, dp, bench.GRID_CFG)
    if (count != 6*HW or columns != 40000 or dp.shape != (6, 88, 16, 44) or
            not all(torch.equal(a, b) for a, b in ((weights, mass), (pixel, pix), (column, col)))):
        raise ValueError('Depth support reconstruction failed')
    # Compare with the v14.5 intervention on identical selected pixels.
    avg = check.op.intervene('ray', raw, mass, pixel, count, column, columns)
    if not torch.equal(actual, raw if rule is None else avg):
        raise ValueError('Restored rule did not produce the expected evidence')
    for x in (raw, avg, actual, dp.movedim(1, -1)):
        if (not torch.isfinite(x).all() or x.min() < 0 or (x.sum(-1)-1).abs().max() > 2.e-6):
            raise ValueError('Invalid probabilities')
    weighted = (raw.double()-avg.double())*mass.double()[:, None]
    error = float(weighted.new_zeros(count, 17).index_add_(0, pixel, weighted).abs().max())
    if error > 1.e-6:
        raise ValueError('Class totals changed when replacing conditionals')
    look = torch.full((count, 88), -1, dtype=torch.long)
    look[pixel, depth] = torch.arange(len(pixel))
    if (look >= 0).sum() != len(pixel):
        raise ValueError('Repeated depth')
    return dict(anchor=anchor.movedim(1, -1).reshape(-1, 17).softmax(-1),
                depth=dp.movedim(1, -1).reshape(-1, 88), u=u, v=v, gain=spatial.lifter.j_scale,
                raw=raw, avg=avg, actual=actual, index=look, mean=rule is not None,
                audit=dict(accepted=len(pixel), mass=float(mass.double().sum()),
                           moved=float(weighted.abs().sum()*.5), class_error=error))


def order(pairs):
    """Sort endpoints by depth, preserving the original quadrant-pair multiplicity."""
    p, d, e, c, f = pairs.unbind(1)
    if ((d == e).any() or (c == f).any() or (c < 0).any() or (f < 0).any()
            or (c >= 17).any() or (f >= 17).any()):
        raise ValueError('Expected distinct occupied endpoints')
    return torch.stack([p, d.minimum(e), d.maximum(e), torch.where(d < e, c, f),
                        torch.where(d < e, f, c)], 1)


def swap(q, a, b, c, f):
    """Assignment log-odds and the probability difference used in v15.3."""
    correct = torch.stack([q[a, c], q[b, f]], 1).double()
    wrong = torch.stack([q[a, f], q[b, c]], 1).double()
    if (correct <= 0).any() or (wrong <= 0).any():
        raise ValueError('Zero pair probability')
    return (correct.log()-wrong.log()).sum(1), (correct-wrong).mean(1)


def pack_pairs(x, pairs):
    p, da, db, ca, cb = order(pairs).unbind(1)
    a, b = x['index'][p, da], x['index'][p, db]
    live = (a >= 0) & (b >= 0)
    # This low-rank contrast is defined for all annotated pairs, including
    # discarded bins. Only the live subset could have reached the BEV.
    odds = bench.surface.assignment_margin(x['u'], x['v'], x['gain'], pairs, 88, HW)
    args = [v[live] for v in (a, b, ca, cb)]
    ref, diff = swap(x['raw'], *args)
    actual, _ = swap(x['actual'], *args)
    if not torch.isfinite(odds).all():
        raise ValueError('Nonfinite interaction')
    torch.testing.assert_close(ref, odds[live].double(), atol=3.e-5, rtol=1.e-6)
    if x['mean']:
        if actual.abs().sum() != 0:
            raise ValueError('Average rule must tie for every live pair')
    elif not torch.equal(ref, actual):
        raise ValueError('Unexpected delivered association')
    # Missing outputs are always masked by plive. Never count them as ties.
    gap = torch.zeros_like(odds)
    gap[live] = diff.float()
    return dict(pp=p.short(), pn=da.byte(), pf=db.byte(), pc=ca.byte(), py=cb.byte(),
                plive=live, podds=odds, pgap=gap)


def pack_hits(x, hits):
    d, c = hits
    k, p = torch.where(c >= 0)
    target, depth = c[k, p], d[k, p]
    idx = x['index'][p, depth]
    live = idx >= 0
    a, z = x['anchor'], x['depth']
    row = dict(hp=p.short(), hc=target.byte(), hd=depth.byte(), hlive=live,
               hclass=a.argmax(1)[p].byte(), hdepth=z.argmax(1)[p].byte(),
               hprior=a[p, target], hmass=z[p, depth])
    for name in ('raw', 'avg'):
        q = x[name]
        pred = torch.full_like(target, 255, dtype=torch.uint8)
        prob = torch.zeros_like(row['hprior'])
        pred[live] = q[idx[live]].argmax(-1).byte()
        prob[live] = q[idx[live], target[live]]
        if (prob[live] <= 0).any():
            raise ValueError('Invalid mass at a visible retained label')
        row['h'+name+'_label'] = pred
        row['h'+name] = prob
    return row


def evaluate(model, row, path):
    if set(row) != ar.adapter.INPUT_KEYS or row['token'] != path.parent.name:
        raise ValueError('Invalid development frame')
    current = ar.adapter.SpatialFrame(
        ar.adapter.normalize_views(row['rgb'][1:2], 'cpu'),
        ar.adapter.frustum(row['s2e'][1:2], row['K'][1:2], 'cpu'), None)
    output = evidence(model, current)
    # The first read of this frame's annotations. No annotation reaches evidence().
    with np.load(path, allow_pickle=False) as gt:
        _, pairs, hits = bench.surface.surface_targets(
            current.points, torch.from_numpy(gt['semantics']), torch.from_numpy(gt['mask_camera'].astype(bool)),
            bench.GRID_CFG, return_hits=True)
    return {**pack_pairs(output, pairs), **pack_hits(output, hits)}, output['audit']


def sources():
    modules = (check, check.op, bench, bench.surface, bench.pv7, bench.pv6, ar, ar.core, ar.adapter,
               stream, train, protocol, protocol.audit, cross)
    files = [Path(__file__), ar.MANIFEST, *(Path(m.__file__) for m in modules)]
    return {str(f.resolve().relative_to(Path.cwd())): ar.digest(f) for f in files}


def now():
    return datetime.now(timezone.utc).isoformat()


@torch.inference_mode()
def run(args):
    if torch.cuda.is_available() or len(set(args.modes)) != len(args.modes):
        raise ValueError('Use a CPU-only process and distinct arms')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    files = sources()
    pack, test = dataset()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.modes:
        for seed in (0, 1):
            info = args.out/f'{name}_{seed}.json'
            target = info.with_suffix('.npz')
            if info.exists() or target.exists():
                raise FileExistsError(target)
            start = now()
            model, meta = frozen(name, seed)
            print(start, name, seed, flush=True)
            rows, audit = [], []
            for j, i in enumerate(test.ids[:args.limit]):
                path = Path(pack['gt_paths'][i])
                values, stats = evaluate(model, test.rows[i], path)
                values['hf'] = torch.full_like(values['hp'], i)
                values['pfm'] = torch.full_like(values['pp'], i)
                rows.append(values)
                audit.append(dict(index=i, scene=pack['scenes'][i], token=path.parent.name,
                                  labels=ar.digest(path), **stats))
                if (j+1) % 32 == 0:
                    print(now(), name, seed, j+1, flush=True)
            with target.open('xb') as f:
                np.savez_compressed(f, **{k: torch.cat([r[k] for r in rows]).numpy() for k in rows[0]})
            record = dict(start=start, end=now(), argv=sys.argv, device='cpu', threads=torch.get_num_threads(),
                          torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                          peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, files=files,
                          mode=name, seed=seed, model=meta, sha256=ar.digest(target), audit=audit)
            with info.open('x') as f:
                json.dump(record, f, indent=2, allow_nan=False)
                f.write('\n')
            del model, rows
            print(now(), 'done', target, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=WORK)
    parser.add_argument('--modes', nargs='+', choices=tuple(VERSION), default=['before', 'reflect'])
    parser.add_argument('--limit', type=int, choices=range(1, 163), default=162, metavar='FRAMES')
    run(parser.parse_args())
