"""Current-image M1 evidence on three held training logs. Never for deployment."""
from argparse import ArgumentParser
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import link_v208 as link

transfer, frames, ar = link.intervene, link.points, link.ar
fp, check, digest = ar.fp, link.check, ar.digest
OUT = Path('experiment_reports/v208')


def sources():
    modules = (link, link.ref, link.ref.reg, link.images, link.folds, link.folds.old,
               link.folds.old.base, link.source, transfer, transfer.balance, link.measure, frames,
               frames.src, frames.src.check, ar, ar.core, ar.adapter, ar.b, ar.b.pv7, ar.b.surface,
               fp, fp.ego_motion, fp.tr.fc)
    files = [Path(__file__), ar.MANIFEST, link.folds.LOGS, link.folds.REFERENCE,
             link.images.CACHE/'inputs.json', *[Path(m.__file__) for m in modules]]
    return {str(f.resolve().relative_to(Path.cwd())): digest(f) for f in files}


def teacher_counts(ext, row):
    gt, mask = row['gt'][0], row['mask'][0]
    valid = mask & (gt < 18)
    return np.stack([torch.bincount(gt[valid].long()*18+z[valid].argmax(-1), minlength=324)
                     .reshape(18, 18).numpy() for z in ext[:2]])


def targets(row):
    selected = []
    for gt, mask in zip(row['gt'], row['mask']):
        ids = (mask & (gt < 18)).flatten().nonzero().flatten()
        selected.append((ids, gt.flatten()[ids].long()))
    return selected


def forecast(model, inputs, raw, previous, past_prob, tables, choice, clean, verify):
    """Class and occupied decisions at the five scoring times, fixed history."""
    pred = raw.float().softmax(-1).contiguous()
    pair = (past_prob[0], pred[0])
    if verify:
        full = model._predict(inputs, raw, previous)[0]
        direct = np.concatenate((full['occ_current'][None], full['occ_future']))
    decisions, matrices = [], []
    for k, (ids, y) in enumerate(choice):
        table = tables[k]
        classes, gate = [], []
        for block in ids.split(32768):
            votes = fp.query(pair, table, block)
            classes.append(model.head(votes, k)[:, :17].argmax(-1))
            gate.append(model.head.occupancy(votes, k).argmax(-1) != 17)
        out = torch.cat(classes), torch.cat(gate)
        decisions.append(out)
        if verify:
            result = out[0].masked_fill(~out[1], 17)
            check(torch.equal(result, torch.from_numpy(direct[k]).flatten()[ids].long()),
                  'Wrong selected forecast')
        matrices.append(frames.matrices(y, out, out if clean is None else clean[k]))
    return decisions, np.stack(matrices)


def counts(fold, seed):
    with np.load(link.folds.SCORED/f'{fold}_{seed}_reflect.npz', allow_pickle=False) as records:
        return {(i, k): m for (i, j, k), m in zip(records['index'], records['counts']) if j == i+k}


def check_history(row, past):
    check(bool(row['image_valid'][0]), 'Missing previous frame')
    if past is not None:
        for key in ('rgb', 'K', 's2e'):
            check(torch.equal(row[key][0], past[key][1]), 'History mismatch')


def one(model, history, inputs, ctx, index, ext, expected, verify):
    row = ctx.data.rows[index]
    if history is None:
        history = model._frame(inputs.previous, False)[0]
    state = link.current(model, inputs.current, ext)
    stats, support = link.diagnostics(ctx, index, inputs.current, state)
    choice = targets(row)
    past_prob = history.float().softmax(-1).contiguous()
    _, motion, first = next(inputs.observations(past_prob, past_prob, fp.ego_motion.extrapolate))
    check(not first, 'An anchor lacks usable past')
    tables = [fp.indices(motion, k, 200, 200, 'cpu') for k in range(5)]
    clean, matrices = None, []
    for name in transfer.MODES:
        raw = link.alternative(model, inputs.current, state, name)
        decisions, cm = forecast(model, inputs, raw, history, past_prob, tables, choice, clean,
                                 verify and name == 'clean')
        if name == 'clean':
            clean = decisions
        matrices.append(cm)
        del raw
    records = np.stack(matrices)
    original = np.stack([expected[index, k] for k in range(5)])
    check((records.sum(-1) == original.sum(-1)[None, :, None]).all()
          and state.probe.calls == len(transfer.MODES), 'Wrong masks or support')
    support['vs_gpu_l1_half'] = (np.abs(records[0, :, 0]-original).sum((1, 2))//2).tolist()
    return state.raw, stats, support, records


def iso():
    return datetime.now(timezone.utc).isoformat()


def save_scene(out, scene, details, cms, external, features):
    path = out/(scene+'.npz')
    with path.open('xb') as file:
        np.savez_compressed(file, current=np.array(external, np.int32), counts=np.array(cms, np.int32),
                            records=np.array(details['ids']), modes=np.array(transfer.MODES),
                            decisions=np.array(frames.KINDS))
    details['counts'] = digest(path)
    details['features'] = [dict(seed=k[0], task=k[1], mode=k[2], group=k[3], **v)
                           for k, v in sorted(features.items())]
    with (out/(scene+'.json')).open('x') as f:
        json.dump(details, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def compact(cms):
    a = np.stack(cms)[:, :, :, :, 0].sum(0)
    hits = a.diagonal(axis1=-2, axis2=-1)
    score = (100.*hits/(a.sum(-1)+a.sum(-2)-hits).clip(min=1))[..., :17].mean(-1).mean(0)
    return {name: [round(row[0], 4), round(row[1:].mean(), 4)] for name, row in zip(transfer.MODES, score)}


def measure_scene(args, ctx, fold, scene, models, refs, stage):
    ids = [i for i in ctx.data.ids if ctx.pack['scenes'][i] == scene]
    first = [ids[len(ids)*n//8] for n in (1, 3, 5, 7)]
    if args.smoke:
        ids = ids[:1]
    elif stage == 'pilot':
        ids = first
    else:
        ids = [i for i in ids if i not in first]
    check(len(ids) == len(set(ids)), 'Repeated observations')
    panel = scene+'_'+stage
    if args.resume and (args.out/(panel+'.json')).exists():
        prior = json.loads((args.out/(panel+'.json')).read_text())
        check(prior['ids'] == ids and prior['counts'] == digest(args.out/(panel+'.npz')),
              'Partially completed scene changed')
        print('Completed earlier', panel, flush=True)
        return
    rows, cms, external, previous = [], [], [], None
    pool = defaultdict(lambda: defaultdict(float))
    now = time.perf_counter()
    for j, idx in enumerate(ids):
        row = ctx.data.rows[idx]
        if j == 0 or ids[j-1]+1 != idx:
            histories = [None]*len(models)
            previous = None
        check_history(row, previous)
        previous = row
        inputs = ar.adapter.prepare_inputs(ar.stack([{k: row[k] for k in ar.adapter.INPUT_KEYS}]), 'cpu')
        ext = link.external(ctx, idx)
        external.append(teacher_counts(ext, row))
        records = []
        for seed, model in enumerate(models):
            current, stats, support, cm = one(model, histories[seed], inputs, ctx, idx, ext,
                                               refs[seed], j == 0 and seed == 0)
            histories[seed] = current
            records.append(cm)
            for z in stats:
                group = pool[seed, z.pop('task'), z.pop('mode'), z.pop('group')]
                for key, value in z.items():
                    group[key] += value
            rows.append(dict(index=idx, seed=seed, token=row['token'], **support))
        cms.append(np.stack(records))
        del ext
        if j == 0 or (j+1) % 4 == 0 or j+1 == len(ids):
            print(panel, j+1, len(ids), compact(cms), 'seconds', round(time.perf_counter()-now, 2),
                  'peak KiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    info = dict(scene=scene, fold=fold, ids=ids, log=ctx.logs[scene], rows=rows)
    save_scene(args.out, panel, info, cms, external, pool)


@torch.inference_mode()
def run(args):
    if (torch.cuda.is_available() or args.out.exists() != args.resume or (args.out/'manifest.json').exists()
            or (args.smoke or args.sample) and args.out == OUT):
        raise ValueError('New CPU-only output required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start, code = iso(), sources()
    ctx = link.setup()
    args.out.mkdir(parents=True, exist_ok=args.resume)
    stages = ('pilot',) if args.smoke or args.sample else ('pilot', 'remaining')
    initial = dict(files=code, teacher=ctx.teacher.signature, images=ctx.image,
                   smoke=args.smoke, sample=args.sample, split=ctx.plan,
                   student={f'{k}_{s}': digest(link.folds.MODELS/f'{k}_{s}_reflect.pt')
                            for k in ('A', 'B') for s in (0, 1)})
    plan_path = args.out/'protocol.json'
    if args.resume:
        check(json.loads(plan_path.read_text()) == initial, 'Protocol changed during replay')
    else:
        with plan_path.open('x') as f:
            json.dump(initial, f, indent=2, allow_nan=False)
            f.write('\n')
    identity = {}
    for stage, fold in ((stage, f) for stage in stages for f in ('A', 'B')):
        plan = ctx.plan[fold]
        models, states = zip(*(link.folds.frozen(fold, z, ctx.pack, ctx.data, plan, ctx.reference)
                               for z in ((0,) if args.smoke else (0, 1))))
        ref = [counts(fold, z) for z in range(len(models))]
        identity[fold] = states
        for scene in plan['test']:
            measure_scene(args, ctx, fold, scene, models, ref, stage)
            gc.collect()
        del models
    info = dict(argv=sys.argv, start=start, end=iso(), device='cpu', threads=1, smoke=args.smoke,
                sample=args.sample, history='original clean student', teacher=ctx.teacher.signature,
                external_order=['public', 'lidar'], seeds=identity, split=ctx.plan, images=ctx.image,
                files=code, torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                outputs={p.name: digest(p) for p in sorted(args.out.iterdir())})
    with (args.out/'manifest.json').open('x') as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=OUT)
    cli.add_argument('--resume', action='store_true')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--sample', action='store_true')
    run(cli.parse_args())
