"""Low-rank oracle fits on the first pilot choice in each of three train logs.

No smoothing across cells, images or frames. Each point estimate is a
representation diagnostic. The same network cannot necessarily realize the
independently optimized factors, magnitudes, and marginal intercepts.
"""
from argparse import ArgumentParser
from collections import defaultdict
import gc
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import probe_v208 as probe, rank_v208 as rank, summary_v208 as summaries

link, ar, fp = probe.link, probe.ar, probe.fp
digest, check = ar.digest, probe.check
MODES = ('clean', 'pairing', *rank.FIT)


def verify_real(state, ext):
    q, mass, pixel, _, xyz = state.probe.original
    counts = torch.bincount(pixel, minlength=rank.transfer.COUNT)
    p = int(counts.argmax())
    mask = pixel == p
    at = mask.nonzero().flatten()
    i = int(at[0])
    xyz0 = xyz[i]
    x, y, z = [int(torch.floor((a+b)/.4)) for a, b in zip(xyz0, (40., 40., 1.))]
    raw = ext[0][x, y, z].double()
    exp = (raw-raw.max()).exp()
    r = (exp/exp.sum())[:17]
    torch.testing.assert_close(r, state.fields['public'][i], atol=1.e-12, rtol=1.e-12)
    w = mass[mask].double()
    w /= w.sum()
    totals = torch.stack([w@state.variants[k][mask].double() for k in MODES])
    err = float((totals-totals[:1]).abs().max())
    check(err < 2.e-6, 'Different per-cell class totals')
    return dict(chosen_pixel=p, depths=len(at), first_live=i, xyz=xyz0.tolist(), voxel=[x, y, z],
                teacher_gate=float(r.sum()), teacher_max_class=int(r.argmax()), old=totals[0].tolist(),
                max_marginal_error=err)


def one(ctx, row, ext, model, expected, snapshot):
    inputs = ar.adapter.prepare_inputs(ar.stack([{k: row[k] for k in ar.adapter.INPUT_KEYS}]), 'cpu')
    history = model._frame(inputs.previous, False)[0]
    state = link.current(model, inputs.current, ext)
    q, mass, pixel, depth, xyz = state.probe.original
    check(snapshot['current'] == link.tensor_hash(state.raw)
          and snapshot['selected'] == link.tensor_hash(pixel), 'Original pilot support changed')
    scores, info = rank.fits(q, state.variants['both'], mass, pixel, float(model.spatial.lifter.j_scale))
    state.variants = {name: state.variants[name] for name in MODES[:2]}
    state.variants.update(scores)
    info['manual'] = verify_real(state, ext)
    stats, support = link.measure.score(state.variants, state.live, state.table, state.probe.original, row,
                                        inputs.current, state.fields, state.valid)
    check(all(snapshot[k] == v for k, v in support.items()), 'Wrong endpoint, pair, or voxel support')
    choice = probe.targets(row)
    past = history.float().softmax(-1).contiguous()
    _, motion, first = next(inputs.observations(past, past, fp.ego_motion.extrapolate))
    check(not first, 'Missing history')
    tables = [fp.indices(motion, k, 200, 200, 'cpu') for k in range(5)]
    matrices, clean = [], None
    for j, key in enumerate(MODES):
        raw = link.alternative(model, inputs.current, state, key)
        decisions, cm = probe.forecast(model, inputs, raw, history, past, tables, choice, clean, False)
        if j == 0:
            clean = decisions
        if j < 2:
            check(np.array_equal(cm, expected[rank.transfer.MODES.index(key)]), 'Wrong pilot reconstruction')
        matrices.append(cm)
    return np.stack(matrices), [r for r in stats if r['task'] in ('first', 'site', 'pairs')], info


def reduce(matrices, records, diagnostics):
    banks = defaultdict(lambda: defaultdict(float))
    for row in records:
        if row['group'] != 'all':
            continue
        data = banks[row['seed'], row['mode'], row['task']]
        for key in ('n', 'hit', 'brier', 'correct', 'bits', 'swapped'):
            data[key] += row.get(key, 0.)
    s = summaries.metrics(matrices.sum(0)[:, :, :, 0])[0]
    energy = sum(x['target'] for x in diagnostics)
    rows = []
    for j, mode in enumerate(MODES):
        scores = dict(mode=mode)
        for k in ('miou', 'dynamic', 'car', 'ped', 'geo'):
            x = s[k][:, j]
            scores[k+'_current'] = x[:, 0].mean()
            scores[k+'_future'] = x[:, 1:].mean()
        for task in ('first', 'site', 'pairs'):
            for k in ('hit', 'bits') if task == 'pairs' else ('hit', 'bits', 'brier'):
                rows0 = [banks[z, mode, task] for z in (0, 1)]
                scores[task+'_'+k] = np.mean([r[k]/r['n'] for r in rows0])
        scores['residual_over_target'] = sum(r['changed' if j == 0 else mode] for r in diagnostics)/energy \
            if mode != 'pairing' else 0.
        rows.append(scores)
    return rows


@torch.inference_mode()
def run(out):
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Require a new CPU-only output')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    start, ctx = probe.iso(), link.setup()
    base = json.loads((probe.OUT/'protocol.json').read_text())
    check(base['teacher'] == ctx.teacher.signature and base['files'] == probe.sources()
          and base['images'] == ctx.image and base['split'] == ctx.plan, 'Changed main protocol')
    files = [Path(__file__), Path(rank.__file__), Path(summaries.__file__), probe.OUT/'protocol.json']
    records, stats, matrices = [], [], []
    for fold, plan in ctx.plan.items():
        if not plan['test']:
            continue
        models = [link.folds.frozen(fold, s, ctx.pack, ctx.data, plan, ctx.reference) for s in (0, 1)]
        for scene in plan['test']:
            source = probe.OUT/(scene+'_pilot.json')
            files.extend([source, source.with_suffix('.npz')])
            pilot = json.loads(source.read_text())
            ids = [i for i in ctx.data.ids if ctx.pack['scenes'][i] == scene]
            i = ids[len(ids)//8]
            check(pilot['ids'][0] == i and pilot['counts'] == digest(source.with_suffix('.npz')),
                  'Expected the first pilot observation')
            with np.load(source.with_suffix('.npz'), allow_pickle=False) as table:
                expected = table['counts'][0]
            row = ctx.data.rows[i]
            ext = link.external(ctx, i)
            rows = []
            for seed, (model, meta) in enumerate(models):
                old = pilot['rows'][seed]
                check(old['seed'] == seed and old['index'] == i and old['token'] == row['token']
                      and meta['model'] == base['student'][f'{fold}_{seed}'], 'Unpaired prediction')
                cm, features, details = one(ctx, row, ext, model, expected[seed], old)
                rows.append(cm)
                stats.append(dict(scene=scene, index=i, seed=seed, **details))
                records.extend(dict(scene=scene, index=i, seed=seed, **r) for r in features)
                print(scene, seed, 'residual rank2', details['rank2']/details['target'],
                      'beyond bound', details['exceeds']/details['multiple'], flush=True)
            matrices.append(np.stack(rows))
            del ext
            gc.collect()
        del models
    check(len(stats) == 6 and len(matrices) == 3, 'Wrong pilot subset')
    out.mkdir(parents=True)
    matrix = np.stack(matrices)
    rows = reduce(matrix, records, stats)
    with (out/'counts.npz').open('xb') as f:
        np.savez_compressed(f, counts=matrix.astype(np.int32), modes=np.array(MODES),
                            decisions=np.array(probe.frames.KINDS),
                            indices=np.array([r['index'] for r in stats[::2]]))
    summaries.write(out/'features.csv.gz', records)
    summaries.write(out/'summary.csv', rows)
    report = dict(start=start, end=probe.iso(), argv=sys.argv, device='cpu', threads=1,
                  inputs={str(p): digest(p) for p in files}, diagnostics=stats,
                  rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  outputs={p.name: digest(p) for p in sorted(out.iterdir())})
    with (out/'checks.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    for r in rows:
        print(r['mode'], r['miou_current'], r['miou_future'], r['first_hit'])


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=Path('experiment_reports/v208_rank'))
    run(cli.parse_args().out)
