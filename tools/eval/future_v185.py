"""Tighter future-only score caps and 3D tiling of the same exact labels."""
from argparse import ArgumentParser
import gc
import itertools
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import tight_v185 as tight

base, static, check = tight.base, tight.static, tight.check
LAYOUTS = tuple((x, y, z) for x, y, z in itertools.product((1, 2, 4, 8), (1, 2, 4, 8),
                (1, 2, 4, 8, 16)) if x*y*z in (32, 64))


def constants(head, directional):
    """Only k = 1::4. The k=0 head must NOT consume these bounds."""
    t = tight.constants(head)
    w, v = t['sw'][1:].reshape(4, 2, 2).unbind(2)
    rho = t['rho'][1:]
    near = torch.where(w >= v, 1., rho) if directional else rho
    far = torch.where(v >= w, 1., rho) if directional else rho
    g, s = t['g'][1:], t['s'][1:]
    t['lam'] = torch.maximum(near[:, :, None]*(g+s), far[:, :, None]*(g-s)).clamp_min(0).amax((0, 1))
    return t


def count_blocks(mask, shape):
    x, y, z = shape
    check(shape in LAYOUTS and mask.dtype == torch.bool, 'Unknown tile layout')
    grid = mask.reshape(200//x, x, 200//y, y, 16//z, z)
    return int(grid.all(dim=(1, 3, 5)).sum())


def probe(core, pair, tables, info, step, ids):
    check(1 <= step <= 4, 'Future bounds cannot be used for the current frame')
    batches = []
    for v in torch.arange(640000).split(32768):
        a, b = tables[v//16, :2].long().T*16+v%16
        ix = (a, b, v, v)
        active = torch.stack(ix, 1) >= 0
        prediction = core.head.decide(base.train.fp.query(pair, tables, v), step)
        flags = {}
        for config, (t, bank) in info.items():
            feat = torch.stack([p[i.clamp_min(0)]*(i>=0)[:, None]
                    for i, p in zip(ix, (bank[1], bank[0], bank[1], bank[0]))], 1)
            free, c, known = tight.certify(feat, t, active, step, 'jensen')
            check(not ((free & (prediction != 17)) | (known & (prediction != c))).any(),
                  'Future-only enclosure failed')
            flags.update(free=free)
            flags.update({config+'_merged': free | (known & static.static(c)),
                          config+'_wide': free | (known & (c >= 11) & (c <= 16)),
                          config+'_all': free | known})
        batches.append(torch.stack(list(flags.values())))
    final = dict(zip(flags, torch.cat(batches, 1)))
    check(not (final['future_all'] & ~final['direction_all']).any(), 'Directional cap got looser')
    rows = []
    for key, mask in final.items():
        layouts = {}
        if not key.startswith('future_'):
            for shape in LAYOUTS:
                layouts['x%dy%dz%d'%shape] = count_blocks(mask, shape)
        else:
            layouts = {'x%dy%dz%d'%s: -1 for s in LAYOUTS}
        rows.append(dict(**ids, mode=key, n=len(mask), hits=int(mask.sum()), **layouts))
    return rows


@torch.inference_mode()
def run(root, out):
    check(not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'Fresh CPU-only run expected')
    start = perf_counter()
    base.windows.worker_init(0)
    ds, _ = base.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    evidence = dict(index=ds.identity, students={}, inputs={}, lambdas={}, threshold=static.EPS,
                    torch=str(torch.__version__), code={p.name: base.file_hash(p) for p in (
                     Path(__file__), Path(tight.__file__), Path(static.__file__), Path(base.__file__),
                     Path(base.train.fp.__file__), Path(base.windows.__file__))})
    rows = []
    for seed in (0, 1):
        core, evidence['students'][seed] = base.source(ds, seed)
        params = {k: constants(core.head, k == 'direction') for k in ('future', 'direction')}
        evidence['lambdas'][seed] = {k: t['lam'].tolist() for k, t in params.items()}
        for i in base.anchors(ds):
            x, source = base.inputs(ds, i)
            check(evidence['inputs'].setdefault(ds.tokens[i], source) == source, 'Changed RGB')
            motion = base.train.fp.ego_motion.extrapolate(x.prev2cur[0], x.gaps[0], 'acceleration')
            pair = tuple(core._frame(frame, False)[0][0].softmax(-1).contiguous()
                         for frame in (x.previous, x.current))
            info = {key: (t, tuple(tight.describe(p.view(-1, 18), t) for p in pair))
                    for key, t in params.items()}
            for step in range(1, 5):
                tables = base.train.fp.indices(motion, step, 200, 200, 'cpu')
                new = probe(core, pair, tables, info, step, dict(seed=seed, scene=ds.scenes[i], step=step))
                rows.extend(new)
                print(seed, ds.scenes[i], step, [round(r['hits']/6400., 2) for r in new],
                      round(perf_counter()-start, 1), flush=True)
            del info, pair, x
        del core
        gc.collect()
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA access')
    evidence.update(seconds=perf_counter()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    totals = static.pooled(rows, 'mode')
    summary = []
    for r in totals:
        if r['mode'].startswith('future_'):
            continue
        for x, y, z in LAYOUTS:
            slots = x*y*z
            n = r['x%dy%dz%d'%(x, y, z)]
            summary.append(dict(mode=r['mode'], block=slots, x=x, y=y, z=z, fully_known=n,
                                coverage_pct=100.*n*slots/r['n']))
    base.save(out/'counts.csv', rows)
    base.save(out/'rates.csv', [dict(mode=r['mode'], n=r['n'], hits=r['hits'],
              pct=100.*r['hits']/r['n']) for r in totals])
    base.save(out/'tiles.csv', summary)
    (out/'sources.json').write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'experiment_reports/v185_future')
    run(**vars(parser.parse_args()))
