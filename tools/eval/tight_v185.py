"""One candidate and a provable scalar envelope for fixed_flux temporal readout."""
from argparse import ArgumentParser
import gc
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import static_v185 as static

base, check = static.base, static.check
MODES = ('global', 'secant', 'jensen')


def constants(head):
    t = static.constants(head)
    w, v = t['sw'].reshape(5, 2, 2).unbind(2)
    rho = (w+v)/(2.*(w*v).sqrt())
    g = head.agreement[:, :, head.groups[:17]]
    s = head.direction[:, :, head.groups[:17]]
    t.update(g=g, s=s, rho=rho, lam=(rho[:, :, None]*(g+s.abs()).clamp_min(0)).amax((0, 1)))
    check(torch.isfinite(t['lam'].exp()).all(), 'Unbounded exponential')
    return t


def envelope(x, t, mode, idx=None):
    """Per-source contribution cap. Pair weighting is applied downstream."""
    if mode not in MODES:
        raise ValueError('Unknown envelope')
    if mode == 'global':
        coeff = t['envelope']
        return x*(coeff if idx is None else coeff[idx])
    scale, lam = t['sb'], t['lam']
    if idx is not None:
        scale, lam = scale[idx], lam[idx]
    gain = 1.+x*lam.expm1() if mode == 'secant' else (x*lam).exp()
    return x*scale*gain


def describe(votes, t):
    """Keep three alternative competitor caps for comparison. Only one is required."""
    p = votes/votes.sum(-1, keepdim=True).clamp_min(1.e-8)
    score = p*t['gb']
    value, label = score[..., :17].max(-1)
    first = p.gather(-1, label[..., None]).squeeze(-1)
    gap = score[..., 17]-value
    caps = [envelope(p[..., :17], t, mode).scatter(-1, label[..., None], 0.).amax(-1)
            for mode in MODES]
    return torch.stack((label.to(first.dtype), first, gap, *caps), -1)


def lower_exp(x):
    """No transcendental at the query site. log(1+t) <= t for t > -1."""
    return (1.+x*.25).clamp_min(0.).square().square()


def certify(features, t, active, k, mode, eps=static.EPS):
    """Use only the candidate ID, its probability, the gate margin and one rival cap."""
    if (features.ndim != 3 or features.shape[1:] != (4, 3+len(MODES)) or active.dtype != torch.bool
            or active.shape != features.shape[:2] or mode not in MODES or eps < 0):
        raise ValueError('Invalid packed sources')
    label = features[:, :, 0].long()
    first, gap = features[:, :, 1], features[:, :, 2]
    cap = features[:, :, 3+MODES.index(mode)]
    c = label[:, 0]
    match = label == c[:, None]
    gate = t['gb'][label]*first
    free = (gap*t['gw'][k]).sum(1) > eps
    # For any nonmatching source the candidate probability is at least zero.
    occupied = ((-gap-gate*(~match))*t['gw'][k]).sum(1) > eps
    lo = first*match
    hi = torch.minimum(gate/t['gb'][c, None], cap/t['sb'][c, None])
    hi = torch.where(match, first, hi.clamp(0., 1.))
    possible = torch.maximum(cap, envelope(first, t, mode, label))
    competitor = torch.where(match, cap, possible)
    upper = (competitor*t['sw'][k]).sum(1)
    left = lo[:, ::2]-hi[:, 1::2]
    right = hi[:, ::2]-lo[:, 1::2]
    g, s = t['g'][k].T[c], t['s'][k].T[c]
    m = torch.minimum(g*left.abs()+s*left, g*right.abs()+s*right)
    m = torch.where((left <= 0) & (right >= 0), m.clamp_max(0), m)
    m = torch.where(active.view(-1, 2, 2).all(2), m, 0.)
    weight = (lo*t['sw'][k]).reshape(-1, 2, 2).sum(2)
    lower = t['sb'][c]*(weight*lower_exp(m)).sum(1)
    return free, c, occupied & (lower > upper+eps)


def tile_count(mask, height):
    """Number of fully certified 64-site tiles. Position order is XYZ and Z is contiguous."""
    if height not in (1, 2, 4, 8, 16) or mask.numel() % (16*(64//height)):
        raise ValueError('Expected whole XYZ tiles')
    return int(mask.reshape(-1, 64//height, 16//height, height).all(3).all(1).sum())


def readout(head, pair, t, table, info, k):
    batches = []
    for v in torch.arange(640000).split(32768):
        a, b = table[v//16, :2].long().T*16+v%16
        ids = (a, b, v, v)
        packed = torch.stack([bank[i.clamp_min(0)]*(i>=0)[:, None] for bank, i in
                              zip((info[1], info[0], info[1], info[0]), ids)], 1)
        active = torch.stack(ids, 1) >= 0
        actual = head.decide(base.train.fp.query(pair, table, v), k)
        flags = {}
        for mode in MODES:
            free, c, hit = certify(packed, t, active, k, mode)
            check(not ((free & (actual != 17)) | (hit & (actual != c))).any(), 'Unsafe bound')
            fixed = hit & static.static(c)
            flags.update(free=free)
            flags.update({mode+'_road': hit & (c == 11), mode+'_building': hit & (c == 15),
                          mode+'_static': fixed, mode+'_merged': free | fixed,
                          mode+'_wide': free | (hit & (c >= 11) & (c <= 16)),
                          mode+'_all': free | hit})
        batches.append(torch.stack(list(flags.values())))
    return dict(zip(flags, torch.cat(batches, 1)))


def summarize(flags, ids):
    rows, heights = [], []
    for name, mask in flags.items():
        tiles = {'tiles_z'+str(h): tile_count(mask, h) for h in (1, 2, 4, 8, 16)}
        rows.append(dict(**ids, mode=name, n=mask.numel(), hits=int(mask.sum()),
                         pillars=int(mask.view(-1, 16).all(1).sum()), **tiles))
    z_counts = {k: mask.view(-1, 16).sum(0).tolist() for k, mask in flags.items()}
    for z in range(16):
        heights.append(dict(**ids, z=z, n=len(mask)//16, **{k: v[z] for k, v in z_counts.items()}))
    return rows, heights


@torch.inference_mode()
def run(root, out):
    check(not out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'Fresh CPU-only run expected')
    start = perf_counter()
    base.windows.worker_init(0)
    ds, _ = base.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    info = dict(index=ds.identity, models={}, inputs={}, constants={}, threshold=static.EPS,
                torch=str(torch.__version__), code={p.name: base.file_hash(p) for p in (
                 Path(__file__), Path(static.__file__), Path(base.__file__),
                 Path(base.train.fp.__file__), Path(base.windows.__file__))})
    records, heights = [], []
    for seed in (0, 1):
        core, info['models'][seed] = base.source(ds, seed)
        t = constants(core.head)
        info['constants'][seed] = dict(rho=t['rho'].tolist(), lam=t['lam'].tolist())
        for i in base.anchors(ds):
            x, source = base.inputs(ds, i)
            check(info['inputs'].setdefault(ds.tokens[i], source) == source, 'Changed RGB')
            motion = base.train.fp.ego_motion.extrapolate(x.prev2cur[0], x.gaps[0], 'acceleration')
            pair = tuple(core._frame(frame, False)[0][0].softmax(-1).contiguous()
                         for frame in (x.previous, x.current))
            features = tuple(describe(u.view(-1, 18), t) for u in pair)
            for k in range(1, 5):
                table = base.train.fp.indices(motion, k, 200, 200, 'cpu')
                predicted = readout(core.head, pair, t, table, features, k)
                stats, layers = summarize(predicted, dict(seed=seed, scene=ds.scenes[i], step=k))
                records.extend(stats)
                heights.extend(layers)
                print(seed, ds.scenes[i], k, [round(100.*r['hits']/r['n'], 2) for r in stats
                      if r['mode'].endswith(('_static', '_merged'))], round(perf_counter()-start, 1), flush=True)
            del x, pair, features
        del core
        gc.collect()
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA access')
    info.update(seconds=perf_counter()-start, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    for name, data, key in (('counts', records, 'mode'), ('height', heights, 'z')):
        base.save(out/(name+'.csv'), data)
        base.save(out/(name+'_total.csv'), static.pooled(data, key))
    (out/'sources.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'experiment_reports/v185_tight')
    run(**vars(parser.parse_args()))
