"""Frozen v150 training-scene diagnostic of one uniform-floor pooling rule.

The proposed rule has no fitted parameter. Its shared mass is capped by the
existing live threshold. The script never runs this rule on development data.
No endpoint is selected or corrected using its label. No checkpoint is saved.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import probe_v170 as p

WORK = Path('work_dirs/v170_share')
BINS = 88


def share(q, mass, pixel, count):
    """Share only the uniform-depth part, conserving each ray/class total.

    All retained samples of the ordinary lift have mass >= 1/88, so this is
    the equally weighted average among retained bins. The explicit cap also
    handles diagnostic supports with smaller strictly positive masses.
    """
    if (q.ndim != 2 or q.shape[1] != 17 or mass.shape != (len(q),) or pixel.shape != mass.shape
            or pixel.dtype != torch.long or not q.is_floating_point() or not mass.is_floating_point()):
        raise ValueError('Expected 17-way rows, positive depths and global ray IDs')
    dtype = torch.promote_types(torch.promote_types(q.dtype, mass.dtype), torch.float32)
    q, mass = q.to(dtype), mass.to(dtype)
    u = mass.clamp_max(1./BINS)
    avg = p.protocol.audit.marginal(q, u, pixel, count)
    w = (u/mass)[:, None]
    return (1.-w)*q+w*avg


def ranks(prob, live):
    """Descending rank, resolving exact ties by the smaller depth index."""
    if prob.shape != live.shape or prob.ndim != 2 or live.dtype != torch.bool:
        raise ValueError('Expected aligned per-ray probabilities and support')
    def ordinal(x):
        ids = torch.argsort(x, dim=1, descending=True, stable=True)
        positions = torch.arange(1, x.size(1)+1, dtype=torch.long).expand_as(ids)
        return torch.empty_like(ids).scatter_(1, ids, positions)
    return ordinal(prob), ordinal(prob.masked_fill(~live, -1.))


def apply(x):
    """Compute the full candidate distribution before observing any targets."""
    lookup, raw = x['index'], x['raw']
    pixel, depth = torch.where(lookup >= 0)
    order = lookup[pixel, depth]
    if not torch.equal(torch.sort(order).values, torch.arange(len(raw))):
        raise ValueError('Live rows are not a bijection')
    pid = torch.empty_like(pixel).scatter_(0, order, pixel)
    prob = x['depth'][pixel, depth]
    mass = torch.empty_like(prob).scatter_(0, order, prob)
    n = len(lookup)
    if (mass <= 0).any() or not torch.equal(raw, x['actual']):
        raise ValueError('Use only the original frozen reflect student')
    new = share(raw, mass, pid, n)
    delta = mass.double()[:, None]*(new.double()-raw.double())
    error = float(delta.new_zeros(n, 17).index_add_(0, pid, delta).abs().max())
    if (not torch.isfinite(new).all() or new.min() < 0 or (new.sum(-1)-1.).abs().max() > 2.e-6
            or error > 1.e-6):
        raise ValueError('Invalid marginal-preserving intervention')
    # Almost all retained depths exceed the threshold. Check the simplified
    # uniform average implementation whenever that condition actually holds.
    if (mass >= 1./BINS).all():
        uniform = p.protocol.audit.marginal(raw, torch.ones_like(mass), pid, n)
        quick = raw+(uniform-raw)/(BINS*mass[:, None])
        torch.testing.assert_close(quick, new, atol=1.e-6, rtol=1.e-6)
    else:
        raise ValueError('The ordinary support must contain only >= uniform mass')
    return new, ranks(x['depth'], lookup >= 0), dict(class_error=error,
        moved=float(delta.abs().sum()*.5), mass=float(mass.double().sum()),
        accepted=len(pid), maximum_pool_gap=float((quick-new).abs().max()))


def score(x, new, rank, hits, pairs):
    row = p.pack_hits(x, hits)
    pix, d, c = row['hp'].long(), row['hd'].long(), row['hc'].long()
    idx = x['index'][pix, d]
    use = row['hlive']
    row['hall_rank'], row['hlive_rank'] = [r[pix, d].byte() for r in rank]
    row['hshare_label'] = torch.full_like(row['hraw_label'], 255)
    row['hshare_label'][use] = new[idx[use]].argmax(-1).byte()
    row['hshare'] = torch.zeros_like(row['hraw'])
    row['hshare'][use] = new[idx[use], c[use]]
    if (row['hshare'][use] <= 0).any():
        raise ValueError('Missing candidate probability')
    row.update(p.pack_pairs(x, pairs))
    pix, da, db, ca, cb = p.order(pairs).unbind(1)
    chosen = row['plive']
    a, b = x['index'][pix, da], x['index'][pix, db]
    margin, _ = p.swap(new, a[chosen], b[chosen], ca[chosen], cb[chosen])
    row['pshare'] = torch.zeros_like(row['podds'])
    row['pshare'][chosen] = margin.float()
    return row


def train_only():
    src = p.bench.input_cache(p.ar.BASE, mmap=True)
    pack = {k: src[k] for k in ('K', 's2e', 'scenes', 'gt_paths', 'has_prev')}
    del src
    fit, val = p.bench.scene_split(pack['scenes'], 5)
    data = p.ar.Windows(pack, 'train', verify=True)
    p.ar.geometry(pack, data)
    expected = {pack['scenes'][j] for j in fit}
    if (len(data.ids) != 206 or len(expected) != 6 or data.foreground is not None
            or expected & {pack['scenes'][j] for j in val}
            or set(data.ids) & set(val) or any(t not in fit for j in data.ids for t in range(j-2, j+5))):
        raise ValueError('Use complete training windows only')
    return pack, data, sorted(expected)


def evaluate(model, row):
    frame = p.ar.adapter.SpatialFrame(
        p.ar.adapter.normalize_views(row['rgb'][1:2], 'cpu'),
        p.ar.adapter.frustum(row['s2e'][1:2], row['K'][1:2], 'cpu'), None)
    raw = p.evidence(model, frame)
    new, rank, audit = apply(raw)
    # Only the present frame. No past or future label, depth target or teacher.
    _, pairs, hits = p.bench.surface.surface_targets(
        frame.points, row['gt'][0], row['mask'][0], p.bench.GRID_CFG, return_hits=True)
    return score(raw, new, rank, hits, pairs), audit


@torch.inference_mode()
def run(out):
    if torch.cuda.is_available():
        raise ValueError('Use CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    source = p.sources()
    source[Path(__file__).name] = p.ar.digest(Path(__file__))
    pack, data, expected = train_only()
    out.mkdir(parents=True, exist_ok=False)
    for seed in (0, 1):
        start = p.now()
        model, meta = p.frozen('reflect', seed)
        if sorted(meta['train_scenes']) != expected:
            raise ValueError('Student did not train on this split')
        records, logs = [], []
        for j, i in enumerate(data.ids):
            sample = data.rows[i]
            if sample['token'] != Path(pack['gt_paths'][i]).parent.name or pack['scenes'][i] not in expected:
                raise ValueError('Training support changed')
            values, report = evaluate(model, sample)
            values['hf'] = torch.full_like(values['hp'], i)
            values['pfm'] = torch.full_like(values['pp'], i)
            records.append(values)
            logs.append(dict(index=i, scene=pack['scenes'][i], token=sample['token'], **report))
            if (j+1) % 32 == 0:
                print(p.now(), 'train', seed, j+1, flush=True)
        target = out/f'reflect_{seed}.npz'
        with target.open('xb') as f:
            np.savez_compressed(f, **{k: torch.cat([r[k] for r in records]).numpy() for k in records[0]})
        info = dict(start=start, end=p.now(), argv=sys.argv, torch=str(torch.__version__), numpy=np.__version__,
                    files=source, seed=seed, input_sha256=meta['windows'], student_sha256=meta['sha256'],
                    cache_sha256=p.ar.digest(target), audit=logs, peak_rss_kib=resource.getrusage(
                        resource.RUSAGE_SELF).ru_maxrss)
        with target.with_suffix('.json').open('x') as f:
            json.dump(info, f, allow_nan=False, indent=2)
            f.write('\n')
        del records, model
        print(p.now(), 'done', target, flush=True)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=WORK)
    run(ap.parse_args().out)
