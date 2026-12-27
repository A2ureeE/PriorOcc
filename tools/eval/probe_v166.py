"""Verify all four training graphs on real, paired RGB windows without updating weights."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import train_matched_student as matched
from tools.eval import protocol_v166 as ablation

train = matched.train
bench = train.b
CELLS = {'reflect': (False, True), **ablation.DESIGN}


def digest(tensor):
    return hashlib.sha256(memoryview(tensor.detach().contiguous().numpy())).hexdigest()


def capture(records, batch, use_mean, original):
    """Wrap the actual projection, observing but never overwriting the tensors."""
    def observed(*args, **kwargs):
        rule = kwargs.get('live_transform')
        if rule is not (ablation.ray_mean if use_mean else None):
            raise ValueError('Wrong lift during current or cached history')

        def record(q, mass, pixel, count, column, columns):
            result = q if rule is None else rule(q, mass, pixel, count, column, columns)
            enabled = torch.is_grad_enabled()
            if any(t.requires_grad != enabled for t in (q, mass, result)):
                raise ValueError('Detached current tensor or leaking history gradient')
            with torch.no_grad():
                if (count != batch*6*704 or columns != batch*40000
                        or not torch.equal(pixel//(6*704), column//40000)
                        or int((pixel//704).unique().numel()) != batch*6):
                    raise ValueError('Wrong batch or camera support')
                delta = (result.double()-q.double())*mass.double()[:, None]
                totals = delta.new_zeros(count, 17).index_add_(0, pixel, delta)
                error = float(totals.abs().max())
                moved = float(delta.abs().sum()/(2.*mass.double().sum()))
                if error > 1.e-6 or (moved > 0) != use_mean:
                    raise ValueError('Unexpected mass change')
                row = dict(frame='current' if enabled else 'history', sites=len(q),
                           q=digest(q), depth=digest(mass), pixel=digest(pixel), out=digest(result),
                           max_error=error, moved=moved)
                records.append(row)
            if enabled:
                for name, tensor in (('grad_q', q), ('grad_out', result), ('grad_mass', mass)):
                    def measure(g, key=name):
                        if not torch.isfinite(g).all() or float(g.norm()) <= 0.:
                            raise ValueError('Invalid '+key)
                        row[key] = float(g.norm())
                    tensor.register_hook(measure)
            return result

        kwargs['live_transform'] = record
        return original(*args, **kwargs)
    return observed


def probe(origin, data, ids, seed, arm):
    use_mean, paired = CELLS[arm]
    ckpt, _, meta = origin
    torch.manual_seed(seed)
    factory = ablation.views.Student if arm == 'reflect' else ablation.Student
    model = factory(train.BASE_MODEL, train.ar.BACKBONE, samples=train.SAMPLES)
    model.spatial.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
    path = train.fp.PathHead.restore('fixed_flux', meta['routes']['fixed_flux'])
    model.head.load_state_dict(path.state_dict(), strict=True)
    model.weights.copy_(data.weights)
    model.projector = data
    model.train()
    if len(ids) > 1:
        # Limit host memory in this arithmetic probe. GPU training uses full encoder gradients.
        model.encoder.requires_grad_(False)
    model.configure(arm, seed)
    rows = []
    torch.manual_seed(631+seed)
    inputs = data.batch(ids)
    wrapper = capture(rows, len(ids), use_mean, bench.pv7.lift_compact_v7)
    with patch.object(bench.pv7, 'lift_compact_v7', wrapper):
        outcome = model.train_step(inputs)
        outcome['loss'].backward()
    if (len(rows) != 2 or [r['frame'] for r in rows] != ['history', 'current']
            or any(k not in rows[1] for k in ('grad_q', 'grad_out', 'grad_mass'))):
        raise ValueError('Expected history and differentiated current observations')
    norms = train.norms(model)
    if (not torch.isfinite(torch.tensor(norms)).all() or min(norms[int(len(ids) > 1):]) <= 0
            or any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)):
        raise ValueError('Missing or nonfinite parameter gradient')
    log = outcome['log_vars']
    if (('loss_pair' in log) != paired or log.get('loss_pair', 1.) <= 0
            or log.get('v166_mean', 0.) != use_mean or outcome['num_samples'] != len(ids)):
        raise ValueError('Wrong loss or batch')
    item = dict(seed=seed, mode=arm, ids=ids, encoder_gradient=len(ids) == 1,
                sites=rows, log=log, branch_norms=norms, final_rng=digest(torch.get_rng_state()))
    print(seed, len(ids), arm, log['loss'], rows[-1]['sites'], rows[-1]['max_error'],
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
    return item


def compare(block):
    """All four arms see bitwise-identical pre-lift evidence at the same initialization."""
    if set(block) != set(CELLS):
        raise ValueError('Incomplete paired trial')
    base = block['reflect']
    for rec in block.values():
        for k in ('final_rng', 'seed', 'ids'):
            if rec[k] != base[k]:
                raise ValueError('Training batch or random state changed')
        for r, ref in zip(rec['sites'], base['sites']):
            for k in ('q', 'depth', 'pixel'):
                if r[k] != ref[k]:
                    raise ValueError('Unmatched '+k)
        for k in ('loss_visible', 'loss_depth'):
            if rec['log'][k] != base['log'][k]:
                raise ValueError('Auxiliary supervision changed')
    for yes, no in [('reflect', 'nopair'), ('raymean', 'mean_nopair')]:
        a, b = block[yes], block[no]
        if (a['sites'] != b['sites'] or a['log']['loss_pair'] != base['log']['loss_pair']
                or a['branch_norms'][2:4] == b['branch_norms'][2:4]):
            raise ValueError('Pair term changed raw lift or had no effect on factor gradients')
        for k in ('loss_occ', 'loss_pvg', 'loss_ray', 'loss_temporal'):
            if a['log'][k] != b['log'][k]:
                raise ValueError('Unexpected effect from removing pair supervision')
        delta = a['log']['loss']-b['log']['loss']
        if abs(delta-a['log']['loss_pair']) > 3.e-6:
            raise ValueError('Total loss changed beyond explicit pair removal')
    if base['log']['loss_temporal'] == block['raymean']['log']['loss_temporal']:
        raise ValueError('No forecast effect from changed evidence')


def run(out, sizes, seeds):
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Use a fresh CPU-only output')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = datetime.now(timezone.utc).isoformat()
    _, origins, data, _ = matched.load_data()
    _, details = matched.setup('v166')
    rows = []
    for size in sizes:
        for seed in seeds:
            ids = train.batches(data.ids, seed, 0)[0][:size]
            trials = {}
            for arm in CELLS:
                item = probe(origins[seed], data, ids, seed, arm)
                trials[arm] = item
                rows.append(item)
                gc.collect()
            compare(trials)
    sources = [Path(__file__), train.ar.BACKBONE, train.ar.MANIFEST]
    for seed in seeds:
        sources.extend(origins[seed][:2])
    summary = dict(start=start, end=datetime.now(timezone.utc).isoformat(),
                   argv=sys.argv, torch=str(torch.__version__), device='cpu', threads=1,
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, protocol=details,
                   sha256={str(f): train.digest(f) for f in sources}, runs=rows)
    with out.open('x') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sizes', type=int, nargs='+', choices=(1, 4), default=[1, 4])
    parser.add_argument('--seeds', type=int, nargs='+', choices=(0, 1), default=[0, 1])
    args = parser.parse_args()
    run(args.out, args.sizes, args.seeds)
