"""Split assignment log-odds into evidence for correct and crossed observations.

The report reads existing diagnostic arrays only. For v166 mean arms all
statistics refer to the latent conditional *before* flattening. The deployed
assignment in those arms is the independent reference by construction.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import quality_v170 as quality, check_v161 as audit

TOL = 1.e-6


def features(a, b, log_odds):
    """a and b are actual probabilities divided by retained class marginals."""
    if (not (a.shape == b.shape == log_odds.shape) or not np.isfinite(log_odds).all()
            or np.any((a <= 0) | (b <= 0) | ~np.isfinite(a) | ~np.isfinite(b))):
        raise ValueError('Need aligned positive probability ratios')
    first, second = np.log2(a), np.log2(b)
    correct = first+second
    odds = log_odds.astype(np.float64)/np.log(2.)
    swap = correct-odds
    orient = 1.-np.logaddexp(0., -log_odds.astype(np.float64))/np.log(2.)
    unordered = np.logaddexp2(correct, swap)-1.
    np.testing.assert_allclose(correct, unordered+orient, rtol=1.e-12, atol=1.e-12)
    return dict(log_odds_bits=odds, correct_bits=correct, swap_bits=swap,
                orientation_bits=orient, unordered_bits=unordered,
                win=log_odds > TOL, both_up=(first > TOL) & (second > TOL),
                both_down=(first < -TOL) & (second < -TOL), product_down=correct < -TOL)


def measure(f, use):
    take = use & f['win']
    row = dict(n=int(use.sum()), wins=int(take.sum()))
    for k in ('log_odds_bits', 'correct_bits', 'swap_bits', 'orientation_bits', 'unordered_bits'):
        row[k] = float(f[k][use].mean())
    for k in ('both_up', 'both_down', 'product_down'):
        row[k+'_among_wins'] = 100.*float(f[k][take].mean()) if take.any() else None
    return row


def observations(x, mode, seed, masks, train):
    ab, ba = quality.endpoints(x)
    live = x['plive']
    a, b = ab[:len(ab)//2], ba[:len(ba)//2]
    first, second = x['pc'][live], x['py'][live]
    models = [('original', 'hraw', 'podds')]
    if train:
        models += [('candidate', 'hshare', 'pshare')]
    elif mode in ('raymean', 'mean_nopair'):
        models = [('latent', 'hraw', 'podds')]
    for name, field, odds in models:
        def ratio(i):
            return x[field][i].astype(np.float64)/x['havg'][i]
        values = features(ratio(a), ratio(b), x[odds][live])
        for level, active in masks.items():
            if mode == 'before' and level == 'finetuned':
                continue
            selected = np.ones(len(a), dtype=bool) if level == 'own' else active[live]
            for cls in (-1, 2, 3, 4, 6, 7, 8, 10, 11, 13):
                keep = selected if cls == -1 else selected & ((first == cls) | (second == cls))
                if keep.any():
                    yield dict(mode=mode, seed=seed, stage=name, support=level,
                               label=audit.LABELS[cls] if cls >= 0 else 'all', **measure(values, keep))


def run(report, cache, out):
    info = json.loads((report/'manifest.json').read_text())
    train = info.get('scope') == 'training only'
    entries = info['origins'] if train else info['captures']
    files, masks = {}, dict(own=None)
    target = None
    for r in entries:
        mode, seed = r.get('mode', 'reflect'), r['seed']
        path = cache/f'{mode}_{seed}.npz'
        if (mode, seed) in files or sha256(path.read_bytes()).hexdigest() != r['cache' if not train else 'capture']:
            raise ValueError('Wrong capture provenance')
        files[mode, seed] = path
        with np.load(path, allow_pickle=False) as z:
            ids = np.stack([z[k] for k in ('pfm', 'pp', 'pn', 'pf', 'pc', 'py')])
            if target is not None and not np.array_equal(target, ids):
                raise ValueError('Mismatched pairs')
            target = ids
            live = z['plive']
            masks.setdefault('common', np.ones_like(live))
            masks['common'] &= live
            if not train and len(entries) > 4 and mode != 'before':
                masks.setdefault('finetuned', np.ones_like(live))
                masks['finetuned'] &= live
    if len(files) != (2 if train else 2*len(info['common'])):
        raise ValueError('Incomplete experiment')
    rows = []
    for (mode, seed), path in files.items():
        with np.load(path, allow_pickle=False) as z:
            rows.extend(observations(dict(z), mode, seed, masks, train))
    # Match equal seeds by exact stage, label and support.
    common = {}
    for r in rows:
        key = tuple(r[k] for k in ('mode', 'stage', 'support', 'label'))
        common.setdefault(key, {})[r['seed']] = r
    for pair in common.values():
        if set(pair) != {0, 1}:
            continue
        x, y = pair[0], pair[1]
        item = dict(x, seed='mean')
        for k in x:
            if k not in ('mode', 'stage', 'support', 'label', 'seed'):
                item[k] = .5*(x[k]+y[k]) if x[k] is not None and y[k] is not None else None
        rows.append(item)
        if item['label'] == 'all' and item['support'] in ('own', 'common'):
            print(item)
    audit.save(out, rows)


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('report', type=Path)
    ap.add_argument('--cache', type=Path, default=Path('work_dirs/v170_probe'))
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    run(args.report, args.cache, args.out)
