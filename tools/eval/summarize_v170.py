"""Reconcile pre-BEV first-hit evidence for two seeds, without fitting to labels.

Each available checkpoint must have its own complete CPU capture. All metrics
are scored in a seed before the seed scores are averaged. No unsupported depth
is imputed as a tie. 'latent' covers the student's factors before the v166 rule.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import probe_v170 as probe, surface_mass_v170 as mass, quality_v170 as quality

audit, cross = probe.cross.audit, probe.cross
LABELS, SCENES = audit.LABELS, audit.SCENES
IDS = [i for r in audit.CASES.values() for i in r]
REGION = np.full(max(IDS)+1, -1, np.int16)
for j, span in enumerate(audit.CASES.values()):
    REGION[list(span)] = j
FOCUS = (2, 3, 4, 6, 7, 8, 10, 11, 13)
HKEYS, PKEYS = ('hf', 'hp', 'hc', 'hd'), ('pfm', 'pp', 'pn', 'pf', 'pc', 'py')
EPS = 1.e-6
V7 = 'projects/mmdet3d_plugin/models/model_utils/priorocc_v7.py'
# The second version adds an optional at_sites branch. The CPU probe's
# accept callback is a plain function, so both versions execute the same call.
V7_VERSIONS = ('bf63082c7709a59883653a9435a06d022da033a91ce84443bb10275466583146',
               '4355cb5ce4d31d25232997f4ccce287ab56010af8be65455e8545d0dc6a6e9f2')


def verify_sources(saved, current):
    if saved == current:
        return
    if (set(saved) != set(current) or {k for k in saved if saved[k] != current[k]} != {V7}
            or {saved[V7], current[V7]} != set(V7_VERSIONS)):
        raise ValueError('Unverified source change between captures')


def replay_sites(cache, replays):
    """Compare all exact numeric fields for frame 39 across the two v7 sources."""
    rows = []
    for name in ('before', 'reflect'):
        for seed in (0, 1):
            full, retry = (folder/f'{name}_{seed}.npz' for folder in (cache, replays))
            a, b = (json.loads(p.with_suffix('.json').read_text()) for p in (full, retry))
            verify_sources(a['files'], b['files'])
            if (a['model'] != b['model'] or a['audit'][:1] != b['audit'] or a['audit'][0]['index'] != 39
                    or a['sha256'] != probe.ar.digest(full) or b['sha256'] != probe.ar.digest(retry)):
                raise ValueError('Mismatched first-frame comparison')
            with np.load(full, allow_pickle=False) as x, np.load(retry, allow_pickle=False) as y:
                if set(x) != set(y):
                    raise ValueError('Different evidence arrays')
                for key in x:
                    idx = x['hf' if key.startswith('h') else 'pfm'] == 39
                    if not np.array_equal(x[key][idx], y[key]):
                        raise ValueError('Changed evidence in '+key)
                rows.append(dict(mode=name, seed=seed, fields=len(x), hits=len(y['hf']), pairs=len(y['pfm']),
                                 original=a['files'][V7], current=b['files'][V7], replay=b['sha256']))
    return rows


def load(cache, names):
    """Check every target and every common-support mask before scoring."""
    paths, origins, shared = {}, [], {}
    gold, masks, info = {}, {}, {}
    files = probe.sources()
    for name in names:
        for seed in (0, 1):
            path = cache/f'{name}_{seed}.npz'
            source = path.with_suffix('.json')
            record = json.loads(source.read_text())
            meta = record['model']
            ckpt = probe.paths(name, seed)
            verify_sources(record['files'], files)
            if (record['mode'] != name or record['seed'] != seed
                    or record['threads'] != 1 or record['device'] != 'cpu'
                    or record['sha256'] != probe.ar.digest(path)
                    or meta != json.loads(ckpt.with_suffix('.json').read_text())
                    or meta['sha256'] != probe.ar.digest(ckpt)):
                raise ValueError('Changed evidence cache, runtime source or checkpoint')
            if name != 'before':
                cross.verify(meta, name, seed, shared)
            elif meta['mode'] != 'before' or meta['seed'] != seed or meta['epochs'] != 0:
                raise ValueError('Unexpected initial weights')
            target = [(r['index'], r['scene'], r['token'], r['labels']) for r in record['audit']]
            if ([i for i, *_ in target] != IDS or info.setdefault('targets', target) != target or
                    any(SCENES[REGION[i]] != scene for i, scene, *_ in target)):
                raise ValueError('Different development targets')
            for key in ('windows', 'spatial_origin', 'backbone_origin', 'route_origin'):
                if info.setdefault((seed, key), meta[key]) != meta[key]:
                    raise ValueError('Unmatched warm start')
            with np.load(path, allow_pickle=False) as data:
                for k in HKEYS+PKEYS:
                    x = data[k]
                    if k not in gold:
                        gold[k] = x
                    if not np.array_equal(x, gold[k]):
                        raise ValueError('Unmatched projected target '+k)
                for k in ('h', 'p'):
                    valid = data[k+'live']
                    if valid.dtype != bool or valid.shape != gold[k+'p'].shape:
                        raise ValueError('Unexpected selection mask')
                    masks.setdefault(k, np.ones_like(valid))
                    masks[k] &= valid
                    if name != 'before':
                        masks.setdefault(k+'fit', np.ones_like(valid))
                        masks[k+'fit'] &= valid
            paths[name, seed] = path
            rows = record['audit']
            origins.append(dict(mode=name, seed=seed, weights=meta['sha256'], cache=record['sha256'],
                                manifest=probe.ar.digest(source), files=record['files'], start=record['start'],
                                end=record['end'], peak_rss_kib=record['peak_rss_kib'],
                                max_class_error=max(a['class_error'] for a in rows),
                                sites=sum(a['accepted'] for a in rows),
                                tv=sum(a['moved'] for a in rows)/sum(a['mass'] for a in rows)))
    return paths, masks, origins, info['targets']


def orientation_score(margin):
    """Count an exact or near tie as half a success at the chance baseline."""
    return .5+.5*((margin > EPS).astype(float)-(margin < -EPS).astype(float))


def pair_keys(near, far, first, second):
    """Canonical unordered classes and exact, ordered camera-depth bins."""
    if (any(np.any((x < 0) | (x >= 17)) for x in (first, second))
            or np.any(first == second) or np.any(near >= far) or np.any(far >= 88) or np.any(near < 0)):
        raise ValueError('Expected two distinct labels and ordered depths')
    key = np.minimum(first, second).astype(np.int64)*17+np.maximum(first, second)
    return (key*88+near)*88+far


def matching(key, block, orientation, accuracy):
    """Constrain both class and depth identities, then forbid same-block matches.

    A. Expected accuracy if the orientation is drawn from another block in the
       same stratum. This explicitly retains the empirical far/near imbalance.
    B. Pair rows with all opposite orientations in other blocks. Each unordered
       edge contains one example of each orientation, so a fixed preference
       specific to these two classes and depths gets precisely 1/2 credit.
    """
    if (not (key.shape == block.shape == orientation.shape == accuracy.shape) or key.ndim != 1
            or orientation.dtype != bool or np.any(block < 0) or not len(key)):
        raise ValueError('Need aligned nonempty groups')
    _, g = np.unique(key, return_inverse=True)
    _, b = np.unique(g*(int(block.max())+1)+block, return_inverse=True)
    def outside(weights=None):
        return np.bincount(g, weights)[g]-np.bincount(b, weights)[b]
    count, positives = outside(), outside(orientation.astype(float))
    opposite = np.where(orientation, count-positives, positives)
    if np.any((opposite < 0) | (opposite > count)):
        raise ValueError('Incorrect matched support')
    flip = opposite/np.maximum(count, 1)
    expected = (1.-flip)*accuracy+flip*(1.-accuracy)
    return count > 0, expected, opposite.astype(np.int64)


def matched_ranking(key, block, orientation, odds):
    """Twice the wins of opposite-order comparisons outside this frame or scene.

    For the same two classes and depth bins, the true-orientation odds for
    one example plus those for its reversed mate cancel any fixed preference.
    Sum signs are computed by grouped integer ranks, without enumerating edges.
    """
    if not (key.shape == block.shape == orientation.shape == odds.shape) or not np.isfinite(odds).all():
        raise ValueError('Unaligned or nonfinite comparison')
    ordered = np.sort(odds)
    rank = np.searchsorted(ordered, odds)
    lo = np.searchsorted(ordered, -odds-EPS)
    hi = np.searchsorted(ordered, -odds+EPS, side='right')
    stride = len(ordered)+1

    def twice(group):
        code = group.astype(np.int64)*2
        table = np.sort((code+orientation)*stride+rank)
        offset = (code+(~orientation))*stride
        stop = np.searchsorted(table, offset+len(ordered))
        return 2*stop-np.searchsorted(table, offset+lo)-np.searchsorted(table, offset+hi)

    return twice(key)-twice(key.astype(np.int64)*(int(block.max())+1)+block)


def mean(x):
    return float(np.mean(x, dtype=np.float64)) if len(x) else None


def pct(x):
    return 100*mean(x) if len(x) else None


def total_iou(c, prediction):
    """Return all class IoUs and their macro average, zero on empty union."""
    cm = np.bincount(c.astype(np.int64)*17+prediction, minlength=289).reshape(17, 17)
    tp = cm.diagonal()
    scores = 100.*tp/np.maximum(1, cm.sum(0)+cm.sum(1)-tp)
    return np.r_[scores, scores.mean()]


def subsets(frame, first, second=None):
    """Hits use one label. A pair contributes once to each of its distinct classes."""
    for s in (-1, 0, 1, 2, 3):
        scene = 'all' if s == -1 else SCENES[s]
        take = np.arange(len(frame)) if s == -1 else np.flatnonzero(REGION[frame] == s)
        if not len(take):
            continue
        yield scene, -1, take
        for k in (range(17) if s == -1 else FOCUS):
            hit = first[take] == k
            if second is not None:
                hit |= second[take] == k
            if hit.any():
                yield scene, k, take[hit]


def support(data, name, kind, masks, full):
    yield 'all', np.ones_like(data[kind+'live'])
    yield 'own', data[kind+'live']
    yield 'common', masks[kind]
    if full and name != 'before':
        yield 'finetuned', masks[kind+'fit']


def header(mode, seed, support, scene, k, n, total):
    return dict(mode=mode, seed=seed, support=support, scene=scene,
                label=LABELS[k] if k >= 0 else 'all', n=n, total=total, coverage=100.*n/total)


def hit_rows(x, name, seed, masks, full):
    """Accuracy at all annotated first hits plus retained-condition diagnostics."""
    deployed = 'avg' if probe.protocol.DESIGN.get(name, (False,))[0] else 'raw'
    frame, pixel, c, d = [x[k] for k in HKEYS]
    ray = frame.astype(np.int64)*4224+pixel
    paired = np.isin(ray, np.unique(x['pfm'].astype(np.int64)*4224+x['pp']))
    diff = np.abs(x['hdepth'].astype(np.int16)-d)
    available = dict(support(x, name, 'h', masks, full))
    for level, use in available.items():
        retained = level != 'all'
        choices = ('class', 'avg_label', 'raw_label') if retained else ('class',)
        iou = {}
        for scene, k, idx in subsets(frame, c):
            sel = idx[use[idx]]
            if not len(sel):
                continue
            if k == -1:
                iou = {m: total_iou(c[sel], x['h'+m][sel]) for m in choices}
            # Distinguish all visible sites from those in genuinely multi-surface cells.
            for scope in (('all', 'paired_ray') if scene == 'all' else ('all',)):
                pick = sel if scope == 'all' else sel[paired[sel]]
                if not len(pick):
                    continue
                denom = len(idx) if scope == 'all' else int(paired[idx].sum())
                row = header(name, seed, level, scene, k, len(pick), denom)
                row.update(scope=scope, rays=len(np.unique(ray[pick])),
                           class_hit=pct(x['hclass'][pick] == c[pick]),
                           class_prob=pct(x['hprior'][pick]),
                           depth_hit=pct(diff[pick] == 0), depth_1bin=pct(diff[pick] <= 1),
                           depth_mae_m=.5*mean(diff[pick]), depth_prob=pct(x['hmass'][pick]),
                           class_iou=iou['class'][k] if scope == 'all' else None)
                for m in ('avg', 'raw', 'out'):
                    src = deployed if m == 'out' else m
                    row[m+'_hit'] = pct(x['h'+src+'_label'][pick] == c[pick]) if retained else None
                    row[m+'_iou'] = iou[src+'_label'][k] if retained and scope == 'all' else None
                    row[m+'_prob'] = pct(x['h'+src][pick]) if retained else None
                    if m != 'avg':
                        if retained:
                            winner = x['h'+src+'_label'][pick] == c[pick]
                            tied = x['havg_label'][pick] == c[pick]
                        row[m+'_fix'] = pct(winner & ~tied) if retained else None
                        row[m+'_harm'] = pct(tied & ~winner) if retained else None
                        ratio = (x['h'+src][pick].astype(np.float64)/x['havg'][pick]) if retained else None
                        row[m+'_bits'] = mean(np.log2(ratio)) if retained else None
                        # Fraction of the independent model's joint mass recovered or lost.
                        z = x['hmass'][pick].astype(np.float64)
                        row[m+'_mass_rel'] = (100.*np.dot(z, x['h'+src][pick]-x['havg'][pick])
                                             /np.dot(z, x['havg'][pick])) if retained else None
                yield row


def vehicle_rows(x, name, seed, masks, full):
    """Expose truck/bus/car confusion including discarded target depths."""
    delivered = 'avg' if probe.protocol.DESIGN.get(name, (False,))[0] else 'raw'
    branches = dict(anchor='hclass', avg='havg_label', latent='hraw_label', out='h'+delivered+'_label')
    for level, use in support(x, name, 'h', masks, full):
        if level == 'own':
            continue
        for k in (3, 4, 10):
            idx = np.flatnonzero((x['hc'] == k) & use)
            for region in (-1, 0, 1, 2, 3):
                pick = idx if region == -1 else idx[REGION[x['hf'][idx]] == region]
                if not len(pick):
                    continue
                for branch, key in branches.items():
                    counts = np.bincount(x[key][pick], minlength=256)
                    if counts[17:255].any():
                        raise ValueError('Unexpected conditional label')
                    yield dict(mode=name, seed=seed, support=level, branch=branch, label=LABELS[k],
                               scene='all' if region == -1 else SCENES[region], n=len(pick),
                               dropped=counts[255], **dict(zip(LABELS, counts[:17])))


def null_row(idx, credit, values):
    ok, expected, edges, *ranking = values
    pool = idx[ok[idx]]
    directed = int(edges[idx].sum())
    if directed % 2:
        raise ValueError('Same stratum must include both directions')
    if ranking and (np.any(ranking[0] < 0) or np.any(ranking[0] > 2*edges)):
        raise ValueError('Invalid opposite-order comparison')
    return dict(eligible=len(pool), observed=pct(credit[pool]), null=pct(expected[pool]),
                excess=pct(credit[pool]-expected[pool]), opposite=int((edges[idx] > 0).sum()),
                edges=directed//2, balanced=100.*np.dot(edges[idx], credit[idx])/directed if directed else None,
                ranking=50.*ranking[0][idx].sum()/directed if directed and ranking else None)


def pair_rows(x, name, seed, masks, full):
    flat = probe.protocol.DESIGN.get(name, (False,))[0]
    for level, use in support(x, name, 'p', masks, full):
        if not use.any():
            raise ValueError('No retained pair support')
        frame, pixel, near, far, first, second = [x[k][use] for k in PKEYS]
        ray = frame.astype(np.int64)*4224+pixel
        key = pair_keys(near, far, first, second)
        odds = x['podds'][use].astype(np.float64)
        if not np.isfinite(odds).all():
            raise ValueError('Invalid odds')
        signed = orientation_score(odds)
        bits = 1.-np.logaddexp(0., -odds)/np.log(2.)
        gap = x['pgap'][use]
        retained = level != 'all'
        refs = {block: (*matching(key, ids, first < second, signed),
                        matched_ranking(key, ids, first < second, odds))
                for block, ids in [('frame', frame), ('scene', REGION[frame])]}
        by_scene = {}
        for scene, k, idx in subsets(frame, first, second):
            if k == -1:
                by_scene[scene] = (np.ones_like(use) if scene == 'all'
                                   else REGION[x['pfm']] == SCENES.index(scene))
            denom = by_scene[scene]
            if k != -1:
                denom = denom & ((x['pc'] == k) | (x['py'] == k))
            r = header(name, seed, level, scene, k, len(idx), int(denom.sum()))
            ids, inv, counts = np.unique(ray[idx], return_inverse=True, return_counts=True)
            r.update(rays=len(ids), frames=len(np.unique(frame[idx])),
                     near_share=pct(first[idx] == k) if k != -1 else None, odds_win=pct(odds[idx] > EPS),
                     ties=pct(np.abs(odds[idx]) <= EPS), latent_acc=pct(signed[idx]),
                     ray_acc=pct(np.bincount(inv, signed[idx])/counts), latent_bits=mean(bits[idx]),
                     prob_win=pct(gap[idx] > EPS) if retained else None,
                     prob_tie=pct(np.abs(gap[idx]) <= EPS) if retained else None,
                     gap=pct(gap[idx]) if retained else None,
                     out_acc=(50. if flat else pct(signed[idx])) if retained else None,
                     out_bits=(0. if flat else mean(bits[idx])) if retained else None)
            if scene == 'all':
                for block, ref in refs.items():
                    yield 'matched', dict(**header(name, seed, level, scene, k, len(idx), int(denom.sum())),
                                          exclude_same=block, **null_row(idx, signed, ref))
            yield 'pairs', r

def score_pair(sets):
    keys = ('mode', 'support', 'scene', 'label', 'scope', 'exclude_same')
    grouped = defaultdict(dict)
    for row in sets:
        key = tuple(row.get(k) for k in keys)
        if row['seed'] in grouped[key]:
            raise ValueError('Duplicate row')
        grouped[key][row['seed']] = row
    result = []
    for pair in grouped.values():
        if set(pair) != {0, 1}:
            # Tiny subgroups can be wholly dropped from one seed's own support.
            if next(iter(pair.values()))['support'] != 'own':
                raise ValueError('Unmatched subgroup')
            continue
        r, s = pair[0], pair[1]
        item = dict(r, seed='mean')
        for k in r:
            if k not in keys and k != 'seed':
                item[k] = None if r[k] is None or s[k] is None else .5*(r[k]+s[k])
        result.append(item)
    return result


def contrasts(rows, full):
    """Subtract scores on identical support only, omitting unstable subgroups."""
    keys = ('support', 'scene', 'label', 'scope', 'exclude_same')
    grouped = defaultdict(dict)
    for r in rows:
        if (r['seed'] != 'mean' or r['scene'] != 'all' or r['support'] == 'own'
                or r.get('scope', 'all') != 'all'):
            continue
        group = tuple(r.get(k) for k in keys)
        grouped[group][r['mode']] = r
    weights = {'reflect_minus_before': dict(reflect=1, before=-1)}
    if full:
        weights.update({k: dict(zip(cross.ARMS, v)) for k, v in cross.WEIGHTS.items()})
    for group, arms in grouped.items():
        if len({(r['n'], r['total']) for r in arms.values()}) != 1:
            raise ValueError('Unequal denominators')
        base = next(iter(arms.values()))
        for name, w in weights.items():
            if not set(w).issubset(arms):
                continue
            rec = dict(name=name, **{k: base[k] for k in keys if k in base}, n=base['n'])
            for k in base:
                if k in keys or k in ('mode', 'seed', 'total', 'n', 'frames', 'rays', 'coverage',
                                     'positive', 'eligible', 'opposite', 'edges'):
                    continue
                rec[k] = (sum(v*arms[a][k] for a, v in w.items())
                          if all(arms[a][k] is not None for a in w) else None)
            yield rec


def run(args):
    names = ('before', *cross.ARMS) if args.full else ('before', 'reflect')
    out = args.out or Path('experiment_reports')/('v170' if args.full else 'v170_reference')
    if out.exists():
        raise FileExistsError(out)
    files, masks, origins, targets = load(args.cache, names)
    replays = replay_sites(args.cache, args.replay) if args.replay else []
    rows = defaultdict(list)
    for (mode, seed), file in files.items():
        with np.load(file, allow_pickle=False) as archive:
            x = dict(archive)
        if not all(np.isin(x[k], IDS).all() for k in ('hf', 'pfm')):
            raise ValueError('Out-of-split event')
        if not all(np.isfinite(v).all() for v in x.values()):
            raise ValueError('Nonfinite event data')
        rows['hits'].extend(hit_rows(x, mode, seed, masks, args.full))
        rows['vehicles'].extend(vehicle_rows(x, mode, seed, masks, args.full))
        rows['quality'].extend(quality.rows(x, mode, seed))
        for name, values in pair_rows(x, mode, seed, masks, args.full):
            rows[name].append(values)
        del x
        print(mode, seed, flush=True)
    tables = {}
    for k, data in rows.items():
        if k == 'quality':
            tables[k] = data+list(quality.means(data))
            continue
        if k == 'vehicles':
            tables[k] = data
            continue
        data.extend(score_pair(data))
        tables[k] = data
        tables[k+'_effects'] = list(contrasts(data, args.full))
    flat = {k for k, (avg, _) in probe.protocol.DESIGN.items() if avg}
    tables['mass'] = list(mass.study(files, flat, args.full))
    out.mkdir(parents=True)
    for k, data in tables.items():
        audit.save(out/(k+'.csv'), data)
    hashes = {f.name: probe.ar.digest(f) for f in sorted(out.iterdir())}
    info = dict(argv=sys.argv, date=probe.now(), score_code=probe.ar.digest(Path(__file__)),
                mass_code=probe.ar.digest(Path(mass.__file__)),
                quality_code=probe.ar.digest(Path(quality.__file__)),
                outputs=hashes, captures=origins, common=names,
                scorer_v7=probe.sources()[V7], accepted_v7_change=V7_VERSIONS, replays=replays,
                targets_sha256=sha256(json.dumps(targets).encode()).hexdigest(),
                hit_fields='Visible quadrant first hits. One row per supported quadrant.',
                pair_fields='Two visible quadrants with different labels and different depth bins.',
                levels={'all': 'All annotations. No imputation for discarded conditional outputs.',
                        'own': 'Both endpoints, or the one hit, live in this checkpoint.',
                        'common': 'Live in each seed of all named checkpoints including before.',
                        'finetuned': 'Full report only. Live in both seeds of the four trained arms.'},
                chance={'uniform_class_pct': 100/17, 'uniform_depth_pct': 100/88,
                        'association_pct': 50, 'independent_bits': 0, 'tie_tolerance': EPS})
    with (out/'manifest.json').open('x') as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write('\n')
    for r in tables['pairs']:
        if r['seed'] == 'mean' and r['label'] == r['scene'] == 'all' and r['support'] in ('all', 'common'):
            print(r['mode'], r['support'], 'pairs', int(r['n']), 'accuracy', round(r['latent_acc'], 3),
                  'bits', round(r['latent_bits'], 4))


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=probe.WORK)
    ap.add_argument('--out', type=Path)
    ap.add_argument('--replay', type=Path, help='Compare repeated first-frame captures of both references')
    ap.add_argument('--full', action='store_true', help='Also include the three v166 retrainings')
    run(ap.parse_args())
