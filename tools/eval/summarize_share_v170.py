"""Summarize the single, pre-specified shared-floor diagnostic on fitting scenes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import share_v170 as rule, summarize_v170 as ref

FITTING = tuple('scene-'+k for k in ('0061', '0655', '0757', '1077', '1094', '1100'))
RANKS = ('1', '2', '3-4', '5-8', '9-16', '>16')


def per_hit(x, region, seed):
    layout = ref.mass.strata(x['hf'], x['hp'], x['hc'], x['pfm'], x['pp'])
    use = x['hlive']
    cls, values = ref.quality.pack(x, use)
    new = x['hshare'][use].astype(np.float64)
    raw = x['hraw'][use].astype(np.float64)
    avg = x['havg'][use].astype(np.float64)
    if (np.any(new <= 0) or np.any(x['hall_rank'][use] < x['hlive_rank'][use])
            or np.any((x['hall_rank'] == 1) != (x['hdepth'] == x['hd']))):
        raise ValueError('Missing positive truth probability or inconsistent ranks')
    values.pop('bits')
    values.pop('delta')
    values.update(raw_bits=np.log2(raw), candidate_bits=np.log2(new), avg_bits=np.log2(avg),
                  gain_bits=np.log2(new/raw), candidate_hit=x['hshare_label'][use] == cls,
                  candidate_prob=new, candidate_mass=new*values['depth_prob'],
                  change_mass=values['depth_prob']*(new-raw))
    n = len(use)
    thresholds = (1, 2, 4, 8, 16)
    conditions = [('pool', ('all',), np.zeros(n, np.int8)),
                  ('rank_all', RANKS, np.searchsorted(thresholds, x['hall_rank'])),
                  ('rank_live', RANKS, np.searchsorted(thresholds, x['hlive_rank'])),
                  ('scene', FITTING, region[x['hf']]),
                  *[b for b in ref.quality.buckets(x) if b[0] != 'depth_rank']]
    for axis, names, group in conditions:
        yield from ref.quality.reduce('reflect', seed, cls, layout[use], axis, names, group[use], values)


def pair_score(x, region, seed):
    live = x['plive']
    for i, scene in enumerate(('all', *FITTING)):
        idx = live if i == 0 else live & (region[x['pfm']] == i-1)
        row = dict(mode='reflect', seed=seed, scope='paired_ray', label='all',
                   axis='scene', bucket=scene, n=int(idx.sum()))
        for key, name in (('podds', 'raw'), ('pshare', 'candidate')):
            odds = x[key][idx].astype(np.float64)
            row[name+'_acc'] = ref.pct(ref.orientation_score(odds))
            row[name+'_bits'] = ref.mean(1.-np.logaddexp(0., -odds)/np.log(2.))
        yield row


def run(cache, out):
    if out.exists():
        raise FileExistsError(out)
    records, pair, origins = [], [], []
    common = {}
    for seed in (0, 1):
        file = cache/f'reflect_{seed}.npz'
        source = file.with_suffix('.json')
        info = json.loads(source.read_text())
        events = [(r['index'], r['scene'], r['token']) for r in info['audit']]
        code = rule.p.sources()
        code[Path(rule.__file__).name] = rule.p.ar.digest(Path(rule.__file__))
        if (info['seed'] != seed or info['files'] != code or info['cache_sha256'] != rule.p.ar.digest(file)
                or info['student_sha256'] != rule.p.ar.digest(rule.p.paths('reflect', seed))
                or info['input_sha256'] != rule.p.ar.digest(rule.p.ar.MANIFEST)
                or common.setdefault('events', events) != events or len(events) != 206
                or len(set(i for i, _, _ in events)) != 206 or {s for _, s, _ in events} != set(FITTING)
                or any(i in ref.IDS for i, _, _ in events)):
            raise ValueError('Unmatched training captures')
        with np.load(file, allow_pickle=False) as data:
            x = dict(data)
        for key in (*ref.HKEYS, *ref.PKEYS):
            if not np.array_equal(x[key], common.setdefault(key, x[key])):
                raise ValueError('Unequal training annotations')
        region = np.full(max(i for i, _, _ in events)+1, -1, np.int8)
        for i, s, _ in events:
            region[i] = FITTING.index(s)
        if (np.any(region[x['hf']] < 0) or np.any(region[x['pfm']] < 0)
                or any(not np.isfinite(v).all() for v in x.values())):
            raise ValueError('Invalid training target')
        records.extend(per_hit(x, region, seed))
        pair.extend(pair_score(x, region, seed))
        logs = info['audit']
        origins.append(dict(seed=seed, checkpoint=info['student_sha256'], windows=info['input_sha256'],
                            capture=info['cache_sha256'], metadata=rule.p.ar.digest(source), code=code,
                            start=info['start'], end=info['end'], peak_rss_kib=info['peak_rss_kib'],
                            hits=len(x['hf']), paired=len(x['pfm']), retained=int(x['hlive'].sum()),
                            paired_retained=int(x['plive'].sum()),
                            error=max(e['class_error'] for e in logs),
                            simplified_max_error=max(e['maximum_pool_gap'] for e in logs),
                            moved=sum(e['moved'] for e in logs)/sum(e['mass'] for e in logs)))
        del x
    out.mkdir(parents=True)
    means = list(ref.quality.means(records))
    ref.audit.save(out/'hits.csv', records+means)
    ref.audit.save(out/'pairs.csv', pair+list(ref.quality.means(pair)))
    meta = dict(argv=sys.argv, training_scenes=FITTING, windows=206, scope='training only',
                rule='uniform floor 1/88 shared on the existing retained depths', origins=origins,
                scorer=rule.p.ar.digest(Path(__file__)), quality=rule.p.ar.digest(Path(ref.quality.__file__)),
                support=rule.p.ar.digest(Path(ref.mass.__file__)), pairing=rule.p.ar.digest(Path(ref.__file__)),
                outputs={f.name: rule.p.ar.digest(f) for f in sorted(out.iterdir())})
    with (out/'manifest.json').open('x') as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write('\n')
    for r in means:
        if r['scope'] == r['label'] == 'all' and r['axis'] in ('pool', 'rank_live', 'scene'):
            print(r['axis'], r['bucket'], r['n'], r['gain_bits'],
                  r['candidate_hit']-r['raw_hit'], r['change_mass'])


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=rule.WORK)
    ap.add_argument('--out', type=Path, default=Path('experiment_reports/v170_share'))
    args = ap.parse_args()
    run(args.cache, args.out)
