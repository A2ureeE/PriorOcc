"""Cross-version extension of the v164 matched panel, controlling the raw target support.

Compare v147/open (three epochs) with v164/longer and v164/reflect (six).
Code and schedule changed across versions. Only v164/reflect vs v164/longer
is the same-code, same-update-budget comparison.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import outer_v167 as audit


src = audit.src
MODES = ('open', 'longer', 'reflect')
OLD = src.ROOT/'v147'
NEW = src.ROOT/'v164'


def bind(old, new):
    a, b = old['identity'], new['identity']
    shared = set(a)-{'mode', 'code'}
    src.check(a['mode'] == 'open' and b['mode'] in audit.ARMS, 'Wrong methods')
    src.check(set(b)-set(a) == {'initial_lr', 'order_sha256', 'epochs'} and
              all(a[k] == b[k] for k in shared), 'Different origins or recipe')
    src.check(len(old['training']) == 3 and len(new['training']) == 6 and
              all(rec['batches'] == 35 and rec['actual_samples'] == len(a['anchors'])
                  for logs in (old['training'], new['training']) for rec in logs), 'Unexpected duration')
    c, d = a['code'], b['code']
    src.check(all(c[k] == d[k] for k in ('v131_inputs.json', 'student_backbone.npz',
              'rgb_archive.py', 'eval_real_nuscenes_v7.py')), 'Unmatched inputs')
    return sorted(k for k in c if c[k] != d[k])


def inspect(artifact, root, name, target, hist):
    record = src.read(root/(name+'.json'))
    path = root/(name+'.npz')
    src.check(record['counts'] == src.sha(path), 'Changed replay archive')
    if root == OLD:
        src.check(record['sha256'] == artifact['sha256'] and
                  record['counts'] == artifact['archive'], 'Changed v147 input')
    else:
        src.check(record['sha256'] == artifact['weights'], 'Changed v164 input')
    with np.load(path, allow_pickle=False) as buf:
        grid, counts = buf['index'], buf['counts']
    audit.prior.verify_index(grid, counts, target, hist)
    return record, counts


def load():
    names, tokens, anchors = src.chronology(src.RAW)
    hist, _ = src.target_bank(src.RAW, names, tokens)
    verified = {(r['fold'], int(r['seed']), r['mode']): r for folder in
                ('v154_outer', 'v167_outer') for r in audit.read_table(src.ROOT/folder/'students.csv')}
    bank = {m: np.zeros((2, 6, 5, 18, 18), np.int64) for m in MODES}
    changes, records = [], []
    for fold in src.PAIRS:
        _, _, held, test = src.partition(names, anchors, fold)
        grid = src.expected_index(held, test)
        index = [src.SIX.index(names[i]) for i in grid[:, 0]]
        for seed in audit.SEEDS:
            baseline = None
            for m in MODES:
                root = OLD if m == 'open' else NEW
                item = verified[fold, seed, m]
                entry, cm = inspect(item, root, f'{fold}_{seed}_{m}', grid, hist)
                src.check((entry['identity']['fold'], entry['identity']['seed'],
                           entry['identity']['mode']) == (fold, seed, m), 'Swapped student')
                if m == 'open':
                    baseline = entry
                else:
                    changes.append(bind(baseline, entry))
                np.add.at(bank[m][seed], (index, grid[:, 2]), cm)
                records.append(dict(mode=m, fold=fold, seed=seed, weights=entry['sha256'],
                                    archive=entry['counts'], updates=int(item['updates']),
                                    seconds=sum(r['seconds'] for r in entry['training']),
                                    peak_mib=max(r['peak_mib'] for r in entry['training'])))
    src.check(len(changes) == 12 and all(d == changes[0] for d in changes), 'Unequal code changes')
    return bank, records, changes[0]


def contrasts(bank):
    rows = []
    for name, members in audit.subsets():
        where = [src.SIX.index(s) for s in members]
        stats = {}
        for m in MODES:
            for s in audit.SEEDS:
                stats[m, s] = audit.aggregate(bank[m][s, where].sum(0))[0]
            stats[m, 'mean'] = audit.averaging([stats[m, s] for s in audit.SEEDS])
        for s in (*audit.SEEDS, 'mean'):
            for mode, base in (('longer', 'open'), ('reflect', 'open'), ('reflect', 'longer')):
                delta = audit.difference(stats[mode, s], stats[base, s])
                rows.append(dict(subset=name, seed=s, mode=mode, base=base,
                            **{k: v for k, v in delta.items() if k.rsplit('_', 1)[0] in
                            ('miou', 'dynamic', 'small4', 'geo', 'no_truck', 'bus', 'truck',
                             'ped', 'car', 'no_big_pair', 'no_top_v147', 'f1', 'f2', 'f3', 'f4')}))
    return rows


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bank, models, changed = load()
    rows = contrasts(bank)
    ref = {(r['subset'], r['seed']): r for r in audit.read_table(audit.AUDIT/'contrasts.csv')}
    for row in rows:
        if row['base'] == 'longer':
            source = ref[row['subset'], str(row['seed'])]
            src.check(all(abs(row[k]-float(source[k])) < 1.e-10 for k in row
                          if k not in ('subset', 'seed', 'mode', 'base')), 'Control mismatch')
    elapsed = {m: sum(r['seconds'] for r in models if r['mode'] == m) for m in MODES}
    summary = dict(changed_shared_files=changed, time_seconds=elapsed, students=len(models),
                   causal_duration_effect_identified=False,
                   peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    src.check(not torch.cuda.is_initialized(), 'Unexpected GPU initialization')
    out.mkdir(parents=True, exist_ok=False)
    src.save(out/'contrasts.csv', rows)
    src.save(out/'models.csv', models)
    (out/'checks.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)
    for r in rows:
        if r['subset'] in ('all', 'separate_logs') and r['seed'] == 'mean':
            print(r['subset'], r['mode'], r['base'], *(round(r['miou_'+h], 6) for h in audit.ENDS))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=src.ROOT/'v167_duration')
    run(ap.parse_args().out)
