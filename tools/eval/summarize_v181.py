"""Independent NumPy audit of the label-leaking v181 current-3D controls."""
from argparse import ArgumentParser
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import check_v161 as audit


MODES = ('clean', 'marginal', 'pairing', 'both')
KINDS = ('joint', 'clean_gate', 'clean_class', 'gt_gate')
SIGNS = dict(marginal_only=(-1, 1, 0, 0), pairing_only=(-1, 0, 1, 0),
             pairing_after_marginal=(0, -1, 0, 1), marginal_after_pairing=(0, 0, -1, 1),
             interaction=(1, -1, -1, 1), marginal_main=(-.5, .5, -.5, .5),
             pairing_main=(-.5, -.5, .5, .5), combined=(-1, 0, 0, 1))
BASE = Path('experiment_reports/v150/reflect')
UPSTREAM = Path('experiment_reports/v170_reference')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def expect(test, message):
    if not test:
        raise ValueError(message)


def read_matrix(path, seed, indices):
    out = np.empty((len(indices), 4, 4, 18, 18), np.int64)
    with gzip.open(path, 'rt') as f:
        rows = csv.reader(f)
        fields = ['seed', 'index', 'mode', 'kind']+[f'gt{i}_pred{j}' for i in range(18) for j in range(18)]
        expect(next(rows, []) == fields, 'Unexpected count columns')
        for j, i in enumerate(indices):
            for a, mode in enumerate(MODES):
                for b, kind in enumerate(KINDS):
                    row = next(rows, [])
                    expect(row[:4] == [str(seed), str(i), mode, kind], 'Mismatched count identity')
                    out[j, a, b] = np.array(row[4:], np.int64).reshape(18, 18)
        expect(next(rows, None) is None, 'Trailing observations')
    return out


def check_matrix(cm, gpu):
    """Check all site counts and gate identities for each frame."""
    if cm.shape != (len(gpu), 4, 4, 18, 18) or cm.min() < 0:
        raise ValueError('Unexpected count dimensions')
    expect((cm.sum(-1) == gpu[:, None, None].sum(-1)).all(), 'GT histogram mismatch')
    expect((cm[:, :1, :3] == cm[:, :1, :1]).all(), 'Clean geometry or class control')
    expect((cm[:, :, 1, :, 17] == cm[:, :1, 0, :, 17]).all(), 'Clean gate changed')
    expect((cm[:, :, 2, :, 17] == cm[:, :, 0, :, 17]).all(), 'Changed gate not preserved')
    expect(not cm[:, :, 3, 17, :17].any() and not cm[:, :, 3, :17, 17].any(),
           'GT geometry was not held fixed')
    for visible, semantic in ((0, slice(None)), (1, slice(None)), (2, slice(1))):
        expect((cm[:, :, visible, :17, :17] <= cm[:, semantic, 3, :17, :17]).all(),
               'Conditional class support mismatch')
    return np.abs(cm[:, 0, 0]-gpu).sum((1, 2))//2


def load(root, smoke=False):
    info = json.loads((root/'manifest.json').read_text())
    expect(info['oracle'] and info['horizon'] == 0 and info['history'] == 'clean'
           and info['device'] == 'cpu' and info['threads'] == 1 and info['smoke'] is smoke,
           'Require frozen CPU current-frame diagnostics')
    for path, target in info['outputs'].items():
        expect(digest(root/path) == target, 'Corrupt count or support file')
    for path in ('tools/eval/oracle_v181.py', 'tools/eval/probe_v181.py',
                 'tools/eval/check_v161.py', str(BASE/'counts.csv.gz')):
        expect(digest(Path(path)) == info['files'][path], 'Unreviewed change '+path)
    full = audit.read_counts(BASE/'counts.csv.gz')
    selected = [(j, i, scene) for j, (scene, i, _, k) in enumerate(audit.IDS) if k == 0]
    if smoke:
        selected = selected[:2]
    positions, ids, scenes = zip(*selected)
    gpu = full[:, list(positions)]
    matrices, reports, common = [], [], {}
    for z in (0,) if smoke else audit.SEEDS:
        weights = json.loads((BASE/f'Real_v96_both_{z}.json').read_text())['sha256']
        expect(weights == info['models'][z], 'Wrong model identity')
        cm = read_matrix(root/f'counts_{z}.csv.gz', z, ids)
        change = check_matrix(cm, gpu[z])
        with (root/f'support_{z}.csv').open() as f:
            stats = list(csv.DictReader(f))
        expect(len(stats) == len(ids), 'Wrong number of support records')
        for j, row in enumerate(stats):
            i = ids[j]
            expect(int(row['seed']) == z and int(row['index']) == i and scenes[j] == row['scene']
                   and int(row['evaluated']) == gpu[z, j].sum()
                   and int(row['vs_gpu_count_l1_half']) == change[j], 'Unexpected scored frame')
            identity = tuple(row[k] for k in ('token', 'gt', 'labels', 'pairs'))
            expect(identity == common.setdefault(i, identity), 'Labels differ across seeds')
            expect(0 < int(row['retained']) <= int(row['labels']) and
                   0 < int(row['pair_retained']) <= int(row['pairs']), 'Invalid retained support')
            for mode in MODES:
                values = np.array([float(v) for k, v in row.items() if k.startswith(mode+'_')])
                expect(np.isfinite(values).all() and
                       max(float(row[mode+'_'+x]) for x in ('norm_error', 'marginal_error')) < 2.e-6
                       and float(row[mode+'_odds_error']) < 1.e-5,
                       'Conditional normalization or independence failure')
        matrices.append(cm)
        reports.append(stats)
    return np.stack(matrices), gpu[:len(matrices)], reports, np.array(scenes)


def measurements(cm):
    """Pool scene counts first. Decompose final MAP with both output orders."""
    expect(cm.shape[1:] == (4, 4, 18, 18), 'Need all four modes and four output controls')
    vals, iou = audit.fields(cm)
    out = {k: vals[k][:, :, 0] for k in ('miou17', 'no_truck', 'geo', 'precision', 'recall',
                                          'matched', 'dynamic8', 'small4')}
    gt_free = cm[:, :, 0, 17]
    out.update(gt_gate_miou=vals['miou17'][:, :, 3], gt_gate_hit=vals['matched'][:, :, 3],
               gt_gate_dynamic8=vals['dynamic8'][:, :, 3], clean_gate_miou=vals['miou17'][:, :, 1],
               clean_class_miou=vals['miou17'][:, :, 2],
               free_fp_rate=100.*gt_free[:, :, :17].sum(-1)/np.maximum(1, gt_free.sum(-1)))
    base = iou[:, :1, 0]
    output = iou[:, :, 0]
    semantic = .5*((iou[:, :, 1]-base)+(output-iou[:, :, 2]))
    geometry = .5*((iou[:, :, 2]-base)+(output-iou[:, :, 1]))
    np.testing.assert_allclose(semantic+geometry, output-base, atol=1.e-10, rtol=0.)
    out.update(class_term=semantic.mean(-1), gate_term=geometry.mean(-1))
    details = dict(joint=output, gt_gate=iou[:, :, 3], class_term=semantic, gate_term=geometry,
                   clean_gate=iou[:, :, 1], clean_class=iou[:, :, 2])
    return out, details


def contrast(x):
    terms = {key: np.einsum('i,bi...->b...', weights, x) for key, weights in SIGNS.items()}
    np.testing.assert_allclose(terms['marginal_main']+terms['pairing_main'], terms['combined'],
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(terms['pairing_after_marginal']-terms['pairing_only'],
                               terms['interaction'], atol=1.e-10, rtol=0.)
    return terms


def summary_tables(matrix, scenes):
    scores, effects, details = [], [], []
    for group, ids in audit.groups():
        use = np.isin(scenes, [audit.SCENES[i] for i in ids])
        pool = matrix[:, use].sum(1)
        global_scores, by_class = measurements(pool)
        x = np.stack(list(global_scores.values()), -1)
        y = np.stack(list(by_class.values()), -1)
        for name, z in zip(MODES, x.swapaxes(0, 1)):
            for seed, data in audit.seeds(z):
                scores.append(dict(mode=name, seed=seed, subset=group, frames=int(use.sum()),
                                   **dict(zip(global_scores, data))))
        for name, z in contrast(x).items():
            for seed, data in audit.seeds(z):
                out = dict(zip(global_scores, data))
                expect(abs(out['class_term']+out['gate_term']-out['miou17']) < 1.e-10,
                       'Output decomposition failed')
                effects.append(dict(name=name, seed=seed, subset=group, frames=int(use.sum()), **out))
        gt = pool[0, 0, 0].sum(1)
        for name, z in {**dict(zip(MODES, y.swapaxes(0, 1))), **contrast(y)}.items():
            for seed, data in audit.seeds(z):
                for c, label in enumerate(audit.LABELS):
                    details.append(dict(name=name, seed=seed, subset=group, label=label,
                                        support=gt[c], **dict(zip(by_class, data[c]))))
    return dict(scores=scores, effects=effects, classes=details)


def input_summary(stats):
    """Reported per seed. Hits count repeated visible quadrant labels."""
    def total(key):
        return sum(float(r[key]) for r in stats)
    def peak(key):
        return max(float(r[key]) for r in stats)
    common = {k: int(total(k)) for k in ('evaluated', 'points', 'labels', 'retained', 'sites', 'cells',
                                          'mixed_depth_cells', 'pairs', 'pair_retained')}
    n, pairs = common['retained'], common['pair_retained']
    for mode in MODES:
        key = mode+'_'
        yield dict(mode=mode, seed=stats[0]['seed'], **common,
                   norm_error=peak(key+'norm_error'), marginal_error=peak(key+'marginal_error'),
                   odds_error=peak(key+'odds_error'), moved=100.*total(key+'moved')/total('mass'),
                   correct_mass=100.*total(key+'correct_mass')/total('labels'),
                   true_bits=total(key+'log_score')/n, hit=100.*total(key+'hit')/n,
                   pair_win=100.*total(key+'wins')/pairs,
                   pair_true_bits=total(key+'true_bits')/pairs, pair_swap_bits=total(key+'swap_bits')/pairs)


def comparison(cm, gpu, seed):
    clean = cm[:, 0, 0]
    delta = int(np.abs(clean-gpu).sum()//2)
    params = {}
    for name, table in (('clean', clean), ('gpu', gpu)):
        fields, _ = audit.fields(table.sum(0))
        params.update({name+'_'+k: float(fields[k]) for k in ('miou17', 'geo', 'matched')})
    return dict(seed=seed, evaluated=int(gpu.sum()), half_l1=delta, **params)


def crosscheck(stats, inputs):
    """Tie the clean path to an independent, pre-existing lift-only audit."""
    prior = json.loads((UPSTREAM/'manifest.json').read_text())
    def select(table, **kwargs):
        filename = table+'.csv'
        expect(digest(UPSTREAM/filename) == prior['outputs'][filename], 'Altered v170 report')
        with (UPSTREAM/filename).open() as f:
            return {int(r['seed']): r for r in csv.DictReader(f) if r['seed'] in ('0', '1')
                    and r['label'] == 'all' and r['scene'] == 'all'
                    and all(r[k] == v for k, v in kwargs.items())}
    hits = select('hits', scope='all', support='own', mode='reflect')
    pairs = select('pairs', support='own', mode='reflect')
    mass = select('mass', scope='all', name='reflect_minus_before')
    for r in inputs:
        if r['mode'] != 'clean':
            continue
        z = int(r['seed'])
        ids = [(int(a['index']), a['scene'], a['token'], a['gt']) for a in stats[z]]
        expect(sha256(json.dumps(ids).encode()).hexdigest() == prior['targets_sha256'],
               'Different development targets from v170')
        source, = [x for x in prior['captures'] if x['mode'] == 'reflect' and x['seed'] == z]
        expect(source['sites'] == r['points'] and r['labels'] == float(hits[z]['total'])
               and r['retained'] == float(hits[z]['n']) and r['cells'] == float(hits[z]['rays'])
               and r['pairs'] == float(pairs[z]['total']) and r['pair_retained'] == float(pairs[z]['n']),
               'Site or label support changed from v170')
        np.testing.assert_allclose([r['hit'], r['correct_mass']],
                                   [float(hits[z]['raw_hit']), float(mass[z]['score_a'])],
                                   rtol=0., atol=1.e-9)
        # v170 uses the analytic low-rank contrast. v181 measures rounded
        # probabilities directly. A tie within 1e-6 can differ by half a win.
        gap = abs(r['pair_win']-float(pairs[z]['latent_acc']))*r['pair_retained']/100.
        expect(gap <= 1.000001, 'Direction differs by more than one pair from v170')
        yield dict(seed=z, v170_targets=prior['targets_sha256'], v170_cache=source['cache'],
                   pairs=r['pair_retained'], pair_count_gap=gap, correct_mass=r['correct_mass'],
                   v170_correct_mass=mass[z]['score_a'], hit=r['hit'], v170_hit=hits[z]['raw_hit'])


def run(root, smoke):
    cm, gpu, stats, scenes = load(root, smoke)
    reference = [comparison(a, b, z) for z, (a, b) in enumerate(zip(cm, gpu))]
    print('Replayed original checkpoint', reference)
    if smoke:
        print('Smoke checks only', cm.shape)
        return
    tables = summary_tables(cm, scenes)
    tables.update(inputs=[r for group in stats for r in input_summary(group)], comparison=reference)
    tables['upstream'] = list(crosscheck(stats, tables['inputs']))
    out = root/'summary'
    out.mkdir(exist_ok=False)
    for key, rows in tables.items():
        audit.save(out/(key+'.csv'), rows)
    info = dict(oracle=True, signs=SIGNS, input=digest(root/'manifest.json'),
                v170=digest(UPSTREAM/'manifest.json'),
                scorer=digest(Path(__file__)), audit=digest(Path(audit.__file__)),
                outputs={p.name: digest(p) for p in sorted(out.glob('*.csv'))})
    (out/'checks.json').write_text(json.dumps(info, indent=2, allow_nan=False)+'\n')
    for row in tables['effects']:
        if row['seed'] == 'mean' and row['subset'] == 'all':
            print(row['name'], *(round(row[k], 5) for k in
                  ('miou17', 'geo', 'gt_gate_miou', 'class_term', 'gate_term')))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports/v181'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.root, args.smoke)
