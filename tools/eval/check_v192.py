"""Independently recompute held supports, raw probabilities and log stability."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path('experiment_reports/v192')
CACHE = Path('work_dirs/v192_probe')
SCENES = ('scene-0061', 'scene-0655', 'scene-0757')
GROUPS = ('all', 'single', 'mixed', 'same_vehicle', 'pedestrian', 'dynamic')
ROLES = ('class17', 'site0', 'site1', 'pair_site', 'pair_first', 'first_near',
         'occupied', 'correct', 'rival_occupied')


def digest(path):
    h = sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 21), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as stream:
        yield from csv.DictReader(stream)


def save(path, rows):
    with path.open('x', newline='') as file:
        wr = csv.DictWriter(file, list(rows[0]), lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def verify(root, smoke):
    info = json.loads((root/'manifest.json').read_text())
    if not (info['device'] == 'cpu' and info['threads'] == 1 and info['smoke'] == smoke):
        raise ValueError('Different scoring environment')
    for file, expected in info['outputs'].items():
        if digest(root/file) != expected:
            raise ValueError('Changed report '+file)
    for file, expected in info.get('scripts', info.get('sources', {})).items():
        if digest(Path(file)) != expected:
            raise ValueError('Different scoring source '+file)
    return info


def raw_scores(path, seed):
    """Check raw q independently, without reusing probe eligibility routines."""
    with np.load(path, allow_pickle=False) as z:
        land = z['land'][:, seed].reshape(-1, 2).astype(int)
        q = z['q'][:, seed].reshape(-1, 2, 17).astype(np.float64)
        d = z['candidate'][:, seed].reshape(-1, 2).astype(int)
        p = z['anchor'][:, seed].reshape(-1, 17).astype(np.float64)
        c = z['hc'].reshape(-1, 4).astype(int)
        dep = z['hd'].reshape(-1, 4).astype(int)
    np.testing.assert_allclose(q.sum(2), (d >= 0).astype(float), atol=2.e-6, rtol=0.)
    if (np.any((land >= 0) & (d < 0))
            or np.any((np.abs(d[:, 1]-d[:, 0]) < 4) & (d[:, 1] >= 0))):
        raise ValueError('Bad retained supports')
    results = {}
    for name, score, truth in (('class17', p, c), ('site0', q[:, 0], land[:, :1]),
                                ('site1', q[:, 1], land[:, 1:])):
        keep = (truth >= 0) & (truth < 17)
        count = keep.sum(1)
        valid = count > 0
        mass = np.take_along_axis(score, truth.clip(0, 16), axis=1)
        hit = score.argmax(1)[:, None] == truth
        brier = 1.+(score**2).sum(1)-2.*(mass*keep).sum(1)/count.clip(1)
        match = (hit*keep).sum(1)/count.clip(1)
        results[name] = (int(valid.sum()), brier[valid].mean(), 100.*match[valid].mean())
    observed = np.full_like(land, -1)
    for j in (0, 1):
        in_band = (np.abs(dep-d[:, j:j+1]) < 2) & (c >= 0) & (d[:, j:j+1] >= 0)
        choices = np.where(in_band, c, -1).max(1)
        ok = np.all(~in_band | (c == choices[:, None]), axis=1)
        observed[ok, j] = choices[ok]
    for name, classes in (('pair_first', observed), ('pair_site', land)):
        valid = np.flatnonzero(((classes >= 0) & (classes < 17)).all(1)
                               & (classes[:, 0] != classes[:, 1]))
        if not len(valid):
            continue
        a, b = classes[valid].T
        diff = q[valid, 0]-q[valid, 1]
        rows = np.arange(len(valid))
        gain = (diff[rows, a]-diff[rows, b])*.5
        results[name] = (len(valid), gain.mean(), 50.*(1.+np.sign(gain)).mean())
    return results


def raw_check(root, cache, meta):
    found, expected = {}, {}
    for tag in ('scores', 'pairs'):
        field = 'margin' if tag == 'pairs' else 'brier'
        for row in read(root/f'{tag}.csv.gz'):
            if (row['arm'] != 'raw' or row['group'] != 'all' or row['task'] == 'group9'
                    or row['seed'] == 'mean' or row['scene'] == 'all'):
                continue
            found[row['scene'], int(row['seed']), row['task']] = [
                float(row['n']), float(row[field]), float(row['accuracy'])]
    logs = meta['logs']
    scenes = set()
    for name, split in meta['plan'].items():
        for scene in split['test']:
            if scene in scenes or logs[scene] in [logs[s] for s in split['train']]:
                raise ValueError('Repeated or exposed held-out drive')
            scenes.add(scene)
            path = cache/name/(scene+'.npz')
            if digest(path) != meta['folds'][name]['outputs'][path.name]:
                raise ValueError('Changed held prediction array')
            for z in (0, 1):
                for task, record in raw_scores(path, z).items():
                    expected[scene, z, task] = record
    if scenes != set(SCENES) or set(found) != set(expected):
        raise ValueError('Changed eligible examples')
    for key, observed in found.items():
        np.testing.assert_allclose(observed, expected[key], atol=1.e-9, rtol=0.)
    return len(found)


def check_terms(root):
    """The sum across output channels must equal the whole Brier."""
    def group(r):
        return tuple(r.get(k) for k in ('width', 'seed', 'scene', 'arm', 'task'))
    scores = {group(r): float(r['brier']) for r in read(root/'scores.csv.gz')
              if r['task'] in ('class17', 'group9') and r['group'] == 'all'}
    pieces = defaultdict(float)
    for row in read(root/'channels.csv.gz'):
        pieces[group(row)] += float(row['brier'])
    if set(scores) != set(pieces) or max(abs(scores[k]-pieces[k]) for k in scores) > 1.e-8:
        raise ValueError('Per-class scores do not sum')
    return len(scores)


def stability(root, tag):
    higher = tag == 'pairs'
    field = 'margin' if higher else 'brier'
    units = defaultdict(lambda: np.zeros((2, 3, 3), np.float64))
    for row in read(root/f'{tag}.csv.gz'):
        if (row['task'] not in ROLES or row['group'] not in GROUPS or row['scene'] == 'all'
                or row['seed'] == 'mean'):
            continue
        key = row.get('width', 'context'), row['task'], row['group'], row['arm']
        z, s = int(row['seed']), SCENES.index(row['scene'])
        scale = float(row['n'])
        entry = units[key][z, s]
        if entry[0] > 0:
            raise ValueError('Duplicated score')
        entry[:] = scale, scale*float(row[field]), scale*float(row['accuracy'])
    for row in read(root/f'{tag}_delta.csv'):
        if row['task'] not in ROLES or row['group'] not in GROUPS:
            continue
        width = row.get('width', 'context')
        key = width, row['task'], row['group']
        a, b = [units[(*key, row[k])] for k in ('baseline', 'addition')]
        if not np.array_equal(a[..., 0], b[..., 0]):
            raise ValueError('A method changed held supports')
        per = np.column_stack((np.ones(3), np.eye(3), 1.-np.eye(3)))
        support = a[..., 0] @ per
        metrics = (b-a)[:, :, 1:]
        delta = np.einsum('ijk,jp->ikp', metrics, per)/support[:, None, :].clip(1.)
        if not higher:
            delta[:, 0, :] *= -1.
        average, acc = delta.mean(0)
        usable = (support > 0).all(0)
        if not usable[0]:
            raise ValueError('Incomplete pooled seed support')
        np.testing.assert_allclose([float(row[k]) for k in ('n', 'gain', 'accuracy_change',
                                                             'seed0', 'seed1')],
                                   [support[:, 0].mean(), average[0], acc[0], *delta[:, 0, 0]],
                                   atol=1.e-9, rtol=0.)
        local = np.flatnonzero(usable[1:4])+1
        if int(row['logs']) != len(local) or int(row['positive']) != (average[local] > 0).sum():
            raise ValueError('Log count discrepancy')
        merged = dict(width=width, task=row['task'], group=row['group'],
                      baseline=row['baseline'], addition=row['addition'],
                      n=float(row['n']), gain=average[0], accuracy=acc[0],
                      seed0=delta[0, 0, 0], seed1=delta[1, 0, 0],
                      logs=len(local), positive=int(row['positive']),
                      both_seeds_positive=int((delta[:, 0, local] > 0).all(0).sum()))
        for j, scene in enumerate(SCENES):
            merged['only_'+scene[-4:]] = average[j+1] if usable[j+1] else None
            merged['omit_'+scene[-4:]] = average[j+4] if usable[j+4] else None
        yield merged


def run(args):
    prior = verify(args.root, args.smoke)
    primary = raw_check(args.root, args.cache, prior['inputs'])
    destinations = ['context']+(['transfer'] if args.transfer else [])
    data, counts, sources = [], {}, {}
    for dest in destinations:
        folder = args.root if dest == 'context' else args.root/dest
        if dest != 'context':
            verify(folder, args.smoke)
        sources[dest] = digest(folder/'manifest.json')
        counts[dest] = check_terms(folder)
        for tag in ('scores', 'pairs'):
            data.extend(stability(folder, tag))
    print(len(data), 'contrasts', primary, 'raw checks', counts, 'class sums')
    if args.smoke:
        return
    out = args.root/('checks' if not args.transfer else 'all_checks')
    out.mkdir(exist_ok=False)
    save(out/'stability.csv', data)
    result = dict(checker=digest(Path(__file__)), manifests=sources, raw_entries=primary,
                  channel_sums=counts, comparisons=len(data),
                  outputs={'stability.csv': digest(out/'stability.csv')})
    (out/'manifest.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=CACHE)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--transfer', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    run(ap.parse_args())
