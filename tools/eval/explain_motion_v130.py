"""Post-hoc error decomposition on matched current GT pillars, never predictor inputs.

The motion and ego vectors are expressed in target XY before adding them.
Only saved estimates are scored, on a subset with current and target GT.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import summarize_motion_v130 as summary

m = summary.m
VALUES = ('true_m', 'ego_m', 'motion_m', 'combined_m', 'stationary_m', 'reverse_m', 'past_cv_m',
          'rounded_m', 'shifted_pct', 'ego_m2', 'motion_m2', 'interaction_m2', 'combined_m2')


def errors(now, actual, goal, pose, past_cv, velocity):
    """Compare point forecasts for the same instance center at every matched pillar."""
    rotation, translation = pose[:2,:2], pose[:2,2]
    ego = rotation @ (now + actual) + translation - goal
    displacement = .5*np.asarray(velocity, dtype=float)
    rounded = np.rint(displacement/m.probe.STEP)*m.probe.STEP
    motion = (displacement-actual) @ rotation.T
    combined = motion+ego
    def norm(x):
        return float(np.linalg.norm(x, axis=-1).mean())
    def square(x):
        return float(np.square(x).sum(-1).mean())
    def total(shift):
        return norm((shift-actual) @ rotation.T + ego)
    interaction = float(2.*np.mean(motion @ ego))
    if not np.isclose(square(combined), square(motion)+square(ego)+interaction, atol=1.e-7):
        raise ValueError('Inconsistent error axes')
    return dict(true_m=norm(actual), ego_m=norm(ego), motion_m=norm(motion),
                combined_m=norm(combined), stationary_m=total(0.), reverse_m=total(-displacement),
                past_cv_m=total(past_cv), rounded_m=total(rounded),
                shifted_pct=float(100.*(rounded!=0.).any(1).mean()), ego_m2=square(ego),
                motion_m2=square(motion), interaction_m2=interaction, combined_m2=square(combined))


def pooled(rows):
    groups = defaultdict(list)
    for r in rows:
        for scope in ('all', r['scene'], 'fold-'+r['fold'], 'ego-'+r['ego'], 'path-'+r['turn'],
                      'speed-'+r['speed'], 'ego-'+r['ego']+'/speed-'+r['speed']):
            groups[scope, r['category'], r['status']].append(r)
    for (scope, category, status), items in sorted(groups.items()):
        yield dict(scope=scope, category=category, status=status, tracks=len({r['track'] for r in items}),
                   instances=len(items), pillars=sum(r['pillars'] for r in items),
                   **{k:float(np.mean([r[k] for r in items])) for k in VALUES})


def rows(d, path):
    local = m.probe.old.support.local
    targets = [r for r in summary.read_csv(path/'tracks.csv.gz') if r['region']=='target']
    with np.load(path/'velocity.npz', allow_pickle=False) as data:
        counts, velocities = data['count'], data['xy_mps']
        if len(velocities) != counts.sum() or not np.isfinite(velocities).all():
            raise ValueError('Inconsistent saved velocity table')
        offset = counts.cumsum()-counts
        index = {(int(i), str(track)):slice(start, start+n)
                 for i,track,start,n in zip(data['frame'], data['track'], offset, counts)}
    if len(index) != len(counts):
        raise ValueError('Repeated velocity row')
    forecasts = {}
    for r in targets:
        i, track = int(r['anchor']), r['track']
        if (i, track) not in index:
            continue
        if i not in forecasts:
            pairs = d.pack['prev2cur'][[i-1, i]].numpy()
            gaps = np.diff([d.times[j] for j in (i-2, i-1, i)])
            forecasts[i] = m.fp.ego_motion.predict(pairs, gaps, 'acceleration')[1]
        centers = [d.strata.box[j][track]['translation'] for j in (i-1,i,i+1)]
        past, now, future = [local(c, d.strata.pose[i])[:2] for c in centers]
        goal = local(centers[2], d.strata.pose[i+1])[:2]
        past_cv = (now-past) * (.5/(d.times[i]-d.times[i-1]))
        velocity = velocities[index[i,track]]
        if (len(velocity) != int(r['current']) or d.pack['scenes'][i] != r['scene']
                or not np.isclose(float(r['true_m']), np.linalg.norm(future-now))):
            raise ValueError('Wrong pose or velocity join')
        error = errors(now, future-now, goal, forecasts[i], past_cv, velocity)
        keys = ('scene', 'fold', 'ego', 'speed', 'turn', 'track', 'status')
        yield dict(anchor=i, category=int(r['category']), pillars=len(velocity),
                   **{k:r[k] for k in keys}, **error)


def track_balance(seeds):
    """First average paired seed counts, then give each whole trajectory one vote."""
    fields = ('scene', 'category', 'status', 'region', 'track', 'anchor')
    data = [[dict(**{k:r[k] for k in fields}, voxels=int(r['voxels']),
                  **{mode:int(r[mode]) for mode in m.MODES}) for r in rows] for rows in seeds]
    groups = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))
    for r in summary.average(data, fields):
        for scope in ('all', r['scene'], 'fold-'+m.SCENES[r['scene']]):
            group = groups[scope, int(r['category']), r['status'], r['region']]
            group[r['scene'],r['track']] += [r[k] for k in ('voxels', *m.MODES)]
    for (scope,category,status,region), tracks in sorted(groups.items()):
        n, baseline, forward, reverse, unsigned = np.stack(list(tracks.values())).T
        for name, control in zip(('fixed_flux','reverse','unsigned'), (baseline, reverse, unsigned)):
            change = forward-control
            rate = 100.*change/n
            omit = 100.*(change.sum()-change)/(n.sum()-n) if len(n)>1 else None
            yield dict(scope=scope, category=category, status=status, region=region, control=name,
                       tracks=len(tracks), voxels=int(n.sum()), wins=int((change>0).sum()),
                       losses=int((change<0).sum()), ties=int((change==0).sum()),
                       delta_hits=change.sum(), pooled_pct=100.*change.sum()/n.sum(),
                       mean_track_pct=rate.mean(), median_track_pct=np.median(rate),
                       best_hits=change.max(), worst_hits=change.min(),
                       drop_one_min_pct=None if omit is None else omit.min(),
                       drop_one_max_pct=None if omit is None else omit.max())


def run(root, kind, seeds, out, tracks=False):
    m.initialize(0)
    d = None if tracks else m.load_data()
    results = []
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('Expected unique seeds')
    for seed in seeds:
        paths = ([root/f'v130_frozen_{seed}'] if kind == 'frozen' else
                 [root/f'v130_spatial_{fold}_{seed}' for fold in m.FOLDS])
        if tracks:
            results.append([r for path in paths for r in summary.read_csv(path/'tracks.csv.gz')])
            continue
        records = [r for path in paths for r in rows(d, path)]
        if len({(r['anchor'], r['track']) for r in records}) != len(records):
            raise ValueError('Repeated evaluation track frame')
        if {r['scene'] for r in records} != set(m.SCENES):
            raise ValueError('Incomplete scene support')
        results.append(list(pooled(records)))
    table = track_balance(results) if tracks else summary.average(results, ('scope', 'category', 'status'))
    m.probe.write_csv(out, table)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('experiment_reports'))
    parser.add_argument('--kind', choices=('frozen','spatial'), required=True)
    parser.add_argument('--seeds', nargs='+', type=int, choices=(0,1), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tracks', action='store_true', help='Instead summarize signed changes per track')
    args = parser.parse_args()
    run(args.root, args.kind, args.seeds, args.out, args.tracks)
