"""How much can change if even the original car decisions are immutable?"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import rank_groups_v133 as r
from tools.eval import check_groups_v133 as check

a, t, v = r.a, r.t, r.v
ARMS = ('coarse', 'vru', 'vru_row', 'vru_wrong', 'ped_first')
ROOT = Path('experiment_reports/v133_vru')


def reorder(base, candidate):
    """Keep all but bicycle, motorcycle and pedestrian confidence assignments."""
    original = base[:, v.VRU]
    if candidate is None:
        ranks = np.broadcast_to(np.array([2, 1, 0]), original.shape)
    else:
        order = np.argsort(-candidate[:, v.VRU], axis=1, kind='stable')
        ranks = np.argsort(order, axis=1)
    assigned = np.take_along_axis(np.sort(original, axis=1)[:, ::-1], ranks, axis=1)
    tied = original.max(1) == base[:, v.OTHER].max(1)
    assigned[tied] = original[tied]
    out = base.copy()
    out[:, v.VRU] = assigned
    return out


def opportunity(y, prior):
    """Scoring-only oracle. For each prediction count take the highest target masses."""
    eligible = np.isin(prior, v.VRU)
    selected = np.sort(y[eligible].astype(np.float64))[::-1]
    tp = np.r_[0., selected.cumsum()]
    mass = y.sum(dtype=np.float64)
    best = np.max(tp/(mass + np.arange(len(tp))-tp)) if mass > 0 else None
    return dict(eligible=len(selected), mass=mass, unreachable=y[~eligible].sum(dtype=np.float64),
                missed_in_group=y[eligible & (prior != 7)].sum(dtype=np.float64), upper_iou=best)


def rgb_only(folders, audits):
    train, pack, ids, frames, weights, _ = r.load_inputs(folders, audits)
    packed, hashes = {}, {}
    for seed in range(6):
        for scene in train['folds']:
            _, source = r.predict(weights[seed, scene], frames[scene])
            base = source['coarse']
            preds = {'coarse': base, 'ped_first': reorder(base, None)}
            for suffix, name in r.SOURCES.items():
                preds['vru'+suffix] = reorder(base, source['fold_'+name])
            for arm, p in preds.items():
                key = f'{scene}_{seed}_{arm}'
                hashes[key] = r.fingerprint(p)
                packed[seed, scene, arm] = p if arm == 'coarse' else p[:, v.VRU].copy()
    return train, pack, ids, packed, hashes


def score(seed, packed, hashes, data, scores, stats, limits):
    y, masks, slices = data
    base = np.concatenate([packed[seed, s, 'coarse'] for s in slices])
    before = base.argmax(1)
    parts = {**slices, 'all': slice(None)}
    for scene, part in parts.items():
        live = masks['visible'][part]
        room = opportunity(y[part][live, 7], before[part][live])
        limits.append(dict(seed=seed, scene=scene, **room))
    for arm in ARMS:
        p = base.copy()
        for scene, part in slices.items():
            if arm != 'coarse':
                p[part, v.VRU] = packed[seed, scene, arm]
            if r.fingerprint(p[part]) != hashes[f'{scene}_{seed}_{arm}']:
                raise ValueError('Predictions changed after opening scoring data')
        r.check_invariants(base, p, v.VRU)
        after = p.argmax(1)
        for scene, part in parts.items():
            live = masks['visible'][part]
            scores[seed, arm, scene] = a.visible_scores(y[part][live], after[part][live], p[part][live])
            for name, mask in masks.items():
                take = mask[part]
                truth = None if name in a.NO_TRUTH else y[part][take]
                changes = a.transitions(before[part][take], after[part][take], truth)
                stats.append(dict(seed=seed, arm=arm, scene=scene, stratum=name, **changes))
        print(seed, arm, 'ped', round(100*scores[seed, arm, 'all'][7]['iou'], 4), flush=True)


def run(folders, audits, out, verify):
    v.setup()
    started = datetime.now(timezone.utc).isoformat()
    train, pack, ids, packed, hashes = rgb_only(folders, audits)
    if verify:
        saved = check.check_run(out)
        if hashes != saved['prediction_sha256']:
            raise ValueError('Changed outputs')
        print(len(hashes), 'three-way outputs matched without teacher or labels')
        return
    out.mkdir()
    data = a.support(pack, ids, train)
    scores, stats, limits = {}, [], []
    for seed in range(6):
        score(seed, packed, hashes, data, scores, stats, limits)
    a.verify_changes(stats)
    for row in limits:
        for arm in ARMS:
            iou = scores[row['seed'], arm, row['scene']][7]['iou']
            if row['upper_iou'] is not None and iou > row['upper_iou']+1.e-9:
                raise ValueError('Exceeded label-only ceiling')
    a.write(out/'ceiling.csv', limits)
    a.write(out/'scores.csv', (dict(seed=s, arm=m, scene=c, group=t.NAMES[k], **value)
                               for (s, m, c), rows in scores.items() for k, value in enumerate(rows)))
    a.write(out/'summary.csv', (dict(seed=s, arm=m, scene=c, **a.summary(rows))
                                for (s, m, c), rows in scores.items()))
    a.write(out/'strata.csv', stats)
    a.write(out/'overview.csv', check.overview(check.records(out/'summary.csv')))
    a.write(out/'bounds.csv', check.all_bounds(out))
    a.write(out/'sensitivity.csv', a.sensitivity(scores, range(6), train['folds'], ARMS))
    files = [Path(__file__), Path(r.__file__), Path(a.__file__), Path(v.__file__), Path(check.__file__),
             Path('tests/test_vru_groups_v133.py'), Path('experiment_reports/v133_vru_plan.md'),
             *(d/'manifest.json' for d in [*folders, *audits])]
    meta = dict(started=started, ended=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                device='cpu', threads=torch.get_num_threads(), torch=torch.__version__, numpy=np.__version__,
                python=sys.version, arms=ARMS, groups=v.VRU, seeds=list(range(6)), prediction_sha256=hashes,
                sha256={str(f.resolve().relative_to(Path.cwd())): t.digest(f) for f in files},
                outputs={f.name: t.digest(f) for f in sorted(out.glob('*.csv'))})
    (out/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', nargs=2, type=Path,
                        default=[v.ROOT, Path('experiment_reports/v133_confirm_heads')])
    parser.add_argument('--audits', nargs=2, type=Path,
                        default=[a.DEFAULT, Path('experiment_reports/v133_confirm_audit')])
    parser.add_argument('--out', type=Path, default=ROOT)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    run(args.weights, args.audits, args.out, args.verify_only)
