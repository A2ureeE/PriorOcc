"""Transfer the folded head's class ordering while holding outside decisions fixed.

The 17 probabilities at each pixel are a permutation of the original ones.
A tie for largest score across the group boundary leaves the cell unchanged.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_groups_v133 as a

t, v = a.t, a.v
LIGHT = (2, 4, 6, 7)
SOURCES = {'': 'within', '_row': 'within_row', '_wrong': 'within_wrong'}
GROUPS = {'rank': LIGHT, 'rank_six': v.SHARED}
ARMS = ('coarse', *(tag+suffix for tag in GROUPS for suffix in SOURCES))
ROOT = Path('experiment_reports/v133_rank')


def rerank(coarse, candidate, group):
    """Keep probabilities exactly, changing only their order within a fixed set."""
    if (coarse.ndim != 2 or coarse.shape[1] != 17 or coarse.shape != candidate.shape or
            group not in GROUPS.values()):
        raise ValueError('Expected paired 17-way probabilities and an allowed group')
    original = coarse[:, group]
    order = np.argsort(-candidate[:, group], axis=1, kind='stable')
    assigned = np.empty_like(original)
    np.put_along_axis(assigned, order, np.sort(original, axis=1)[:, ::-1], axis=1)
    outside = [k for k in range(17) if k not in group]
    tied = original.max(1) == coarse[:, outside].max(1)
    assigned[tied] = original[tied]
    result = coarse.copy()
    result[:, group] = assigned
    return result


def predict(weights, x):
    """Use frozen RGB and the paired head weights. No positions or masks."""
    prior = weights['coarse']
    coarse = v.probabilities(prior, x).numpy()
    sources = {'coarse': coarse}
    outputs = {'coarse': coarse}
    for suffix, source in SOURCES.items():
        w = v.fold_head(prior, weights[source])
        folded = v.probabilities(w, x).numpy()
        sources['fold_'+source] = folded
        for tag, group in GROUPS.items():
            outputs[tag+suffix] = rerank(coarse, folded, group)
    return outputs, sources


def fingerprint(p):
    return hashlib.sha256(memoryview(p)).hexdigest()


def load_inputs(folders, audits):
    """Check original folds, features and input predictions before scoring."""
    weights, hashes, previous = {}, {}, {}
    train, packs = None, []
    for folder, audit in zip(folders, audits):
        original = json.loads((folder/'manifest.json').read_text())
        saved = json.loads((audit/'manifest.json').read_text())
        if saved['train_sha256'] != t.digest(folder/'manifest.json'):
            raise ValueError('Wrong audit for these heads')
        if train is None:
            train = original
            pack, ids, frames, heads = a.inputs(folder, original)
        else:
            if any(train[k] != original[k] for k in ('folds', 'targets', 'arms', 'epochs')):
                raise ValueError('The two batches used different observations')
            if any(train['sha256'][str(k)] != original['sha256'][str(k)] for k in (t.RGB, t.TEACHER)):
                raise ValueError('Changed data')
            unpacked = a.inputs(folder, original)
            heads = unpacked[3]
            del unpacked
        if weights.keys() & heads.keys():
            raise ValueError('Duplicate weights across batches')
        weights.update(heads)
        packs.append(original['seeds'])
        previous.update(saved['prediction_sha256'])
    if packs != [[0, 1, 2, 3], [4, 5]]:
        raise ValueError('Expected the original and additional seeds in order')
    for (seed, scene), matrices in weights.items():
        outputs, sources = predict(matrices, frames[scene])
        for key, p in sources.items():
            if fingerprint(p) != previous[f'{scene}_{seed}_{key}']:
                raise ValueError('Inputs differ from original audit')
        hashes.update({f'{scene}_{seed}_{key}': fingerprint(p) for key, p in outputs.items()})
    print(len(hashes), 'rank outputs fixed from RGB only', flush=True)
    return train, pack, ids, frames, weights, hashes


def check_invariants(base, p, group):
    outside = [k for k in range(17) if k not in group]
    if (not np.array_equal(base[:, outside], p[:, outside]) or
            not np.array_equal(np.sort(base[:, group], axis=1), np.sort(p[:, group], axis=1))):
        raise ValueError('Rank transfer changed a probability')
    before, after = base.argmax(1), p.argmax(1)
    if ((before != after) & (~np.isin(before, group) | ~np.isin(after, group))).any():
        raise ValueError('Cross-boundary winner change')


def evaluate(seed, weights, frames, hashes, data, stats, scores, shifts):
    y, masks, slices = data
    packed = {arm: [] for arm in ARMS}
    for scene in slices:
        outputs, _ = predict(weights[seed, scene], frames[scene])
        for arm, p in outputs.items():
            if fingerprint(p) != hashes[f'{scene}_{seed}_{arm}']:
                raise ValueError('Rank output changed after loading labels')
            packed[arm].append(p)
    base = np.concatenate(packed['coarse'])
    before = base.argmax(1)
    for arm in ARMS:
        p = np.concatenate(packed.pop(arm))
        group = v.SHARED if arm.startswith('rank_six') else LIGHT
        check_invariants(base, p, group)
        after = p.argmax(1)
        drift = a.drift(base, p, y, masks['visible'])
        if drift['binary_flips'] or drift['dynamic_max'] > 1.e-12:
            raise ValueError('Movable mass changed')
        shifts.append(dict(seed=seed, arm=arm, **drift))
        for scene, part in {**slices, 'all': slice(None)}.items():
            live = masks['visible'][part]
            scores[seed, arm, scene] = a.visible_scores(y[part][live], after[part][live], p[part][live])
            for name, mask in masks.items():
                take = mask[part]
                truth = None if name in a.NO_TRUTH else y[part][take]
                row = a.transitions(before[part][take], after[part][take], truth)
                if row['dynamic_flips'] or row['old_nonshared_flips']:
                    raise ValueError('Movable decisions changed')
                stats.append(dict(seed=seed, arm=arm, scene=scene, stratum=name, **row))
        result = a.summary(scores[seed, arm, 'all'])
        print(seed, arm, 'macro/ped/bus/car', *(round(result[k]*100, 4)
              for k in ('macro17', 'ped_iou', 'bus_iou', 'car_iou')), flush=True)


def run(folders, audits, out, verify):
    v.setup()
    started = datetime.now(timezone.utc).isoformat()
    sources = [Path(__file__), Path(a.__file__), Path(v.__file__), Path(t.__file__),
               Path('tests/test_rank_groups_v133.py'), Path('experiment_reports/v133_rank_plan.md'),
               *(d/'manifest.json' for d in [*folders, *audits])]
    source_hashes = {str(f.resolve().relative_to(Path.cwd())): t.digest(f) for f in sources}
    train, pack, ids, frames, weights, hashes = load_inputs(folders, audits)
    if verify:
        saved = json.loads((out/'manifest.json').read_text())
        if (hashes != saved['prediction_sha256'] or source_hashes != saved['sha256'] or
                any(t.digest(out/name) != sha for name, sha in saved['outputs'].items())):
            raise ValueError('Changed rank outputs')
        print('All rank outputs matched without teacher or projection data')
        return
    out.mkdir()
    data = a.support(pack, ids, train)
    scores, stats, shifts = {}, [], []
    for seed in range(6):
        evaluate(seed, weights, frames, hashes, data, stats, scores, shifts)
    a.verify_changes(stats)
    a.write(out/'scores.csv', (dict(seed=s, arm=arm, scene=c, group=t.NAMES[k], **row)
                               for (s, arm, c), rows in scores.items() for k, row in enumerate(rows)))
    a.write(out/'summary.csv', (dict(seed=s, arm=arm, scene=c, **a.summary(rows))
                                for (s, arm, c), rows in scores.items()))
    a.write(out/'strata.csv', stats)
    a.write(out/'drift.csv', shifts)
    a.write(out/'sensitivity.csv', (dict(batch=name, **row)
            for name, seeds in [('original', range(4)), ('additional', (4, 5)), ('all', range(6))]
            for row in a.sensitivity(scores, seeds, frames, ARMS)))
    meta = dict(started=started, ended=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                device='cpu', threads=torch.get_num_threads(), torch=torch.__version__, numpy=np.__version__,
                python=sys.version, arms=ARMS, groups=GROUPS, seeds=list(range(6)), sha256=source_hashes,
                prediction_sha256=hashes, counts={k: int(m.sum()) for k, m in data[1].items()},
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
