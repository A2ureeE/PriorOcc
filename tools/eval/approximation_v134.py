"""Independent executable replay and explicit errors for v134 shortcuts.

This second pass adds the exploratory CI_upper combinations after the
factorial experiment. It also runs components_v134.verify_fast on the same
six training scenes and does not load any development labels.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import components_v134 as core
from tools.eval import forecast_paths as fp


REF = dict(union_I='union_I', CI='CI', CC='CC', CI_upper='union_I', CI_upper_bound='CI_upper')
EXPERIMENTS = {
    'CI': ('positive_affine', 'quadratic'),
    'CC': ('positive_affine', 'quadratic', 'no_semantic_bias', 'unbiased_quadratic'),
    'CI_upper': ('linear', 'positive_affine', 'quadratic', 'cubic', 'quartic',
                 'unsigned', 'world_only_correction', 'local_quadratic', 'world_quadratic_only',
                 'no_semantic_bias')
}
for base, methods in EXPERIMENTS.items():
    REF.update({base+'_'+name: base for name in methods})
NAMES = tuple(REF)
ERRORS = ('flips', 'corrected', 'spoiled', 'extra_open', 'missed_open', 'tv_sum', 'tv_max',
          'tv_support', 'dense_exp_rows')


def approximate(x, method, side):
    if method == 'linear' or (method in ('world_only_correction', 'world_quadratic_only') and side):
        return 1.
    if method == 'positive_affine':
        return (1. + x).clamp_min(0.)
    if (method in ('quadratic', 'unbiased_quadratic', 'world_quadratic_only')
            or (method == 'local_quadratic' and side)):
        return 1. + x*(1. + .5*x)
    if method == 'cubic':
        return (1. + x*(1. + x*(.5 + x/6.))).clamp_min(0.)
    if method == 'quartic':
        return 1. + x*(1. + x*(.5 + x*(1./6. + x/24.)))
    if method in ('exact', 'local_quadratic', 'world_only_correction', 'unsigned', 'no_semantic_bias'):
        return x.exp()
    raise ValueError('Unknown approximation')


def scores(pair, delta, params, source, method, *, distribution=True):
    _, bias, mag, direction = params
    total = []
    for side, change in enumerate(delta):
        z = mag[source][side] * change.abs()
        if method != 'unsigned':
            z = z + direction[source][side] * change
        total.append(pair[side] * approximate(z, method, side))
    b = bias['one' if method in ('no_semantic_bias', 'unbiased_quadratic') else source]
    vote = (total[0]+total[1])*b
    winner = core.prediction(vote, True)
    if not distribution:
        return winner, None
    p = vote[:, :17]
    denom = p.sum(1, keepdim=True)
    q = p / denom.clamp_min(torch.finfo(p.dtype).tiny)
    # A zero row has only a tie winner, without a conditional distribution.
    q[denom[:, 0] == 0., 0] = 1.
    return winner, q


def ci_upper_decide(query, params, method='exact'):
    """Run only one recipe, with the precomputed v134 per-horizon parameter table."""
    if method != 'exact' and method not in EXPERIMENTS['CI_upper']:
        raise ValueError('Unknown CI_upper recipe')
    votes = core.normalize(query)
    u, v = core.mix(votes, params[0]['GC'], 'both')
    result = core.prediction((u+v)*params[1]['high'], False)
    ids = (result != 17).nonzero().flatten()
    if len(ids):
        observed = tuple(x.index_select(0, ids) for x in votes)
        pair = core.mix(observed, params[0]['SI'], 'both')
        labels, _ = scores(pair, core.changes(observed), params, 'SI', method, distribution=False)
        result[ids] = labels
    return result


def differences(pred, baseline, y):
    switched = baseline != pred
    return [switched.sum(), ((pred == y) & switched).sum(), ((baseline == y) & switched).sum(),
            ((baseline == 17) & (pred != 17)).sum(), ((pred == 17) & (baseline != 17)).sum()]


def restored(heads):
    records = [dict(semantic=h.record(), occupancy=h.occupancy.record()) for h in heads]
    record = core.ci_upper_record(*records)
    return fp.PathHead.restore('fixed_flux', json.loads(json.dumps(record))).eval()


class Probe:
    def __init__(self, heads):
        self.tables = [core.parameters(heads, k) for k in range(5)]
        self.bounded = [core.prepare_bounded(params, 'CI_upper') for params in self.tables]
        self.upper = restored(heads)
        self.heads = heads
        self.cm = np.zeros((len(NAMES), 6, 5, 18, 18), np.int64)
        self.errors = np.zeros((len(NAMES), 6, 5, len(ERRORS)), np.float64)

    def update(self, scene, k, x, gt):
        ii, cc = self.heads
        oi = ii.occupancy(x, k).argmax(1) != 17
        oc = cc.occupancy(x, k).argmax(1) != 17
        li, lc = [model(x, k)[:, :17].argmax(1) for model in self.heads]
        upper = self.upper.decide(x, k)
        fast, pending = core.bounded_decide(x, self.bounded[k])
        if not torch.equal(upper, fast):
            raise AssertionError('Certified shortcut or JSON roundtrip changed a CI_upper output')
        ou = upper != 17
        if not torch.equal(upper[ou], li[ou]):
            raise AssertionError('Envelope changed a nonfree winner')
        base = dict(union_I=li.masked_fill(~(oi | oc), 17), CI=li.masked_fill(~oc, 17),
                    CC=lc.masked_fill(~oc, 17), CI_upper=upper, CI_upper_bound=fast)

        def record(tag, prediction, tv=None):
            j = NAMES.index(tag)
            pred = prediction.numpy()
            self.cm[j, scene, k] += core.cpu.confusion(gt, pred)
            row = self.errors[j, scene, k]
            row[:5] += differences(pred, base[REF[tag]].numpy(), gt)
            if tv is not None and len(tv):
                row[5] += tv.double().sum().item()
                row[6] = max(row[6], tv.max().item())
                row[7] += len(tv)
            if tag == 'CI_upper_bound':
                row[8] += pending

        for key, pred in base.items():
            record(key, pred)
        params = self.tables[k]
        for source, owner in (('SI', 'CI_upper'), ('SC', 'CC')):
            opened = ou | oc if source == 'SI' else oc
            ids = opened.nonzero().flatten()
            if not len(ids):
                for tag in (('CI', 'CI_upper') if source == 'SI' else ('CC',)):
                    for method in EXPERIMENTS[tag]:
                        record(tag+'_'+method, base[tag])
                continue
            votes = core.normalize(x.index_select(0, ids))
            pair, delta = core.mix(votes, params[0][source], 'both'), core.changes(votes)
            exact, truth = scores(pair, delta, params, source, 'exact')
            if not torch.equal(exact, (li if source == 'SI' else lc)[ids]):
                raise AssertionError('Different evaluation semantics')
            for method in EXPERIMENTS[owner]:
                label, q = scores(pair, delta, params, source, method)
                tv = .5*(q-truth).abs().sum(-1)
                tags = ['CI', owner] if source == 'SI' and method in EXPERIMENTS['CI'] else [owner]
                for tag in tags:
                    use = (ou if tag == 'CI_upper' else oc)[ids]
                    pred = base[tag].clone()
                    pred[ids[use]] = label[use]
                    record(tag+'_'+method, pred, tv[use])

    def validate(self, previous, reference=None):
        old = previous['cm']
        for j, name in enumerate(NAMES):
            if name in core.NAMES:
                np.testing.assert_array_equal(self.cm[j], old[core.NAMES.index(name)])
        np.testing.assert_array_equal(self.cm[NAMES.index('CI_upper_bound')], self.cm[NAMES.index('CI_upper')])
        if not np.all(self.cm.sum(-1) == old[0].sum(-1)):
            raise AssertionError('All readouts must use identical GT sites')
        if reference is not None:
            np.testing.assert_array_equal(self.cm[NAMES.index('union_I')], reference)
        for j, name in enumerate(NAMES):
            if name not in ('CI_upper', 'CI_upper_bound') and name != REF[name]:
                np.testing.assert_array_equal(self.errors[j, ..., 7], self.cm[j, ..., :17].sum((-1, -2)))
                if self.errors[j, ..., 3:5].sum() != 0:
                    raise AssertionError('A semantic approximation changed a gate')


def run(out, previous):
    def check(seed, heads, batches, full):
        audit = Probe(heads)
        for batch in batches:
            audit.update(*batch[:4])
            yield batch
        with np.load(core.STANDARD / f'paired_{seed}.npz', allow_pickle=False) as data:
            union = core.paired.expansion_controls(data['joint'])['union_I']
        audit.validate(full, union)
        np.savez_compressed(out/f'errors_{seed}.npz', cm=audit.cm, errors=audit.errors)
    core.extract(out, (0, 1), 1, verify_from=previous, extra_check=check)
    files = {f'errors_{seed}.npz': core.paired.digest(out/f'errors_{seed}.npz') for seed in (0, 1)}
    record = dict(references=REF, error_columns=ERRORS, files=files)
    (out/'methods.json').write_text(json.dumps(record, indent=2)+'\n')


def outcome(cm):
    return core.ref.endpoints(core.ref.iou(cm.sum(1)))


def describe(cm, errors, seed):
    scores = outcome(cm)
    measures = core.paired.label_sets(scores)
    comparison, rates, labels = [], [], []
    for i, method in enumerate(NAMES):
        anchor = NAMES.index(REF[method])
        tags = dict(seed=seed, method=method, reference=REF[method])
        score = measures['macro17']
        rec = dict(**tags, **core.ref.describe(score[i], 'miou_'),
                   **core.ref.describe(score[i]-score[anchor], 'delta_'),
                   **core.ref.describe(score[i]-score[NAMES.index('CI')], 'vs_CI_'),
                   **core.ref.describe(score[i]-score[NAMES.index('CC')], 'vs_CC_'))
        for group in ('geometry', 'car', 'pedestrian', 'truck', 'ground', 'movable', 'without_truck'):
            rec.update(core.ref.describe(measures[group][i]-measures[group][anchor], 'd_'+group+'_'))
        comparison.append(rec)
        for c, label in enumerate(core.paired.LABELS):
            labels.append(dict(**tags, label=label, **core.ref.describe(scores[i, :, c], 'iou_'),
                               **core.ref.describe(scores[i, :, c]-scores[anchor, :, c], 'delta_')))
        for horizon, index in [('3d', slice(0, 1)), ('4d', slice(1, 5)), *[
                (f'f{k}', slice(k, k+1)) for k in range(1, 5)]]:
            values = errors[i, :, index]
            changes, fixed, lost, opened, closed, tv, _, support, pending = values.sum((0, 1))
            counts = cm[i, :, index].sum((0, 1))
            total, active = counts.sum(), counts[:, :17].sum()
            if fixed + lost > changes or opened + closed > changes:
                raise AssertionError('Inconsistent edit classification')
            if method == 'CI_upper' and changes != opened + closed:
                raise AssertionError('Occupancy comparison changed a semantic choice')
            rates.append(dict(
                **tags, period=horizon, sites=total, active=active, flips=changes,
                corrected=fixed, spoiled=lost, both_wrong=changes-fixed-lost,
                extra_open=opened, missed_open=closed, changed_pct=100.*changes/max(1, total),
                changed_active_pct=100.*changes/max(1, active) if support else '',
                mean_tv_pct=100.*tv/support if support else '',
                maximum_tv_pct=100.*values[..., 6].max() if support else '',
                dense_exp_rows=pending if method == 'CI_upper_bound' else '',
                skipped_active_pct=100.*(active-pending)/max(1, active) if method == 'CI_upper_bound' else ''))
    return dict(comparison=comparison, deviation=rates, classes=labels)


def sensitivity(all_cm):
    base = np.stack([outcome(cm) for cm in all_cm])
    drop = np.stack([np.mean([outcome(np.delete(cm, s, axis=1)) for cm in all_cm], 0) for s in range(6)])
    for i, method in enumerate(NAMES):
        ref = NAMES.index(REF[method])
        for j in dict.fromkeys((ref, NAMES.index('CI'))):
            effects = base[:, i, :, :17] - base[:, j, :, :17]
            deleted = (drop[:, i, :, :17] - drop[:, j, :, :17]).mean(-1)
            terms = effects.mean(0)
            minimum_class = ((terms.sum(-1, keepdims=True) - terms)/16.).min(-1)
            yield dict(method=method, reference=NAMES[j],
                       **core.ref.describe(effects.mean(-1).mean(0), 'delta_'),
                       **core.ref.describe(effects.mean(-1).min(0), 'weak_seed_'),
                       **core.ref.describe(deleted.min(0), 'drop_scene_'),
                       **core.ref.describe(minimum_class, 'drop_class_'))


def summarize(out, root):
    record = json.loads((root/'methods.json').read_text())
    if (record['references'] != REF or tuple(record['references']) != NAMES
            or tuple(record['error_columns']) != ERRORS):
        raise ValueError('Unexpected verification records')
    all_cm, tables = [], []
    for seed in (0, 1):
        source = root/f'errors_{seed}.npz'
        if core.paired.digest(source) != record['files'][source.name]:
            raise ValueError('Archive hash mismatch')
        with np.load(source, allow_pickle=False) as f:
            cm, errors = f['cm'], f['errors']
        all_cm.append(cm)
        tables.append(describe(cm, errors, seed))
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    core.ref.save(out/'sensitivity.csv', list(sensitivity(all_cm)))
    for key in tables[0]:
        rows = tables[0][key] + tables[1][key]
        for first, last in zip(tables[0][key], tables[1][key]):
            mean = dict(seed='mean')
            for k, v in first.items():
                if k == 'seed':
                    continue
                if isinstance(v, str):
                    if last[k] != v:
                        raise ValueError(f'Mismatched rows in {key}')
                    mean[k] = v
                else:
                    mean[k] = max(v, last[k]) if k == 'maximum_tv_pct' else .5*(v+last[k])
            rows.append(mean)
        core.ref.save(out/(key+'.csv'), rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--verify-from', type=Path, default=Path('experiment_reports/v134_train'))
    cli.add_argument('--report-from', type=Path)
    cli.add_argument('--extract-only', action='store_true')
    options = cli.parse_args()
    if not options.report_from:
        run(options.out, options.verify_from)
    if not options.extract_only:
        summarize(options.out, options.report_from or options.out)
