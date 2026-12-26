"""Independent v152 timing and count audit, without any model or image execution."""
from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import timing_v157 as time


check = time.check
SEEDS = time.SEEDS
SCENES = time.SCENES
ORDER = tuple((s, a, a+k, k) for a, (s, back, remaining) in time.FRAMES.items()
              for k in range(5 if back >= 2 and remaining >= 4 else 1))
MODELS = ('winner', 'original', 'fused')
CLASS = dict(ped=7, car=4, truck=10, road=11, bicycle=2, motorcycle=6, cone=8, sidewalk=13)
SITES = 200*200*16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matrix(path):
    """An exact sequence guard also rejects repeated/missing steps and scenes."""
    bank = np.empty((2, len(ORDER), 18, 18), np.int64)
    with gzip.open(path, 'rt') as f:
        rows = csv.reader(f)
        head = ['seed', 'scene', 'anchor', 'target', 'method', 'step']
        head.extend(f'gt{c}_pred{p}' for c in range(18) for p in range(18))
        check(next(rows) == head, 'Missing confusion columns')
        for z in SEEDS:
            for j, (s, a, t, k) in enumerate(ORDER):
                r = next(rows, [])
                check(r[:6] == [str(z), s, str(a), str(t), 'fixed_flux', str(k)],
                      'Score row mismatch')
                bank[z, j] = np.asarray(r[6:], np.int64).reshape(18, 18)
        check(next(rows, None) is None, 'Trailing score rows')
    check(bank.min() >= 0 and np.all((bank.sum((2, 3)) > 0) & (bank.sum((2, 3)) <= SITES)),
          'Invalid raw count')
    return bank


def sources(root):
    folders = dict(winner=root.parent/'v143'/'winner', original=root/'original', fused=root/'fused')
    evidence = []
    for z in SEEDS:
        name = f'Real_v96_both_{z}.json'
        winner, original, fused = (time.load(folders[m]/name) for m in MODELS)
        kernel = fused.pop('kernel_hash')
        check(fused.pop('implementation') == 'fused' and original.pop('implementation') == 'original'
              and winner == original == fused, 'Mismatched inference record')
        check(winner['seed'] == z and winner['fold'] == 5 and winner['mode'] == 'winner' and
              winner['use_history'] and not (set(winner['train_scenes']) & set(SCENES)),
              'Wrong deployment setting')
        evidence.append(dict(seed=z, student=winner['sha256'], kernel=kernel,
                             current_kernel_match=kernel == sha(Path('tools/eval/lift_inference_v152.py'))))
    bank = {k: matrix(path/'counts.csv.gz') for k, path in folders.items()}
    hist = bank['original'][0].sum(-1)
    for value in bank.values():
        check((value.sum(-1) == hist[None, ...]).all(), 'Unpaired visible voxels')
    gt = {a: hist[j] for j, (s, a, t, k) in enumerate(ORDER) if k == 0}
    check(all(np.array_equal(hist[j], gt[t]) for j, (_, _, t, _) in enumerate(ORDER)),
          'Future visible counts disagree with the same current target')
    return bank, evidence


def score(cm):
    """Step-specific fixed 17-class semantics and binary geometry."""
    hit = np.diag(cm)
    iou = 100.*hit[:17]/np.maximum(1, (cm.sum(0)+cm.sum(1)-hit)[:17])
    groups = {n: iou[c] for n, c in CLASS.items()}
    groups['geo'] = 100.*cm[:17, :17].sum()/max(1, cm.sum()-cm[17, 17])
    groups['dynamic8'] = iou[[2, 3, 4, 5, 6, 7, 9, 10]].mean()
    return iou.mean(), groups


def raw_fields(cm):
    """Distinguish constants in the official raw metrics from fixed-denominator mIoU."""
    gt = cm.sum(1)
    pred = cm.sum(0)
    hit = cm.diagonal()
    union = gt+pred-hit
    iou = 100.*hit[:17]/np.maximum(1, union[:17])
    matched = cm[:17, :17].sum()
    check(gt[:17].sum() > 0, 'No occupied support')
    miou17, single = score(cm)
    return dict(miou=iou[union[:17] > 0].mean(), miou17=miou17,
                miou_present=iou[gt[:17] > 0].mean(), geo=single['geo'],
                precision=100.*matched/max(1, pred[:17].sum()),
                recall=100.*matched/max(1, gt[:17].sum()),
                ped_recall=100.*hit[7]/max(1, gt[7]), ped_precision=100.*hit[7]/max(1, pred[7]),
                ped_to_free=100.*cm[7, 17]/max(1, gt[7]), ped_count=int(gt[7]), ped=iou[7],
                car=iou[4], truck=iou[10], road=iou[11], walk=iou[13],
                classes=int((union[:17] > 0).sum()), dynamic8=single['dynamic8'],
                matched_accuracy=100.*hit[:17].sum()/max(1, matched))


def metric_tables(root, bank, metadata):
    """Audit all raw exporter summaries and record support under each denominator."""
    source = dict(winner=root.parent/'v143'/'winner', original=root/'original', fused=root/'fused')
    groups = {}
    for name in ('all', *SCENES):
        full = 'full_3d' if name == 'all' else 'full_3d/'+name
        for k in range(5):
            ids = [j for j, (s, a, _, step) in enumerate(ORDER)
                   if (name == 'all' or name == s) and step == k]
            if k == 0:
                groups[full, k] = ids
                ids = [j for j in ids if time.FRAMES[ORDER[j][1]][1] >= 2
                       and time.FRAMES[ORDER[j][1]][2] >= 4]
            groups[name, k] = ids
    entries, support = [], []
    for mode in MODELS:
        path = source[mode]/'metrics.csv'
        seen, gaps = set(), []
        for r in time.read(path):
            z, name, k = int(r['seed']), r['scene'], float(r['seconds'])*2
            ids = groups[name, k]
            check(int(r['anchors']) == len(ids) and (z, name, k) not in seen
                  and r['checkpoint_sha256'] == metadata[z]['student'] and
                  r['method'] == 'fixed_flux' and r['model'] == 'Real_v96_both', 'Metric record')
            seen.add((z, name, k))
            cm = bank[mode][z, ids].sum(0)
            expected = raw_fields(cm)
            gaps.extend(abs(float(r[key])-value) for key, value in expected.items())
            if mode == 'original' and z == 0:
                support.append(dict(scene=name, step=int(k), rows=len(ids), grid=len(ids)*SITES,
                                    visible=cm.sum(), occupied=cm[:17].sum(), free=cm[17].sum()))
        check(seen == {(z, s, k) for z in SEEDS for s, k in groups} and np.isfinite(gaps).all()
              and max(gaps) < 1.e-9, 'Raw metrics differ')
        entries.append(dict(mode=mode, rows=len(seen), fields=len(gaps), max_abs_error=max(gaps),
                            sha256=sha(path)))
    return dict(metric_checks=entries, support_per_seed=support)


def aggregate(bank, keep):
    current = []
    for k in range(5):
        take = [j for j, (s, _, _, step) in enumerate(ORDER) if s in keep and step == k]
        current.append(score(bank[take].sum(0)))
    active = [j for j, (s, _, _, k) in enumerate(ORDER) if s in keep and k == 1]
    aligned_current = score(bank[np.array(active)-1].sum(0))[0]
    f = [row[0] for row in current[1:]]
    out = dict(miou3d=current[0][0], anchors3d=aligned_current, **dict(zip(('f1', 'f2', 'f3', 'f4'), f)),
               miou4d=np.mean(f))
    for key, value in current[0][1].items():
        out[key+'_3d'] = value
        out[key+'_4d'] = np.mean([r[1][key] for r in current[1:]])
    return out


def recalc(bank, summary):
    groups = {'all': tuple(SCENES)}
    for s in SCENES:
        groups[s] = (s,)
        groups['without/'+s] = tuple(case for case in SCENES if case != s)
    scores = {}
    for mode in MODELS:
        for name, keep in groups.items():
            rows = [aggregate(bank[mode][z], keep) for z in SEEDS]
            for z in SEEDS:
                scores[mode, str(z), name] = rows[z]
            scores[mode, 'mean', name] = {k: (rows[0][k]+rows[1][k])/2 for k in rows[0]}
    seen = set()
    errors = []
    for file in ('paired', 'scene_seed', 'leave_one_out'):
        for row in time.read(summary/(file+'.csv')):
            key = row['run'], row.get('seed', 'mean'), row.get('scene', 'all')
            check(key not in seen and row['method'] == 'fixed_flux' and row['model'] == 'Real_v96_both',
                  'Duplicate score or method')
            seen.add(key)
            errors.extend(abs(float(row[n])-v) for n, v in scores[key].items())
    expected = {key for key in scores if key[1] != 'mean' or key[2] == 'all'}
    check(seen == expected and np.isfinite(errors).all() and max(errors) < 1.e-9,
          'Summary mismatch')
    rows = [dict(mode=m, seed=z, scene=s, **v) for (m, z, s), v in scores.items()]
    effects = []
    for m in ('fused', 'winner'):
        for s, z in itertools.product(groups, ('0', '1', 'mean')):
            ref = scores['original', z, s]
            data = scores[m, z, s]
            effects.append(dict(method=m, seed=z, scene=s, **{k: data[k]-ref[k] for k in ref}))
    return rows, effects, dict(score_rows=len(seen), score_fields=len(errors),
                               score_max_error=float(max(errors)))


def bounds(n, v, first, other):
    """Bounds on two Hamming distances to a common reference, per input.

    Split visible and all other positions before applying the triangle inequality.
    The multiclass upper bound allows two distinct wrong answers.
    """
    x, y = first
    u, w = other
    check(0 <= v <= n and all(0 <= a <= v and 0 <= b-a <= n-v for b, a in (first, other)),
          'Impossible visible error count')
    low = abs(y-w)+abs((x-y)-(u-w))
    high = min(v, y+w)+min(n-v, x-y+u-w)
    return dict(min_diff=low, max_diff=high, min_visible_diff=abs(y-w), max_visible_diff=min(v, y+w),
                max_common_visible=min(y, w), max_common=min(y, w)+min(x-y, u-w))


def observed_delta(cm, other):
    check(np.array_equal(cm.sum(-1), other.sum(-1)), 'Different supervision')
    delta = other-cm
    return int(np.abs(delta).sum()//2), delta


def transition(delta):
    """At exactly one reported mismatch, both old and new class are identified."""
    check(np.abs(delta).sum() == 2 and not delta.sum(-1).any(), 'Ambiguous transition')
    gt, old = np.argwhere(delta < 0)[0]
    _, new = np.argwhere(delta > 0)[0]
    return dict(gt=gt, original=old, fused=new,
                effect='corrected' if new == gt else ('lost' if old == gt else 'wrong_to_wrong'))


def errors(bank, labels, pairs):
    values = time.unique(labels, ((z, i, m) for z, i in time.KEYS for m in ('fused', 'repeat')),
                         lambda r: (int(r['seed']), int(r['index']), r['mode']))
    counts = {}
    perstep = Counter()
    for z, i in time.KEYS:
        pair = pairs[z, i]
        counts[z, i] = dict(seed=z, scene=pair['scene'], index=i, hot=pair['hot'], eligible=pair['eligible'],
                            n=5*SITES, scored=0, visible=0, fused_lower=0, winner_lower=0)
    changes = []
    for z in SEEDS:
        for j, (s, a, t, k) in enumerate(ORDER):
            rec = counts[z, a]
            cm = bank['original'][z, j]
            v = int(cm.sum())
            rec['visible'] += v
            rec['scored'] += SITES
            perstep[k] += v
            for name in ('fused', 'winner'):
                lower, delta = observed_delta(cm, bank[name][z, j])
                rec[name+'_lower'] += lower
                if name == 'fused' and lower:
                    changes.append(dict(seed=z, scene=s, anchor=a, target=t, step=k, **transition(delta)))
    for (z, i), rec in counts.items():
        n, v = rec['n'], rec['visible']
        all_counts = []
        check(rec['scored'] == SITES*(5 if rec['eligible'] else 1), 'Unscored future mismatch')
        for m in ('fused', 'repeat'):
            r = values[z, i, m]
            check(int(r['n']) == n and int(r['visible']) == v, 'Visible denominator mismatch')
            a, b = int(r['changed']), int(r['changed_visible'])
            rec[m+'_changes'], rec[m+'_visible'] = a, b
            all_counts.append((a, b))
        rec.update(bounds(n, v, *all_counts))
        check(rec['fused_lower'] == rec['fused_visible'] <= 1, 'Mismatch with reported label changes')
    rows = []
    masks = {'all': lambda r: True, 'hot': lambda r: r['hot'], 'warmup': lambda r: not r['hot'],
             'eligible': lambda r: r['eligible'], 'tail': lambda r: r['hot'] and not r['eligible']}
    for scene in SCENES:
        masks[scene] = lambda r, s=scene: r['scene'] == s
    for name, test in masks.items():
        for seed in ('both', 0, 1):
            matched = [r for (z, _), r in counts.items() if test(r) and (seed == 'both' or seed == z)]
            totals = {k: sum(r[k] for r in matched) for k in list(matched[0])[5:]}
            for m in ('fused', 'repeat'):
                totals[m+'_per_billion'] = 1.e9*totals[m+'_changes']/totals['n']
                totals[m+'_visible_per_billion'] = 1.e9*totals[m+'_visible']/totals['visible']
            rows.append(dict(subset=name, seed=seed, frames=len(matched), **totals))
    return dict(label_pairs=list(counts.values()), error_rates=rows, transitions=changes), dict(
        visible_by_step=[perstep[k] for k in range(5)], scored_rows=len(ORDER)*2,
        full_grid=rows[0]['n'], eligible_grid=rows[0]['scored'], visible=rows[0]['visible'])


def evidence_files(root):
    yield from (root/n for n in ('speed.csv', 'labels.csv', 'frames.csv'))
    for z in SEEDS:
        yield root/f'isolated_{z}.csv'
        yield root/f'kernel_{z}.json'
    for d in (root.parent/'v143'/'winner', root/'original', root/'fused'):
        yield d/'counts.csv.gz'
        for z in SEEDS:
            yield d/f'Real_v96_both_{z}.json'
    for name in ('paired', 'scene_seed', 'leave_one_out'):
        yield root/'summary'/(name+'.csv')
    for name in ('bench_rgb_lift_v152', 'lift_inference_v152', 'mini_scores', 'stream_priorocc',
                 'stream_trained_camera', 'camera_ingest'):
        yield Path('tools/eval')/(name+'.py')


def run(root, out):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use CPU only')
    pairs, tables, details = time.run(root)
    bank, metadata = sources(root)
    table, effects, stats = recalc(bank, root/'summary')
    label_tables, labels = errors(bank, time.read(root/'labels.csv'), pairs)
    files = [dict(path=str(p), sha256=sha(p)) for p in evidence_files(root)]
    tables.update(sources=metadata, scores=table, score_changes=effects, inputs=files, **label_tables)
    tables.update(metric_tables(root, bank, metadata))
    result = dict(**details, **stats, **labels, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        time.save(out/(name+'.csv'), rows)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=time.ROOT)
    parser.add_argument('--out', type=Path, default=time.ROOT.parent/'v157_speed')
    args = parser.parse_args()
    run(args.root, args.out)
