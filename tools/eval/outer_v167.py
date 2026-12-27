"""Audit v164 held-scene camera augmentation using counts and raw nuScenes labels.

The official trainer, reader, augmentation and reporter are not imported.
The v154 raw index and tensor identity helpers provide independent bindings.
"""
import argparse
import csv
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import outer_v154 as prior, sources_v154 as src, capture_v154 as capture


ARMS = ('longer', 'reflect')
SEEDS = (0, 1)
ENDS = ('3d', '4d', '2s')
EGO = ('slow', 'straight', 'turn')
PUBLISHED = ('miou', 'geo', 'ped', 'ped_recall', 'ped_precision', 'car', 'truck',
             'dynamic', 'no_truck')
GROUPS = {
    'miou': tuple(range(17)), 'dynamic': (2, 3, 4, 5, 6, 7, 9, 10),
    'small4': (2, 6, 7, 8), 'no_truck': tuple(k for k in range(17) if k != 10),
    'no_big_pair': tuple(k for k in range(17) if k not in (3, 10)),
    'no_top_v147': tuple(k for k in range(17) if k not in (3, 4, 11)),
    'dynamic_no_big_pair': (2, 4, 5, 6, 7, 9), 'ground': (11, 12, 13, 14),
}
SOURCES = prior.LOG_FILES + (
    Path(__file__).with_name('outer_camera_v164.py'),
    Path(__file__).with_name('protocol_v150.py'),
    Path('projects/mmdet3d_plugin/models/model_utils/priorocc_student_inputs.py'),
    Path('doc/priorocc_v164_plan.md'),
)
ROOT = src.ROOT/'v164'
WORK = src.BASE/'v164_finetune'
AUDIT = src.ROOT/'v167_outer'


def read_table(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def independent_schedule(indices, seed):
    """Reconstruct the order precommitted by the trainer before fitting."""
    batches = []
    for epoch in range(6):
        gen = np.random.default_rng(np.random.SeedSequence([131, seed, epoch]))
        order = gen.permutation(indices).tolist()
        batches.append([order[j:j+4] for j in range(0, len(order), 4)])
    return sha256(json.dumps(batches, separators=(',', ':')).encode()).hexdigest()


def exposure(indices, tokens, seed, mode):
    """Independent per-window augmentation parity, not a per-step training log."""
    src.check(mode in ARMS and len(indices) == len(set(indices)) > 0, 'Invalid fitting schedule')
    src.check(len({tokens[i] for i in indices}) == len(indices), 'Repeated window token')
    flips, visited = 0, 0
    for i in indices:
        for c in range(6):
            parity = [sha256(f'{tokens[i]}:{c}:{seed}:{epoch//2}'.encode()).digest()[0] % 2
                      for epoch in range(6)]
            flags = [int(mode == 'reflect' and (val+epoch) % 2)
                     for epoch, val in enumerate(parity)]
            src.check(sum(flags) == (3 if mode == 'reflect' else 0), 'Unbalanced camera')
            flips += sum(flags)
            visited += 6
    return dict(views=visited, flipped=flips, visits=len(indices)*6)


def check_training(curve, n):
    src.check(len(curve) == 6 and n in (137, 138), 'Incorrect epoch count or window count')
    for epoch, r in enumerate(curve):
        src.check(r['epoch'] == epoch+1 and r['actual_samples'] == n and
                  r['batches'] == (n+3)//4, 'Incomplete epoch')
        src.check('loss_foreground' not in r and len(r['first_norms']) == 6 and
                  min(r['first_norms']) > 0 and np.isfinite(r['first_norms']).all(),
                  'Unexpected teacher or disconnected gradient')
        expected = ('loss_occ', 'loss_depth', 'loss_pair', 'loss_pvg',
                    'loss_visible', 'loss_ray', 'loss_temporal')
        src.check(all(np.isfinite(r[k]) and r[k] > 0 for k in (
                  'seconds', 'peak_mib', 'reserved_mib', 'loss', *expected)), 'Bad training log')
        src.check(abs(sum(r[k] for k in expected)-r['loss']) < 1.e-5, 'Loss sum mismatch')
    return sum(r['batches'] for r in curve)


def signature_check(path, expected_state, steps):
    values, counters = prior.tensor_signatures(path)
    initial, parents = expected_state
    src.check(initial.keys() == values.keys() and all(initial[k][:2] == values[k][:2]
              for k in initial), 'Unexpected model shape or dtype')
    changed = {k for k in initial if initial[k] != values[k]}
    src.check('weights' not in changed and not any(
        k.startswith('encoder.') and k.endswith(('running_mean', 'running_var',
            'num_batches_tracked')) for k in changed), 'Class weights or frozen BN changed')
    src.check(parents and all(counters['spatial.'+k] == v+steps for k, v in parents.items()),
              'Unexpected optimizer length at spatial BN')
    counts = {prefix: sum(k.startswith(prefix+'.') for k in changed)
              for prefix in ('encoder', 'spatial', 'head')}
    src.check(min(counts.values()) > 0, 'Untrained component')
    return dict(spatial_bn=len(parents), **{'changed_'+k: v for k, v in counts.items()})


def preflight():
    names, tokens, anchors = src.chronology(src.RAW)
    hist, digests = src.target_bank(src.RAW, names, tokens)
    prior_frames = read_table(src.ROOT/'v154_sources'/'frames.csv')
    src.check(len(prior_frames) == len(digests)*3, 'Previous manifest incomplete')
    for item in prior_frames:
        i = int(item['frame'])
        src.check((item['token'], item['label_sha'], item['mask_sha']) ==
                  (tokens[i], *digests[i]), 'Changed raw GT')
    inputs = src.read(src.ROOT/'v154_sources'/'sources.json')['hashes']
    src.check(all(src.sha(Path(k)) == h for k, h in inputs.items()), 'Initialization files changed')
    origins = {}
    for fold in src.PAIRS:
        split = src.partition(names, anchors, fold)
        for seed in SEEDS:
            origins[fold, seed] = src.verify_origin(fold, seed, split, names, hist, inputs)
    with np.load(src.BASE/'student_backbone.npz', allow_pickle=False) as npz:
        encoder = {'encoder.'+k: prior.signature(npz[k]) for k in npz.files
                   if k not in ('depth_w', 'depth_b')}
    return names, tokens, anchors, hist, origins, encoder


def audit_binding(work):
    ref = src.read(work/'A_0_longer.json')['identity']['code']
    live = {f.name: src.sha(f) for f in SOURCES}
    src.check(ref.keys() == live.keys() and all(ref[k] == live[k] for k in
        ('v131_inputs.json', 'student_backbone.npz', 'priorocc_v164_plan.md',
         'protocol_v150.py', 'outer_camera_v164.py')), 'Core inputs or recipe changed')
    return ref, [dict(source=k, registered=ref[k], local=live[k], match=int(ref[k] == live[k]))
                 for k in sorted(live)]


def expected(fold, seed, mode, names, split, parent, weights, binding):
    train, active, held, _ = split
    return dict(fold=fold, seed=seed, mode=mode, batch=4, epochs=6, samples=4096,
                train_frames=train, anchors=active, training=sorted({names[i] for i in train}),
                held=held, spatial=parent['spatial'], routes=parent['routes'],
                teacher_during_finetune=False, weights=weights.tolist(),
                initial_student='Real_v109_both', variant='Real_v96_both',
                initial_lr=dict(spatial=.0001, readout=.003, encoder=.00001),
                order_sha256=independent_schedule(active, seed), code=binding)


def verify_record(path, expected, tokens, baseline):
    meta = src.read(path.with_suffix('.json'))
    prior.verify_identity(meta['identity'], expected)
    src.check(set(meta['identity']) == set(expected) | {'torch'} and
              isinstance(meta['identity']['torch'], str), 'Unexpected recipe fields')
    src.check(meta['sha256'] == src.sha(path), 'Checkpoint digest mismatch')
    ids = expected['anchors']
    seed, mode = expected['seed'], expected['mode']
    src.check(meta['exposure'] == exposure(ids, tokens, seed, mode), 'View exposure differs')
    steps = check_training(meta['training'], len(ids))
    state = signature_check(path, baseline, steps)
    record = dict(fold=expected['fold'], seed=seed, mode=mode, updates=steps,
                  torch=meta['identity']['torch'],
                  weights=meta['sha256'], initial_space=expected['spatial'],
                  initial_readout=expected['routes'], schedule=expected['order_sha256'],
                  temporal_draws=len(ids)*6*5*4096,
                  seconds=sum(row['seconds'] for row in meta['training']),
                  peak=max(r['peak_mib'] for r in meta['training']),
                  reserved=max(r['reserved_mib'] for r in meta['training']),
                  **state, **meta['exposure'])
    return meta, record


def read_counts(root, key, meta, grid, hist):
    path = root/(key+'.npz')
    record = src.read(root/(key+'.json'))
    src.check(record.pop('counts') == src.sha(path) and record == meta, 'Unmatched replay')
    with np.load(path, allow_pickle=False) as archive:
        src.check(set(archive.files) == {'index', 'counts'}, 'Unexpected score file')
        indices, cm = archive['index'], archive['counts']
    prior.verify_index(indices, cm, grid, hist)
    return cm


def ego_status(delta):
    """v130's threshold on the immediately preceding measured pose increment."""
    if np.linalg.norm(delta[:2, 3]) < .4:
        return 'slow'
    angle = np.degrees(np.arctan2(delta[1, 0], delta[0, 0]))
    return 'turn' if abs(angle) >= 1 else 'straight'


def anchor_groups(tokens, anchors):
    _, raw = capture.metadata(tokens)
    return {i: ego_status(capture.relative(raw[i][capture.TOP][1], raw[i-1][capture.TOP][1]))
            for i in anchors}


def load_panel(root, work, partial=False):
    names, tokens, anchors, hist, origins, encoder = preflight()
    binding, sources = audit_binding(work)
    bank = {a: np.zeros((2, 6, 5, 18, 18), np.int64) for a in ARMS}
    grouped = {a: np.zeros((2, len(EGO), 5, 18, 18), np.int64) for a in ARMS}
    kinds = anchor_groups(tokens, anchors)
    ledger, students = [], []
    for fold in src.PAIRS:
        split = src.partition(names, anchors, fold)
        train, active, held, test = split
        weights = src.occupied_weights(hist[train])
        grid = src.expected_index(held, test)
        scene_ids = [src.SIX.index(names[i]) for i in grid[:, 0]]
        paired_ids = np.array([i in kinds for i in grid[:, 0]])
        ego_ids = [EGO.index(kinds[i]) for i in grid[paired_ids, 0]]
        for a, t, k in grid:
            ledger.append(dict(fold=fold, scene=names[a], anchor=a, target=t, step=k,
                               ego=kinds.get(a, ''), visible=int(hist[t].sum()),
                               **dict(zip(src.LABELS, hist[t]))))
        for seed in SEEDS:
            origin = origins[fold, seed]
            parent = src.ROOT/f'v130_spatial_{fold}_{seed}'
            baseline = prior.expected_state(parent, encoder, weights)
            paired = []
            for mode in ARMS:
                key = f'{fold}_{seed}_{mode}'
                file = work/(key+'.pt')
                if partial and not file.with_suffix('.json').is_file():
                    continue
                recipe = expected(fold, seed, mode, names, split, origin, weights, binding)
                meta, row = verify_record(file, recipe, tokens, baseline)
                paired.append({k: v for k, v in meta['identity'].items() if k != 'mode'})
                students.append(row)
                if not partial:
                    cm = read_counts(root, key, meta, grid, hist)
                    np.add.at(bank[mode][seed], (scene_ids, grid[:, 2]), cm)
                    np.add.at(grouped[mode][seed], (ego_ids, grid[paired_ids, 2]), cm[paired_ids])
            src.check(not paired or all(p == paired[0] for p in paired), 'Unpaired recipes')
    src.check(len(ledger) == len({(r['anchor'], r['step']) for r in ledger}) == 1066,
              'Unexpected target coverage')
    src.check(len(students) == len({s['weights'] for s in students}), 'Duplicate models')
    src.check(len({s['torch'] for s in students}) <= 1, 'Unmatched framework versions')
    if not partial:
        src.check(len(students) == 12, 'Insufficient models')
        ref = bank[ARMS[0]][0].sum(-1)
        src.check(all(np.array_equal(ref, rows.sum(-1)) for arr in bank.values() for rows in arr),
                  'Unpaired raw target volumes')
        src.check(all(np.array_equal(grouped[a].sum(1)[:, 1:], bank[a].sum(1)[:, 1:])
                      for a in ARMS), 'Missing complete-window forecasts')
    return bank, students, ledger, sources, grouped


def metrics(m):
    """For a seed and step, use full free row/column, macro average nonfree only."""
    m = np.asarray(m)
    src.check(m.shape == (18, 18) and m.dtype.kind in 'iu' and m.min() >= 0, 'Invalid raw counts')
    gt, pred = m.sum(axis=1), m.sum(axis=0)
    tp = np.diag(m)
    iou = 100.*tp[:17]/np.maximum(1, (gt+pred-tp)[:17])
    occupied = m[:17, :17].sum()
    result = {key: float(iou[list(group)].mean()) for key, group in GROUPS.items()}
    result.update(geo=100.*occupied/max(1, m.sum()-m[17, 17]),
                  geo_precision=100.*occupied/max(1, pred[:17].sum()),
                  geo_recall=100.*occupied/max(1, gt[:17].sum()),
                  ped_recall=100.*tp[7]/max(1, gt[7]), ped_precision=100.*tp[7]/max(1, pred[7]),
                  car=iou[4], ped=iou[7], truck=iou[10], bus=iou[3],
                  truck_as_bus=m[10, 3], bus_as_truck=m[3, 10],
                  truck_tp=tp[10], bus_tp=tp[3], truck_gt=gt[10], bus_gt=gt[3],
                  truck_as_free=m[10, 17], bus_as_free=m[3, 17],
                  free_as_truck=m[17, 10], free_as_bus=m[17, 3],
                  truck_as_bus_rate=100.*m[10, 3]/max(1, gt[10]),
                  bus_as_truck_rate=100.*m[3, 10]/max(1, gt[3]))
    return result, iou


def aggregate(data):
    """data is [5, 18, 18], counts over the retained scenes, never score-averaged scenes."""
    src.check(data.shape == (5, 18, 18), 'Missing horizon')
    stats, classes = zip(*(metrics(m) for m in data))
    summary, parts = {}, {}
    for end, ix in [('3d', [0]), ('4d', [1, 2, 3, 4]), ('2s', [4])]:
        for key in stats[0]:
            summary[key+'_'+end] = float(np.mean([stats[i][key] for i in ix]))
        parts[end] = np.mean([classes[i] for i in ix], axis=0)
    for step in range(1, 5):
        summary[f'f{step}'] = stats[step]['miou']
    return summary, parts


def averaging(items):
    return {k: (items[0][k]+items[1][k])*.5 for k in items[0]}


def difference(a, b):
    return {k: a[k]-b[k] for k in a}


def geography():
    meta = src.RAW/'v1.0-mini'
    records = {r['name']: r['log_token'] for r in src.read(meta/'scene.json')}
    maps = {r['token']: r['location'] for r in src.read(meta/'log.json')}
    same_log, different_map = [], []
    for fold, held in src.PAIRS.items():
        train = [s for s in src.SIX if s not in held]
        for s in held:
            if records[s] in {records[t] for t in train}:
                same_log.append(s)
            if maps[records[s]] not in {maps[records[t]] for t in train}:
                different_map.append(s)
    return tuple(same_log), tuple(different_map)


def subsets():
    yield 'all', src.SIX
    yield from src.PAIRS.items()
    for name in src.SIX:
        yield name, (name,)
    for fold, pair in src.PAIRS.items():
        yield 'without_'+fold, tuple(x for x in src.SIX if x not in pair)
    for name in src.SIX:
        yield 'without_'+name, tuple(x for x in src.SIX if x != name)
    same, different = geography()
    yield 'separate_logs', tuple(x for x in src.SIX if x not in same)
    yield 'same_logs', same
    yield 'different_maps', different


def supports(ledger):
    """Raw visible support for each scored subset, retaining all horizons."""
    out = []
    for subset, members in subsets():
        for step in range(5):
            rows = [r for r in ledger if r['scene'] in members and int(r['step']) == step]
            counts = {k: sum(int(r[k]) for r in rows) for k in src.LABELS}
            src.check(rows and sum(counts.values()) == sum(int(r['visible']) for r in rows),
                      'Incomplete visible support')
            out.append(dict(subset=subset, step=step, count=len(rows), scenes='|'.join(members),
                       absent='|'.join(k for k in src.LABELS[:17] if not counts[k]), **counts))
    return out


def matched_horizons(grouped, ledger):
    """Use the *same* 206 anchors at t=0 and at every future step."""
    table = []
    for name in ('complete', *EGO):
        selected = list(range(len(EGO))) if name == 'complete' else [EGO.index(name)]
        rows = [r for r in ledger if r['step'] == 0 and r['ego'] in {EGO[i] for i in selected}]
        src.check(rows and (name != 'complete' or len(rows) == 206), 'Invalid ego partition')
        values = {}
        for mode in ARMS:
            for seed in SEEDS:
                cm = grouped[mode][seed, selected].sum(0)
                src.check(np.array_equal(cm[0].sum(-1), [sum(r[k] for r in rows)
                          for k in src.LABELS]), 'Mismatched ego support')
                values[mode, seed] = aggregate(cm)[0]
            values[mode, 'mean'] = averaging([values[mode, s] for s in SEEDS])
        for seed in (*SEEDS, 'mean'):
            values['delta', seed] = difference(values['reflect', seed], values['longer', seed])
            for mode in (*ARMS, 'delta'):
                vals = values[mode, seed]
                rec = dict(group=name, anchors=len(rows), seed=seed, mode=mode,
                           future_minus_now=vals['miou_4d']-vals['miou_3d'],
                           two_minus_now=vals['miou_2s']-vals['miou_3d'])
                rec.update({'n_'+s[-4:]: sum(r['scene'] == s for r in rows) for s in src.SIX})
                table.append(dict(**rec, **vals))
    return table


def make_tables(bank):
    scores, contrasts, classes = [], [], []
    for name, members in subsets():
        idx = [src.SIX.index(n) for n in members]
        row = dict(subset=name, scenes='|'.join(members))
        measure, iou = {}, {}
        for arm in ARMS:
            for seed in SEEDS:
                measure[arm, seed], iou[arm, seed] = aggregate(bank[arm][seed, idx].sum(axis=0))
            measure[arm, 'mean'] = averaging([measure[arm, s] for s in SEEDS])
            iou[arm, 'mean'] = averaging([iou[arm, s] for s in SEEDS])
            for seed in (*SEEDS, 'mean'):
                scores.append(dict(**row, seed=seed, mode=arm, **measure[arm, seed]))
        for seed in (*SEEDS, 'mean'):
            changes = difference(measure['reflect', seed], measure['longer', seed])
            detail = difference(iou['reflect', seed], iou['longer', seed])
            for end in ENDS:
                d = detail[end]
                np.testing.assert_allclose(d.mean(), changes['miou_'+end], rtol=0, atol=1.e-11)
                best = np.argsort(-d, kind='stable')[:3]
                changes['drop_top3_'+end] = float(np.delete(d, best).mean())
                changes['dropped_'+end] = '|'.join(src.LABELS[i] for i in best)
            contrasts.append(dict(**row, seed=seed, **changes))
            for j, category in enumerate(src.LABELS[:17]):
                entry = dict(**row, seed=seed, class_id=j, label=category)
                for end in ENDS:
                    entry['longer_'+end] = iou['longer', seed][end][j]
                    entry['reflect_'+end] = iou['reflect', seed][end][j]
                    entry['delta_'+end] = detail[end][j]
                    entry['omit_'+end] = np.delete(detail[end], j).mean()
                classes.append(entry)
    return scores, contrasts, classes


def allocate_errors(longer, reflect):
    """Exactly partition the *pooled* IoU delta across scene-level error cells.

    With the same raw GT, union = GT + FP. Use v150's symmetric difference
    of TP * (1/U) for comparability. Removing an i->j error reduces FN_i
    and FP_j. The two terms below account for its contribution to the
    pooled 17-class score in points, keeping denominators fixed across scenes.
    """
    src.check(longer.shape == reflect.shape and longer.ndim == 5 and
              longer.shape[-2:] == (18, 18), 'Invalid pair dimensions')
    src.check(all(a.dtype.kind in 'iu' and a.min() >= 0 for a in (longer, reflect))
              and np.array_equal(longer.sum(-1), reflect.sum(-1)), 'Different target support')

    def pooled(a):
        m = a.sum(axis=1, keepdims=True)
        hit = np.diagonal(m, axis1=-2, axis2=-1)
        union = np.maximum(1, m.sum(-1)+m.sum(-2)-hit)
        return union.astype(np.float64), hit.astype(np.float64)

    x, a = pooled(longer)
    y, b = pooled(reflect)
    wt_tp = (50./17)*(1/x+1/y)
    wt_fp = (50./17)*(a+b)/(x*y)
    wt_tp[..., 17] = wt_fp[..., 17] = 0
    saved = longer.astype(np.int64)-reflect.astype(np.int64)
    ix = np.arange(18)
    saved[..., ix, ix] = 0
    fn = saved*wt_tp[..., :, None]
    fp = saved*wt_fp[..., None, :]
    by_class = fn.sum((1, 4))+fp.sum((1, 3))
    np.testing.assert_allclose(by_class[..., :17], (b/y-a/x)[:, 0, :, :17]*(100./17),
                               atol=1.e-12, rtol=0)
    src.check(not np.any(by_class[..., 17]), 'Free class entered the macro average')
    return fn, fp


def contribution_tables(bank):
    """Fixed pooled denominators answer a different question from subset scoring."""
    longer, reflect = bank['longer'], bank['reflect']
    fn, fp = allocate_errors(longer, reflect)
    contributions, flows = [], []
    for name, members in subsets():
        if name.startswith('without_'):
            continue
        idx = [src.SIX.index(n) for n in members]
        cells = [x[:, idx].sum(1) for x in (longer, reflect, fn, fp)]
        for seed in (*SEEDS, 'mean'):
            row = dict(subset=name, seed=seed, scenes='|'.join(members))
            source = [x.mean(axis=0) if seed == 'mean' else x[seed] for x in cells]
            details = {}
            for end, ix in [('3d', [0]), ('4d', [1, 2, 3, 4]), ('2s', [4])]:
                org, aug, miss, false = [x[ix].mean(axis=0) for x in source]
                signed = miss+false
                by_class = miss.sum(-1)+false.sum(-2)
                m = {key: by_class[list(group)].mean()*17 for key, group in GROUPS.items()}
                m.update(occupied_as_free=signed[:17, 17].sum(),
                         free_as_occupied=signed[17, :17].sum(),
                         occupied_confusion=signed[:17, :17].sum(),
                         bus_as_truck=signed[3, 10], truck_as_bus=signed[10, 3],
                         truck_fn=miss[10].sum(), truck_fp=false[:, 10].sum(),
                         bus_fn=miss[3].sum(), bus_fp=false[:, 3].sum(),
                         ped_fn=miss[7].sum(), ped_fp=false[:, 7].sum())
                np.testing.assert_allclose(signed.sum(), m['miou'], atol=1.e-12, rtol=0)
                row.update({k+'_'+end: float(v) for k, v in m.items()})
                if seed == 'mean' and name in ('all', 'separate_logs', 'same_logs'):
                    for i, j in zip(*np.nonzero(org+aug)):
                        if i == j:
                            continue
                        entry = details.setdefault((i, j), dict(subset=name, gt=src.LABELS[i],
                                                               pred=src.LABELS[j]))
                        for k, v in zip(('longer', 'reflect', 'truth_pp', 'pred_pp', 'miou_pp'),
                                        (org, aug, miss, false, signed)):
                            entry[k+'_'+end] = v[i, j]
            contributions.append(row)
            for entry in details.values():
                for end in ENDS:
                    for k in ('longer', 'reflect', 'truth_pp', 'pred_pp', 'miou_pp'):
                        entry.setdefault(k+'_'+end, 0.)
                flows.append(entry)
    return contributions, flows


def fold_swaps(bank):
    """Two seeds and all steps move together. Overlapping folds preclude an IID test."""
    rows = []
    for flags in itertools.product([0, 1], repeat=3):
        switch = {s: f for f, pair in zip(flags, src.PAIRS.values()) for s in pair}
        mask = np.asarray([switch[n] for n in src.SIX])[None, :, None, None, None]
        a, b = bank['reflect'], bank['longer']
        contrasts = []
        for s in SEEDS:
            x = np.where(mask, b, a)[s].sum(0)
            y = np.where(mask, a, b)[s].sum(0)
            contrasts.append(difference(aggregate(x)[0], aggregate(y)[0]))
        m = averaging(contrasts)
        rows.append(dict(swapped=''.join(map(str, flags)), **{k: m['miou_'+k] for k in ENDS}))
    return rows


def check_official(root, scores):
    names = {'all', *src.PAIRS, *src.SIX}
    table = {(r['mode'], str(r['seed']), r['subset']): r for r in scores if r['subset'] in names}
    seen, diff = set(), []
    for name in ('summary.csv', 'by_seed.csv'):
        for record in read_table(root/name):
            key = record['mode'], record.get('seed', 'mean'), record['subset']
            src.check(key in table and key not in seen, 'Unknown or duplicate summary row')
            seen.add(key)
            for metric, end in itertools.product(PUBLISHED, ENDS):
                k = metric+'_'+end
                diff.append(abs(table[key][k]-float(record[k])))
    src.check(seen == set(table) and len(seen) == 60 and np.isfinite(diff).all()
              and max(diff) < 1.e-8, 'Published and recomputed scores differ')
    return dict(summary_rows=len(seen), summary_fields=len(diff), maximum_error=max(diff))


def run(out, root, work, partial):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    bank, students, ledger, sources, grouped = load_panel(root, work, partial)
    print('Verified', len(students), 'students and', len(ledger), 'target slots', flush=True)
    if partial:
        print(sources)
        return
    scores, contrasts, classes = make_tables(bank)
    matched = matched_horizons(grouped, ledger)
    contributions, flows = contribution_tables(bank)
    for a, b in zip((r for r in contrasts if r['subset'] == 'all'),
                    (r for r in contributions if r['subset'] == 'all')):
        for metric, end in itertools.product(GROUPS, ENDS):
            key = metric+'_'+end
            src.check(a['seed'] == b['seed'] and abs(a[key]-b[key]) < 1.e-11,
                      'Pooled allocation disagrees with independent score')
    swaps = fold_swaps(bank)
    official = check_official(root, scores)
    visible = [sum(r['visible'] for r in ledger if r['step'] == i) for i in range(5)]
    summary = dict(**official, matrices=len(ledger)*len(ARMS)*len(SEEDS),
                   visible_by_horizon=list(map(int, visible)), visible_per_seed_arm=int(sum(visible)),
                   capture_sources=len(sources), source_matches=sum(x['match'] for x in sources),
                   peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    src.check(not torch.cuda.is_initialized(), 'Unexpected GPU usage')
    out.mkdir(parents=True, exist_ok=False)
    for key, rows in [('students', students), ('ledger', ledger), ('sources', sources),
                      ('supports', supports(ledger)), ('matched', matched),
                      ('scores', scores), ('contrasts', contrasts), ('classes', classes),
                      ('fold_swaps', swaps), ('contributions', contributions), ('flows', flows)]:
        src.save(out/(key+'.csv'), rows)
    (out/'checks.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)
    for row in contrasts:
        if row['seed'] == 'mean' and row['subset'] in ('all', *src.PAIRS, 'separate_logs', 'same_logs'):
            print(row['subset'], *(round(row['miou_'+tag], 6) for tag in ENDS))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--work', type=Path, default=WORK)
    ap.add_argument('--out', type=Path, default=AUDIT)
    ap.add_argument('--partial', action='store_true', help='Audit finished checkpoints only. No output.')
    args = ap.parse_args()
    run(args.out, args.root, args.work, args.partial)
