"""Pair two completed v175 students and independently rescore their v173 timelines."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import counts_v179 as score
from tools.eval.counts_v179 import check, read, digest

ARCHIVE = ROOT/'experiment_reports/v150/reflect'
MINI = ROOT/'experiment_reports/v173_index'
COMMON = set('''bench_priorocc_window check_priorocc_v7_images ego_motion eval_real_nuscenes_mini
eval_real_nuscenes_v7 fit_prior_decisions forecast_paths forecast_priorocc_mini
forecast_semantic_transport path_kernel priorocc_camera_core priorocc_joint
priorocc_student_inputs priorocc_student_window priorocc_surface_pairs priorocc_v6 priorocc_v7
protocol_v150 stream_v175 student_run_v175 tables_v173 train_camera_mini transport_kernel
windows_v173'''.split())
MEAN = ('raymean', 'nopair', 'mean_nopair')
HISTORY = ('direct', 'trade', 'ego_local', 'pooled')
PAIR = ('projected_pair', 'uncentered_pair')
CUTS = ('cuts_joint', 'cuts_independent', 'cuts_marginal')
HEIGHT = ('joint_z', 'coarse_z', 'product_z')
EXTRA = {'reflect': set(), 'longer': set()}
for modes, version, helper in ((MEAN, 166, 'audit_live_pairing'), (HISTORY, 171, 'semantic_history_v171'),
                               (PAIR, 176, 'assignment_v176'), (CUTS, 177, 'projection_score_v177'),
                               (HEIGHT, 180, 'vertical_v180')):
    EXTRA.update({m: {f'protocol_v{version}', helper} for m in modes})
BASE_LOSSES = set('loss_occ loss_depth loss_pair loss_pvg loss_visible loss_ray loss_temporal'.split())
KERNEL = 'head.vertical.kernel'


def signature(record):
    check(set(record) == set('''version data initialization mode batch epochs samples seed train_windows
             validation_frames train_id val_id origins torch code runtime learning_rates'''.split()),
          'Unexpected v175 signature fields')
    mode = record['mode']
    check(mode in EXTRA and record['version'] == 'v175' and record['data'] in ('v1.0-mini', 'v1.0-trainval')
          and record['initialization'] in ('mini', 'backbone'), 'Unknown protocol')
    check(all(type(record[k]) is int and record[k] > 0 for k in
              ('batch', 'epochs', 'train_windows', 'validation_frames'))
          and type(record['seed']) is int and record['seed'] in (0, 1) and record['samples'] == 4096
          and record['learning_rates'] == [.0001, .003, .00001], 'Wrong training budget')
    origins = record['origins']
    if record['initialization'] == 'mini':
        source = read(ARCHIVE/f"Real_v96_both_{record['seed']}.json")
        check(origins == {k: source[k+'_origin'] for k in ('backbone', 'spatial', 'route')},
              'Noncanonical mini backbone, spatial or temporal origin')
    else:
        check(set(origins) == {'backbone'}, 'Backbone run has extra initializers')
    check(set(record['runtime']) == {'numpy', 'Pillow', 'torchvision', 'triton'}
          and all(isinstance(v, str) and v for v in [record['torch'], *record['runtime'].values()]),
          'Incomplete software versions')
    code = record['code']
    check(set(code) == {k+'.py' for k in COMMON | EXTRA[mode]}, 'Wrong code inventory for '+mode)
    hashes = [*origins.values(), record['train_id'], record['val_id'], *code.values()]
    check(all(re.fullmatch('[0-9a-f]{64}', h) for h in hashes)
          and record['train_id'] != record['val_id'], 'Malformed run identity')


def compatible(a, b):
    signature(a)
    signature(b)
    for key in sorted((a.keys() | b.keys())-{'code', 'mode'}):
        check(key in a and key in b and a[key] == b[key], 'Unmatched '+key)
    for name in sorted(a['code'].keys() & b['code'].keys()):
        check(a['code'][name] == b['code'][name], 'Different code in '+name)
    modes = {a['mode'], b['mode']}
    check('longer' not in modes or modes <= {'reflect', 'longer'}, 'Mixed augmentation and method')


def check_curves(sig, rows):
    n, size, mode = sig['train_windows'], sig['batch'], sig['mode']
    steps = (n+size-1)//size
    losses, flags, stats = BASE_LOSSES.copy(), {}, set()
    if mode in MEAN:
        flags['v166_mean'] = int(mode != 'nopair')
        if mode != 'raymean':
            losses.remove('loss_pair')
    elif mode in HISTORY:
        flags['history_'+mode] = 1
    elif mode in PAIR:
        flags['v176_projected'] = int(mode == 'projected_pair')
        stats.update(('v176_win', 'v176_shift', 'v176_positive', 'v176_original', 'v176_pairs'))
    elif mode in CUTS:
        losses.remove('loss_pair')
        losses.update(('loss_cut_geometry', 'loss_'+mode))
    elif mode in HEIGHT:
        flags['readout_'+mode] = 1
    check(len(rows) == sig['epochs'], 'Partial training curves')
    for epoch, row in enumerate(rows, 1):
        expected = dict(epoch=epoch, n=n, batches=steps, **flags)
        check(set(row) == expected.keys() | losses | stats | {'loss', 'norm'}
              and all(type(v) in (int, float) and math.isfinite(v) for v in row.values())
              and all(row[k] == v for k, v in expected.items()), f'Wrong epoch or arm markers at {epoch}')
        check(min(row[k] for k in ('norm', 'loss_occ', 'loss_depth', 'loss_temporal')) > 0
              and all(row[k] >= 0 for k in losses)
              and math.isclose(row['loss'], sum(row[k] for k in losses), abs_tol=1.e-5, rel_tol=1.e-5),
              f'Inconsistent loss at {epoch}')
        if mode in PAIR:
            check(min(row[k] for k in ('loss_pair', 'v176_pairs', 'v176_original')) > 0
                  and all(0 <= row[k] <= 1 for k in ('v176_win', 'v176_shift', 'v176_positive')),
                  'Invalid pair objective diagnostics')
    return steps*len(rows)


# Both archived v150 seeds share the same 445-tensor schema and frozen encoder BN.
SCHEMA = '441606e1d7e10433d25a8af4bb63e13a0897dcc438418b115f8173630cb0cc85'
FROZEN = '873331950bb7ea747883851aa6794618227ab276959d5306ec09d7e9dac6ee65'


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True, mmap=True)


def schema(state):
    rows = sorted((k, list(v.shape), str(v.dtype)) for k, v in state.items() if k != KERNEL)
    return sha256(json.dumps(rows).encode()).hexdigest()


def check_model(state, sig, index, steps):
    check(all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values())
          and schema(state) == SCHEMA, 'Unexpected student state or non-finite values')
    check((KERNEL in state) == (sig['mode'] in HEIGHT), 'Unexpected height path')
    if KERNEL in state:
        kernel = state[KERNEL]
        check(kernel.shape == (17, 2, 9) and kernel.dtype == torch.float32
              and (kernel.abs().sum((0, 2)) > 0).all(), 'Invalid or inactive height path')
    w = state['weights']
    check(w.shape == (18,) and w[-1] == 1 and (w > 0).all()
          and (index['training_weights'] is None or w.tolist() == index['training_weights']),
          'Training class weights disagree with v173')
    frozen = sha256(b''.join(state[k].numpy().tobytes() for k in sorted(state)
                    if k.startswith('encoder.') and k.endswith(('num_batches_tracked', 'running_mean',
                                                                'running_var')))).hexdigest()
    if sig['initialization'] == 'mini':
        check(frozen == FROZEN, 'Changed frozen mini encoder BN')
    counters = {int(v) for k, v in state.items() if k.startswith('spatial.')
                and k.endswith('num_batches_tracked')}
    check(counters == {steps+(1452 if sig['initialization'] == 'mini' else 0)},
          'Spatial BN counters disagree with update count')
    return dict(frozen_bn=frozen, class_weights=w.tolist())


def final_slot(folder, sig, model, curves, steps, index, required):
    pointer = folder/'current.json'
    if not pointer.is_file():
        check(not required and not any(folder.glob('slot*.pt')), 'Missing final checkpoint pointer')
        return None
    record = read(pointer)
    check(record['identity'] == sig and record['step'] == steps
          and record['file'] in ('slot0.pt', 'slot1.pt'), 'Stale final checkpoint')
    path = folder/record['file']
    check(digest(path) == record['sha256'], 'Invalid checkpoint checksum')
    slot = load(path)
    check(slot['identity'] == sig and slot['state'] == dict(step=steps, curves=curves, samples=0, stats={}),
          'Final checkpoint and student curves disagree')
    check(slot['model'].keys() == model.keys() and all(slot['model'][k].dtype == v.dtype
          and torch.equal(v, slot['model'][k]) for k, v in model.items()), 'Student differs from final slot')
    visits = slot['visits']
    order = np.random.default_rng(np.random.SeedSequence([131, sig['seed'], 0])).permutation(len(index['train']))
    check(visits == dict.fromkeys(index['train'], sig['epochs'])
          and list(visits) == [index['train'][i] for i in order], 'Unexpected visits or first epoch order')
    schedule, opt = slot['schedule'], slot['opt']
    check(schedule['last_epoch'] == schedule['T_max'] == steps and schedule['base_lrs'] == sig['learning_rates']
          and [g['initial_lr'] for g in opt['param_groups']] == sig['learning_rates']
          and all(g['weight_decay'] == .0001 and g['fused'] and g['lr'] == 0 for g in opt['param_groups']),
          'Final scheduler or optimizer configuration mismatch')
    # Some parameters are unused by design. Check the optimizer's active groups.
    for group in opt['param_groups']:
        active = [opt['state'][k] for k in group['params'] if k in opt['state']]
        check(active and all(0 < float(r['step']) <= steps for r in active)
              and max(float(r['step']) for r in active) == steps, 'Missing optimizer updates')
    return dict(sha256=record['sha256'],
                optimizer=[{k: v for k, v in g.items() if k != 'params'} for g in opt['param_groups']])


def arm(folder, evaluation, sig, index, required):
    saved = read(folder/'student.json')
    path = folder/'student.pt'
    check(saved['identity'] == sig and saved['sha256'] == digest(path), 'Unmatched student identity or file')
    steps = check_curves(sig, saved['curves'])
    model = load(path)
    evidence = check_model(model, sig, index, steps)
    slot = final_slot(folder, sig, model, saved['curves'], steps, index, required)
    del model
    counts, matrix_hash = score.validate(evaluation, saved['sha256'], index)
    result = dict(steps=steps, checkpoint=slot, student=saved['sha256'], counts=matrix_hash,
                  identity=sig, curves=digest(folder/'student.json'), scores=digest(evaluation/'scores.json'),
                  model_checks=evidence)
    return counts, result


def pair(reference, candidate, out, *, index=None, reference_eval=None, candidate_eval=None,
         require_checkpoint=False):
    """Refuse mismatched inputs before creating an output directory."""
    if out.exists():
        raise FileExistsError('Choose a fresh output directory')
    check(reference.resolve() != candidate.resolve(), 'Two independent run directories required')
    a, b = (read(p/'run.json') for p in (reference, candidate))
    compatible(a, b)
    mini = a['data'] == 'v1.0-mini'
    check(index is not None or mini, 'Pass the full v173 --index')
    index = index or MINI
    data = score.inventory(index, a)
    if a['initialization'] == 'mini':
        source = read(ARCHIVE/f"Real_v96_both_{a['seed']}.json")
        check(set(source['train_scenes']) <= data['train_scenes'], 'Warm start outside training split')
    reference_eval = reference_eval or reference/'evaluation'
    candidate_eval = candidate_eval or candidate/'evaluation'
    check(reference_eval.resolve() != candidate_eval.resolve(), 'Shared evaluation directory')
    left, ref = arm(reference, reference_eval, a, data, require_checkpoint)
    right, cand = arm(candidate, candidate_eval, b, data, require_checkpoint)
    check(ref['model_checks'] == cand['model_checks'], 'Different frozen BN or class weights')
    if ref['checkpoint'] and cand['checkpoint']:
        check(ref['checkpoint']['optimizer'] == cand['checkpoint']['optimizer'],
              'Different optimizer group options')
    check(a['mode'] == b['mode'] or ref['student'] != cand['student'],
          'Same weight file cannot bind scores to distinct modes')
    if mini:
        score.mini_support(ARCHIVE/'counts.csv.gz', data, left, a['seed'])
    tables = score.reports(left, right, data)
    checks = dict(reference=ref, candidate=cand, index={k: digest(index/k) for k in
                  ('manifest.json', 'train.csv', 'val.csv')}, checked_both_slots=bool(ref['checkpoint']
                  and cand['checkpoint']), archived_mini_support=mini, validation_scenes=len(set(data['scenes'])),
                  shared_log_frames=int(data['shared'].sum()), anchors=int(data['valid'][:, 1].sum()),
                  training_weights_from_index=data['training_weights'] is not None,
                  support_sha256=digest(ARCHIVE/'counts.csv.gz') if mini else None,
                  identical_export=ref['student'] == cand['student'],
                  limitations=['GT class histograms cannot verify voxel coordinates or input pixels.',
                               'Visit insertion order covers epoch one only.',
                               'No per-step cost or latency is recorded in these v175 files.'])
    out.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        if not rows:
            continue
        with (out/(name+'.csv')).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    (out/'audit.json').write_text(json.dumps(checks, allow_nan=False, indent=2)+'\n', encoding='utf-8')
    return tables['summary']


def main():
    p = ArgumentParser(description=__doc__)
    for k in ('reference', 'candidate', 'out', 'index', 'reference-eval', 'candidate-eval'):
        p.add_argument('--'+k, type=Path, required=k in ('reference', 'candidate', 'out'))
    p.add_argument('--require-checkpoint', action='store_true')
    torch.set_num_threads(1)
    rows = pair(**vars(p.parse_args()))
    for row in rows:
        if row['metric'] == 'mIoU':
            print('{view} {reference:.5f} -> {candidate:.5f} ({delta:+.5f} pp)'.format(**row))


if __name__ == '__main__':
    main()
