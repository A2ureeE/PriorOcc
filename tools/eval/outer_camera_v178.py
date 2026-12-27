"""Matched outer-scene validation of selected six-epoch students.

Train only new candidates. Reuse the six already-fitted v164/reflect
checkpoints, replaying them through exactly the candidate input path. No
developer scene or test-time external prior is part of this protocol.
"""
from argparse import ArgumentParser
import gc
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import random
import resource
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import outer_camera_v164 as reference, outer_replay_v178 as replay
from tools.eval import outer_v167 as audit
from tools.eval.sources_v154 import check

outer, train = reference.outer, reference.train
BASE = 'reflect'
PLAN = Path('doc/priorocc_v178_plan.md')
CHOICES = {
    'direct':'v171', 'pooled':'v171', 'trade':'v171', 'ego_local':'v171',
    'projected_pair':'v176', 'uncentered_pair':'v176',
    'cuts_joint':'v177', 'cuts_independent':'v177', 'cuts_marginal':'v177',
}
WORK = Path('work_dirs/v164_finetune')
REPORT = Path('experiment_reports/v164')


def specifications(modes):
    check(modes and len(set(modes)) == len(modes) and set(modes) <= set(CHOICES),
          'Select unique camera candidates')
    specs = {}
    for arm in modes:
        spec = import_module('tools.eval.protocol_'+CHOICES[arm])
        check(spec.ARMS.get(arm) == 6 and spec.PROTOCOL and not hasattr(spec,'attach')
              and issubclass(spec.Student,reference.views.Student)
              and callable(spec.restore), 'Unsupported external supervision or training schedule')
        specs[arm] = spec
    return specs


def signatures(specs):
    old = {p.name:outer.digest(p) for p in audit.SOURCES}
    files = [Path(__file__),Path(replay.__file__),PLAN,Path(audit.__file__),
             Path('experiment_reports/v167_outer/students.csv'),
             Path('experiment_reports/v154_sources/sources.json')]
    files.extend(Path(m.__file__) for m in (train.b.pv6,train.b.pv7,train.b.surface,
                 train.fp,train.fp.ego_motion,train.fp.tr,train.fp.tr.fc))
    files.extend(Path(__file__).with_name(k+'.py') for k in (
        'eval_real_nuscenes_mini','bench_priorocc_window','check_priorocc_v7_images',
        'mini_scores','camera_ingest','stream_trained_camera','path_kernel','transport_kernel'))
    common = {p.name:outer.digest(p) for p in files}
    details = {}
    for arm, spec in specs.items():
        sources = {Path(m.__file__).name:outer.digest(Path(m.__file__)) for m in (spec,*spec.SOURCES)}
        details[arm] = dict(experiment=CHOICES[arm],protocol=spec.PROTOCOL, baseline='v164/reflect',
                            files={**common,**sources},history='independent_previous_logits')
    return old,common,details


def check_subset(data, fit, held):
    training = set(fit)
    expected = train.ar.adapter.INPUT_KEYS | {'gt','mask','lidar_path'}
    check(data.split == 'train' and data.foreground is None and not training.intersection(held)
          and set(data.rows) == set(data.ids) and len(set(data.ids)) == len(data.ids)
          and set(data.depth) == {r['token'] for r in data.rows.values()}
          and len(data.depth) == len(data.ids), 'Extra or missing training records')
    for i in data.ids:
        check(set(data.rows[i]) == expected and set(range(i-2,i+5)) <= training,
              'Unexpected training field or cross-partition window')


def common_identity(fold, seed, fit, names, data, held, src, old):
    check_subset(data,fit,held)
    return dict(fold=fold,seed=seed,mode=BASE,training=names,anchors=data.ids,
        train_frames=fit,held=held,spatial=outer.digest(src[0]),routes=outer.digest(src[1]),
        code=old,teacher_during_finetune=False,weights=data.weights.tolist(),
        initial_student='Real_v109_both',variant=train.BASE_MODEL,batch=train.BATCH,
        samples=train.SAMPLES,torch=str(torch.__version__),epochs=6,
        order_sha256=reference.order_sha(data.ids,seed),
        initial_lr=dict(encoder=1.e-5,spatial=1.e-4,readout=3.e-3))


def initial_source(src, identity):
    """Bind the four-scene teacher history, without opening any teacher file."""
    parent = src[0].parent
    protocol = audit.src.read(parent/'protocol.json')
    outputs = audit.src.read(parent/'training.json')
    sources = audit.src.read(Path('experiment_reports/v154_sources/sources.json'))['hashes']
    recorded = protocol['pretraining']
    teacher = 'work_dirs/v106_teacher.pt'
    check(train.BASE_MODEL == 'Real_v96_both' and protocol['student'] == 'Real_v109_both'
          and protocol['route_samples'] == 2048
          and protocol['hashes'][teacher] == sources[teacher]
          and protocol['hashes'][str(train.ar.BASE)] == sources[str(train.ar.BASE)]
          and recorded['sha256'] == sources[str(audit.src.RAW.parents[1]/recorded['checkpoint'])]
          and recorded['export'] == identity['code'][train.ar.BACKBONE.name]
          and set(src[2]['routes']) == {'fixed_flux'}
          and set(src[2]['routes']['fixed_flux']) == {'semantic','occupancy'},
          'Wrong initialization or additional route')
    audit.src.verify_order(outputs['updates'],identity['train_frames'],identity['seed'])
    return dict(teacher_at_origin=protocol['hashes'][teacher], teacher_fitting_scenes=identity['training'],
                flashocc_source=recorded['sha256'], flashocc_scenes=recorded['training_scenes'])


def baseline(fold, seed, identity, data):
    name = f'{fold}_{seed}_{BASE}'
    path = WORK/(name+'.pt')
    meta = audit.src.read(path.with_suffix('.json'))
    scored = audit.src.read(REPORT/(name+'.json'))
    counts = REPORT/(name+'.npz')
    archived, = (r for r in audit.read_table(Path('experiment_reports/v167_outer/students.csv'))
                 if r['fold'] == fold and int(r['seed']) == seed and r['mode'] == BASE)
    check(scored.pop('counts') == outer.digest(counts) and scored == meta
          and meta['identity'] == identity and meta['sha256'] == outer.digest(path) == archived['weights']
          and identity['spatial'] == archived['initial_space'] and identity['routes'] == archived['initial_readout']
          and identity['order_sha256'] == archived['schedule']
          and identity['samples'] == 4096 and identity['batch'] == 4,
          'Frozen reflect identity, weights, schedule or old scores changed')
    check(audit.check_training(meta['training'],len(data.ids)) == 210, 'Expected 210 matched updates')
    exposure = reference.exposure(data, {row['token']:6 for row in data.rows.values()},BASE,seed)
    check(meta['exposure'] == exposure, 'Unmatched reflect visits')
    return path,meta,counts


def check_curve(curve, n, mode):
    losses = {'loss_occ','loss_depth','loss_pair','loss_pvg','loss_visible','loss_ray','loss_temporal'}
    if CHOICES[mode] == 'v177':
        losses = (losses-{'loss_pair'}) | {'loss_cut_geometry','loss_'+mode}
    check(len(curve) == 6 and n in (137,138), 'Unexpected candidate budget')
    for k,row in enumerate(curve):
        check(row['epoch'] == k+1 and row['actual_samples'] == n and row['batches'] == 35
              and set(key for key in row if key.startswith('loss_')) == losses
              and len(row['first_norms']) == 6 and min(row['first_norms']) > 0
              and np.isfinite(row['first_norms']).all()
              and all(np.isfinite(row[key]) for key in losses | {'loss','norm','seconds'})
              and abs(row['loss']-sum(row[key] for key in losses)) < 1.e-5,
              'Mismatched candidate steps, supervision or gradients')


def build(spec, mode, seed, src, data, *, cpu=False):
    random.seed(seed)
    np.random.seed(seed)
    def constructor(variant):
        check(variant == train.BASE_MODEL, 'The teacher variant is initialization-only')
        return spec.Student(variant, train.ar.BACKBONE, samples=train.SAMPLES)
    if cpu:
        # Recreate train.ready's strict loads without its unconditional .cuda().
        torch.manual_seed(seed)
        model = constructor(train.BASE_MODEL)
        model.spatial.load_state_dict(torch.load(src[0], map_location='cpu', weights_only=True),strict=True)
        head = train.fp.PathHead.restore('fixed_flux',src[2]['routes']['fixed_flux'])
        model.head.load_state_dict(head.state_dict(),strict=True)
        model.weights.copy_(data.weights)
        model.projector = data
        model.train()
    else:
        model = train.ready('open',seed,src,data,build=constructor)
    model.configure(mode, seed)
    check(model.mirrored and model.projector is data and model.use_history
          and model.temporal_objective == 'independent' and not model.spatial.requires_prior
          and model.spatial.variant == train.BASE_MODEL, 'Expected mirrored RGB student')
    return model


def metadata(identity, details, mode):
    return dict(identity=dict(identity,mode=mode),details=details,model=train.BASE_MODEL,
                mode=mode,epochs=6,use_history=True,temporal_objective='independent',teacher=None)


def check_saved(path, expected, exposure):
    rec = audit.src.read(path.with_suffix('.json'))
    check(set(rec) == set(expected) | {'sha256','training','exposure'}
          and all(rec[key] == value for key,value in expected.items())
          and rec['sha256'] == outer.digest(path) and rec['exposure'] == exposure,
          'Mismatched candidate, teacher, initialization or encoding exposure')
    check_curve(rec['training'],len(expected['identity']['anchors']),rec['mode'])
    return rec


def fit_one(spec, arm, details, src, data, baseline_meta, path, resume):
    identity = baseline_meta['identity']
    expected = metadata(identity,details,arm)
    seed = identity['seed']
    if not (resume and path.is_file()):
        check(not path.exists() and not path.with_suffix('.json').exists(), 'Existing student output')
        model = build(spec,arm,seed,src,data)
        curve, state = train.fit(arm,seed,model,data,6,expected_windows=len(data.ids))
        del state
        check_curve(curve,len(data.ids),arm)
        visits = reference.exposure(data,model.visits,BASE,seed)
        check(visits == baseline_meta['exposure'], 'Candidate changed mirror schedule')
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:
            torch.save(model.state_dict(),f)
        outer.write(path.with_suffix('.json'),dict(expected,training=curve,exposure=visits,
                                                    sha256=outer.digest(path)))
        del model
    return check_saved(path,expected,baseline_meta['exposure'])


def restore(spec, arm, path, record):
    check(record['identity']['mode'] == arm and record['sha256'] == outer.digest(path),
          'Swapped saved model')
    core = spec.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
    core.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    if arm != BASE:
        spec.restore(core,record)
    check(core.projector is None and core.use_history and core.spatial.variant == train.BASE_MODEL
          and not core.spatial.requires_prior and core.temporal_objective == 'independent'
          and getattr(core,'rule',None) == (arm if CHOICES.get(arm) == 'v171' else None),
          'Unrestored, recursive or supervised inference')
    return core.eval()


def state_key(model):
    value = sha256()
    for key,tensor in model.state_dict().items():
        value.update(str((key,tensor.dtype,tuple(tensor.shape))).encode())
        value.update(tensor.detach().cpu().contiguous().numpy())
    return value.hexdigest()


def probe_step(model, data, seed):
    """Single real CPU training window. No update. Limit activations by freezing R50."""
    model.encoder.requires_grad_(False)
    one = train.batches(data.ids,seed,0)[0][:1]
    torch.manual_seed(631+seed)
    result = model.train_step(data.batch(one))
    result['loss'].backward()
    norms = train.norms(model)
    check(np.isfinite(norms).all() and min(norms[1:]) > 0
          and not any(k in result['log_vars'] for k in ('loss_teacher','loss_foreground'))
          and getattr(model,'pending',None) is None
          and getattr(model.spatial,'live_transform',None) is None,
          'Unexpected supervision, gradient or residual history')
    return dict(id=one[0],rng=sha256(torch.get_rng_state().numpy()).hexdigest(),
                frozen_encoder=True,norms=norms,log=result['log_vars'])


def panel(p, ids, windows, old):
    cases = {}
    for fold in outer.FOLDS:
        fit,names,data,held,scenes,anchors = outer.partition(p,ids,windows,fold)
        for seed in outer.SEEDS:
            src = outer.origin(fold,seed,fit,names,data)
            identity = common_identity(fold,seed,fit,names,data,held,src,old)
            parent = initial_source(src,identity)
            base = baseline(fold,seed,identity,data)
            cases[fold,seed] = (src,data,base,parent)
            print('Verified',fold,seed,len(data.ids),len(held),len(anchors),flush=True)
    return cases


def inspect(p,ids,windows,cases,specs,files,times,probe):
    students, pixels, probes = [],{},{}
    for fold in outer.FOLDS:
        _,held = outer.members(p['scenes'],ids,fold)
        scenes,anchors = train.fp.tr.fc.chronology(p,held)
        expected = replay.grid(held,scenes,set(anchors))
        for seed in outer.SEEDS:
            src,data,(path,record,archived),parent = cases[fold,seed]
            ident = record['identity']
            initial = None
            for arm,spec in {BASE:reference.views, **specs}.items():
                student = build(spec,arm,seed,src,data,cpu=True)
                key = state_key(student)
                if initial is None:
                    initial = key
                check(key == initial, 'Candidate modified initial tensors')
                if probe and fold == 'A' and seed == 0:
                    probes[arm] = probe_step(student,data,seed)
                    check(probes[arm]['rng'] == probes[BASE]['rng'], 'Different random draws')
                    print('Probed',arm,probes[arm]['log']['loss'],flush=True)
                del student
            # Check that the frozen camera state also loads without a projector.
            replay_core = restore(reference.views,BASE,path,record)
            check(replay_core.weights.tolist() == ident['weights'], 'Wrong per-fold weights')
            students.append(dict(fold=fold,seed=seed,frames=len(held),anchors=len(data.ids),
                matrices=len(expected),initial=initial,weights=record['sha256'],
                spatial=ident['spatial'],routes=ident['routes'],schedule=ident['order_sha256'],
                spatial_keys=len(replay_core.spatial.state_dict()),state_keys=len(replay_core.state_dict()),
                **parent))
            del replay_core
            gc.collect()
        records = replay.context(p,held,times)
        pixels[fold] = replay.audit_pixels(records,files,windows)
        check(pixels[fold]['checked_pairs'] == len(anchors), 'Incomplete archive comparison')
        support = replay.targets(p,held)[2]
        for seed in outer.SEEDS:
            archive = cases[fold,seed][2][2]
            with np.load(archive,allow_pickle=False) as original:
                replay.verify(original['index'],original['counts'],expected,support)
        print('Pixels',fold,pixels[fold],flush=True)
    check(sum(x['matrices'] for x in students) == 2132, 'Missing reference matrices')
    return dict(students=students,pixels=pixels,probes=probes)


def score_all(p,ids,files,times,models,specs,root):
    arms = (BASE,*specs)
    drift, timing = [],[]
    baselines = {s:[] for s in outer.SEEDS}
    with outer.CameraReader() as reader:
        stage = outer.ReusableFrames()
        for fold in outer.FOLDS:
            _,held = outer.members(p['scenes'],ids,fold)
            scenes,anchors = train.fp.tr.fc.chronology(p,held)
            truth = replay.targets(p,held)
            items = replay.context(p,held,times)
            fingerprint = None
            for seed in outer.SEEDS:
                for arm in arms:
                    path,record = models[fold,seed,arm]
                    spec = reference.views if arm == BASE else specs[arm]
                    model = restore(spec,arm,path,record).cuda()
                    ix, counts, detail = replay.score(model,items,files,reader,stage,held,scenes,
                                                      set(anchors),truth)
                    key = f'{fold}_{seed}_{arm}'
                    if fingerprint is None:
                        fingerprint = detail['pixels']
                    check(detail['pixels'] == fingerprint, 'Different JPEG inputs across arms')
                    if arm == BASE:
                        with np.load(REPORT/(key+'.npz'),allow_pickle=False) as prior:
                            replay.verify(prior['index'],prior['counts'],ix,truth[2])
                            old = prior['counts']
                        drift.append(dict(fold=fold,seed=seed,**replay.drift(ix,counts,old)))
                        baselines[seed].append((ix,counts,old))
                    timing.append(dict(fold=fold,seed=seed,arm=arm,**detail))
                    dst = root/(key+'.npz')
                    with dst.open('xb') as f:
                        np.savez_compressed(f,index=ix,counts=counts)
                    outer.write(root/(key+'.json'),dict(record,counts=outer.digest(dst),replay=detail))
                    print('Scored',key,len(ix),flush=True)
                    del model
                    torch.cuda.empty_cache()
            del truth
    for seed, rows in baselines.items():
        pooled = [np.concatenate(part) for part in zip(*rows)]
        drift.append(dict(fold='all',seed=seed,**replay.drift(*pooled)))
    outer.report.write(root/'drift.csv',drift)
    outer.report.write(root/'timing.csv',timing)
    outer.summarize(p,root,arms)
    replay.contrasts(p,root,arms)


def run(args):
    start = perf_counter()
    torch.set_num_threads(1 if args.check else 2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    if args.check:
        check(not args.resume and (not args.proof or not args.proof.exists()),
              'Use a new CPU proof file')
    else:
        check(not args.probe and not args.proof and not args.out.exists()
              and (args.resume or not args.work.exists()), 'Fresh report and student paths required')
        check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Need CUDA bfloat16')
    specs = specifications(args.modes)
    old,common,details = signatures(specs)
    p,ids,windows = outer.prepare()
    cases = panel(p,ids,windows,old)
    files,times = replay.paths_and_clock(p,ids)
    protocol = dict(frozen=old,common=common,candidates=details,torch=str(torch.__version__),
        scoring=dict(batch=1,jpeg='CameraReader PIL',encoder='bfloat16 on CUDA',
                     history='FP16 unmodified previous logits',test_time_mirror=False))
    if args.check:
        result = inspect(p,ids,windows,cases,specs,files,times,args.probe)
        check(not torch.cuda.is_initialized(), 'CPU check touched CUDA')
        result.update(protocol=protocol,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                      seconds=perf_counter()-start)
        if args.proof:
            outer.write(args.proof,result)
        print('CPU verified',len(cases),'origins',len(specs),'candidates',flush=True)
        return
    models = {}
    for (fold,seed),(src,data,(path,record,_),_) in cases.items():
        models[fold,seed,BASE] = path,record
        for arm,spec in specs.items():
            dst = args.work/f'{fold}_{seed}_{arm}.pt'
            info = fit_one(spec,arm,details[arm],src,data,record,dst,args.resume)
            models[fold,seed,arm] = dst,info
            print('Saved',dst,info['sha256'],flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    del cases,data,windows
    gc.collect()
    args.out.mkdir(parents=True,exist_ok=False)
    outer.write(args.out/'protocol.json',protocol)
    score_all(p,ids,files,times,models,specs,args.out)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--modes',nargs='+',required=True,choices=tuple(CHOICES))
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v178'))
    cli.add_argument('--work',type=Path,default=Path('work_dirs/v178_finetune'))
    cli.add_argument('--resume',action='store_true',help='Only reuse completed matching students')
    cli.add_argument('--check',action='store_true',help='Verify six origins, JPEGs and raw support on CPU')
    cli.add_argument('--probe',action='store_true',help='Also test a real CPU backward on A0 under --check')
    cli.add_argument('--proof',type=Path,help='Optional fresh JSON file for --check')
    run(cli.parse_args())
