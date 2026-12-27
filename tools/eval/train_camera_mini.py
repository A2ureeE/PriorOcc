"""Paired real-RGB mini fine-tuning and reloading of the actual causal student.

Only the train shards are provided to fit(). Evaluation re-opens the saved
model with no training targets or feature cache. No best epoch selection.
"""
from argparse import ArgumentParser
import csv
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import rgb_archive as ar, report_priorocc_joint as report
from tools.eval.mini_scores import Writer
from tools.eval.export_rgb_windows import digest

fp,b = ar.fp,ar.b
MODES = ('before','locked','open','teacher')
BASE_MODEL = 'Real_v96_both'
BATCH = 4
SAMPLES = 4096
TRAIN = Path('work_dirs/v96_geometry')
REFERENCE = Path('experiment_reports/v96_both')


def batches(indices,seed,epoch,batch=BATCH):
    """Same whole-window order across all training arms. Include the final two."""
    if not indices or len(indices)!=len(set(indices)) or batch<1:
        raise ValueError('Need unique training positions')
    g = np.random.default_rng(np.random.SeedSequence([131,seed,epoch]))
    order = g.permutation(indices).tolist()
    return [order[i:i+batch] for i in range(0,len(order),batch)]


def origin(seed,pack,train):
    name = f'{BASE_MODEL}_{seed}'
    ckpt,config = TRAIN/(name+'.pth'),REFERENCE/(name+'.json')
    b.verify_fold(ckpt,5)
    meta = json.loads(config.read_text())
    fp.check_inputs(meta,pack)
    if (meta['sha256']!=digest(ckpt) or meta['model']!=BASE_MODEL or
        meta['fold']!=5 or meta['seed']!=seed or meta['ego']!='acceleration' or
        meta['train_anchors']!=206 or set(meta['train_scenes'])!={pack['scenes'][j] for j in train}):
        raise ValueError('Missing or mismatched spatial source')
    return ckpt,config,meta


def new_model(variant):
    return ar.core.CameraStudentCore(variant,ar.BACKBONE,samples=SAMPLES)


def ready(mode,seed,source,data,*,build=None):
    torch.manual_seed(seed)
    variant = 'Real_v109_both' if mode=='teacher' else BASE_MODEL
    if data.split!='train' or (mode=='teacher')!=(data.foreground is not None):
        raise ValueError('Use exactly the designated training targets')
    path,_,original = source
    model = (build or new_model)(variant)
    model.spatial.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    initial = fp.PathHead.restore('fixed_flux',original['routes']['fixed_flux'])
    model.head.load_state_dict(initial.state_dict(),strict=True)
    model.weights.copy_(data.weights)
    model.projector = data
    if mode=='locked':
        model.encoder.requires_grad_(False)
    return model.cuda().train()


def norms(model):
    modules = (model.encoder,model.spatial.lifter.s_vis,model.spatial.lifter.u_head,
               model.spatial.lifter.v_head,model.head.occupancy)
    vals = []
    for m in modules:
        gradients = [p.grad for p in m.parameters() if p.requires_grad]
        if any(g is None for g in gradients):
            raise ValueError('Disconnected parameters in trained branch')
        vals.append(sum(float(g.detach().float().square().sum()) for g in gradients)**.5)
    if model.head.direction.grad is None:
        raise ValueError('Missing temporal semantic gradient')
    vals.append(float(model.head.direction.grad.norm()))
    return vals


def fit(mode,seed,model,data,epochs,*,expected_windows=206):
    if len(data.ids)!=expected_windows or expected_windows<1:
        raise ValueError('Unexpected count in a checked mini training partition')
    if mode=='before':
        return [],None
    groups = [dict(params=model.spatial.parameters(),lr=1.e-4),
              dict(params=model.head.parameters(),lr=3.e-3)]
    if mode!='locked':
        groups.append(dict(params=model.encoder.parameters(),lr=1.e-5))
    opt = torch.optim.AdamW(groups,weight_decay=1.e-4,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,T_max=epochs*len(batches(data.ids,seed,0)))
    parameters = [p for p in model.parameters() if p.requires_grad]
    curve = []
    torch.manual_seed(631+seed)
    for epoch in range(epochs):
        order = batches(data.ids,seed,epoch)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        stats = {}
        n = 0
        for j,ids in enumerate(order):
            inputs = data.batch(ids)
            opt.zero_grad(set_to_none=True)
            results = model.train_step(inputs)
            if results['num_samples']!=len(ids):
                raise ValueError('Wrong effective batch')
            results['loss'].backward()
            if j==0:
                gradients = norms(model)
                active = gradients[int(mode=='locked'):]
                if not model.use_history:
                    if active[-1]!=0:
                        raise ValueError('Unexpected direction signal in current-image control')
                    active = active[:-1]
                if (mode=='locked' and gradients[0]!=0 or
                    not np.isfinite(gradients).all() or min(active)<=0):
                    raise ValueError(('Unexpected branch gradient',gradients))
            total_norm = torch.nn.utils.clip_grad_norm_(parameters,5.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            for key,value in dict(results['log_vars'],norm=float(total_norm)).items():
                stats[key] = stats.get(key,0.)+float(value)*len(ids)
            n += len(ids)
            del inputs,results
        torch.cuda.synchronize()
        if (n!=expected_windows or len(order)!=(n+BATCH-1)//BATCH
                or len(order[-1])!=(n-1)%BATCH+1):
            raise ValueError('Incomplete train epoch')
        record = dict(epoch=epoch+1,actual_samples=n,batches=len(order),seconds=time.perf_counter()-start,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20,
                      reserved_mib=torch.cuda.max_memory_reserved()/2**20,first_norms=gradients,
                      **{key:v/n for key,v in stats.items()})
        curve.append(record)
        print(mode,seed,epoch+1,'seconds',round(record['seconds'],2),'loss',round(record['loss'],5),
              'allocated',round(record['peak_mib'],2),flush=True)
    if schedule.last_epoch!=epochs*len(order):
        raise ValueError('Incomplete optimization')
    return curve,dict(opt=opt.state_dict(),schedule=schedule.state_dict(),
                      cpu_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())


def save(mode,seed,source,data,epochs,path,*,model=None,details=None):
    if model is None:
        model = ready(mode,seed,source,data)
    curve,state = fit(mode,seed,model,data,epochs)
    path.parent.mkdir(parents=True,exist_ok=True)
    ckpt,config,base = source
    meta = dict(model=model.spatial.variant,seed=seed,fold=5,train_scenes=base['train_scenes'],
                train_anchors=206,ego='acceleration',mode=mode,epochs=len(curve),batch=BATCH,samples=SAMPLES,
                backbone_origin=digest(ar.BACKBONE),spatial_origin=digest(ckpt),route_origin=digest(config),
                windows=digest(ar.MANIFEST),
                teacher=(digest(ar.FOREGROUND) if data.foreground is not None
                         else getattr(data,'teacher_sha256',None)),
                use_history=model.use_history,temporal_objective=model.temporal_objective,
                details=details,
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),training=curve,
                initial_lr=dict(encoder=1.e-5 if mode not in ('before','locked') else 0.,
                                spatial=1.e-4 if curve else 0.,readout=3.e-3 if curve else 0.),
                training_code=digest(Path(__file__)),core_code=digest(Path(ar.core.__file__)))
    # The inference file contains only trained tensors. Keep optimizer state separate.
    with path.open('xb') as f:
        torch.save(model.state_dict(),f)
    if state is not None:
        state_path = path.with_suffix('.optimizer.pt')
        with state_path.open('xb') as f:
            torch.save(state,f)
    meta['sha256'] = digest(path)
    with path.with_suffix('.json').open('x') as f:
        json.dump(meta,f,indent=2,allow_nan=False)
    return meta


def restore_inference(model,meta):
    """Restore non-parametric inference rules after loading trained tensors."""
    tag = (meta.get('details') or {}).get('experiment')
    if tag=='v166' or meta.get('mode') in ('raymean','nopair','mean_nopair'):
        from tools.eval import protocol_v166
        protocol_v166.restore_inference(model,meta)


@torch.no_grad()
def predictions(path,meta,test):
    if test.split!='test' or test.foreground is not None or meta['sha256']!=digest(path):
        raise ValueError('Unexpected evaluation source')
    model = new_model(meta['model'])
    model.use_history = meta.get('use_history',True)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    restore_inference(model,meta)
    model.cuda().eval()
    if model.projector is not None:
        raise ValueError('Evaluation must not have LiDAR access')
    for first in range(0,len(test.ids),BATCH):
        ids = test.ids[first:first+BATCH]
        inputs = test.batch(ids)
        if set(inputs)!=ar.adapter.INPUT_KEYS:
            raise ValueError('Unexpected test input')
        output = model(return_loss=False,**inputs)
        if len(output)!=len(ids):
            raise ValueError('Incomplete camera output')
        for j,row in enumerate(output):
            pred = np.concatenate((row['occ_current'][None],row['occ_future']))
            yield first+j,row['sample_token'],pred


def score_targets(pack,val):
    labels,masks = {},{}
    for i in val:
        with np.load(pack['gt_paths'][i]) as file:
            labels[i] = torch.from_numpy(file['semantics'])
            masks[i] = torch.from_numpy(file['mask_camera'].astype(bool))
    return labels,masks


def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.epochs<1 or len(args.modes)!=len(set(args.modes)):
        raise ValueError('Specify unique modes and a positive budget')
    if args.out.exists() or args.work.exists():
        raise FileExistsError('Use fresh report and checkpoint paths')
    checks = json.loads(Path('experiment_reports/v131_audit.json').read_text())
    if checks['input_manifest']!=digest(ar.MANIFEST) or checks['foreground']!=digest(ar.FOREGROUND):
        raise ValueError('Repeat the input audit first')
    source = b.input_cache(ar.BASE,mmap=True)
    train,val = b.scene_split(source['scenes'],5)
    initial = {s:origin(s,source,train) for s in (0,1)}
    pack = {k:source[k] for k in ('gt_paths','scenes','has_prev','K','s2e')}
    del source
    dataset = ar.Windows(pack,'train')
    ar.geometry(pack,dataset)
    test = ar.Windows(pack,'test')
    ar.geometry(pack,test)
    args.out.mkdir(parents=True)
    args.work.mkdir(parents=True)
    for mode in args.modes:
        dataset.foreground = None
        if mode=='teacher':
            dataset.foreground = ar.ForegroundTable(ar.FOREGROUND)
            if set(dataset.foreground.index)!={Path(pack['gt_paths'][i]).parent.name for i in train}:
                raise ValueError('Foreground does not match the training split')
        for seed in (0,1):
            f = args.work/mode/f'student_{seed}.pt'
            save(mode,seed,initial[seed],dataset,args.epochs,f)
            gc.collect()
            torch.cuda.empty_cache()
    # No validation results are computed until all training and selection have ended.
    del dataset
    labels,masks = score_targets(pack,val)
    for mode in args.modes:
        with Writer(args.out/mode,pack,val) as w:
            for s in (0,1):
                f = args.work/mode/f'student_{s}.pt'
                meta = json.loads(f.with_suffix('.json').read_text())
                w.score(meta,labels,masks,predictions(f,meta,test))
    report.run([REFERENCE,*(args.out/k for k in args.modes)],args.out/'summary',leave_one_out=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v131'))
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v131_finetune'))
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    ap.add_argument('--epochs',type=int,default=3)
    run(ap.parse_args())
