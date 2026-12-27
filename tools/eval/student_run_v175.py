"""Single-GPU RGB student. Direct nuScenes windows; no MMCV, no feature cache."""
from argparse import ArgumentParser
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train, protocol_v150 as views, windows_v173 as windows
from tools.eval import stream_v175 as stream
from tools.eval.export_rgb_windows import digest


# Pinned against the paired reflect identities. A route JSON may name the right
# spatial .pth while replacing its actual temporal coefficients.
MINI_BASE = 'b13f23d4134868d5f3fc8f5e9bf90b7a733c5d5e2e63b3c19fc12ad13171b77b'
MINI_WARM = (
    ('9a91f6988f772d3f3d26a25325a938ddab84739b8221160ee0ef0e95c219df0d',
     '3f3f1f50b9d15c1ef88735a1549820cd414e89fb7df3becb296a57f290d6f3a9'),
    ('8001c8f6857594b06cf942900e9c9d90a8089727a7d960958133e64dd0315957',
     'abad84c4e8f0bcc82a3a840d52c67f242d27bffb9611c23ab0052505e2595451'))


def check_mini_start(seed,origins):
    if (seed not in (0,1) or origins.get('backbone')!=MINI_BASE or
            (origins.get('spatial'),origins.get('route'))!=MINI_WARM[seed]):
        raise ValueError('Mismatched v150 mini origin, including the fixed_flux coefficients')


def recipe(tag):
    if tag=='reflect':
        return views
    if tag=='longer':
        return views
    if tag in ('trade','direct','ego_local','pooled'):
        from tools.eval import protocol_v171
        return protocol_v171
    if tag in ('raymean','mean_nopair','nopair'):
        from tools.eval import protocol_v166
        return protocol_v166
    if tag in ('projected_pair','uncentered_pair'):
        from tools.eval import protocol_v176
        return protocol_v176
    if tag in ('cuts_joint','cuts_independent','cuts_marginal'):
        from tools.eval import protocol_v177
        return protocol_v177
    if tag in ('joint_z','coarse_z','product_z'):
        from tools.eval import protocol_v180
        return protocol_v180
    raise ValueError('Unknown supervised recipe')


def inputs(args,trainset,val):
    """Use a compact warm start from six official train scenes, or public RGB only."""
    paths = {'backbone':args.backbone}
    if args.init=='mini':
        paths['spatial'] = args.spatial_dir/f'{train.BASE_MODEL}_{args.seed}.pth'
        paths['route'] = args.route_dir/f'{train.BASE_MODEL}_{args.seed}.json'
        meta = json.loads(paths['route'].read_text())
        scenes = set(meta['train_scenes'])
        if (meta.get('sha256')!=digest(paths['spatial']) or meta.get('seed')!=args.seed
                or meta.get('model')!=train.BASE_MODEL or meta.get('ego')!='acceleration'
                or meta.get('fold')!=5 or len(scenes)!=6 or meta['train_anchors']!=206
                or not scenes.issubset(trainset.ordered_scenes) or scenes.intersection(val.ordered_scenes)):
            raise ValueError('Warm start is mismatched or overlaps evaluation scenes')
    if set(trainset.ordered_scenes)&set(val.ordered_scenes):
        raise ValueError('Scene leakage')
    return paths


def identity(args,trainset,val,paths):
    spec = recipe(args.mode)
    modules = (spec,*spec.SOURCES,views,train,train.b,train.b.pv7,train.b.pv6,train.ar.core,
               train.ar.adapter,train.fp,train.fp.ego_motion,train.b.surface,windows,stream)
    helper = Path(__file__).parent
    files = {Path(m.__file__) for m in modules}|{Path(__file__),stream.JOINT,
        Path(windows.raw.__file__),Path(windows.window['__file__'])}
    files.update(helper/(k+'.py') for k in ('bench_priorocc_window','check_priorocc_v7_images',
                   'eval_real_nuscenes_mini','fit_prior_decisions','forecast_priorocc_mini',
                   'forecast_semantic_transport','path_kernel','transport_kernel'))
    libs = {lib:importlib.metadata.version(lib) for lib in ('numpy','Pillow','torchvision','triton')}
    origins = {k:digest(p) for k,p in paths.items()}
    if args.init=='mini':
        check_mini_start(args.seed,origins)
    return dict(version='v175',data=args.version,initialization=args.init,mode=args.mode,
        batch=args.batch,epochs=args.epochs,samples=train.SAMPLES,seed=args.seed,
        train_windows=len(trainset),validation_frames=len(val),train_id=trainset.identity,val_id=val.identity,
        origins=origins,torch=str(torch.__version__),
        code={f.name:digest(f) for f in sorted(files)},runtime=libs,learning_rates=[.0001,.003,.00001])


def make_model(mode,backbone):
    return recipe(mode).Student(train.BASE_MODEL,backbone,samples=train.SAMPLES)


def initialize(args,trainset,paths):
    torch.manual_seed(args.seed)
    core = make_model(args.mode,paths['backbone'])
    if args.init=='mini':
        state = torch.load(paths['spatial'],map_location='cpu',weights_only=True)
        core.spatial.load_state_dict(state,strict=True)
        meta = json.loads(paths['route'].read_text())
        head = train.fp.PathHead.restore('fixed_flux',meta['routes']['fixed_flux'])
        core.head.load_state_dict(head.state_dict(),strict=True)
    # The checkpoint includes the exact class weights. Recovery should not
    # decompress the complete training annotation set a second time.
    if not args.resume:
        core.weights.copy_(trainset.weights)
    core.projector = trainset
    core.configure(args.mode,args.seed)
    return core


def groups(core):
    return [dict(params=core.spatial.parameters(),lr=1.e-4),
            dict(params=core.head.parameters(),lr=3.e-3),
            dict(params=core.encoder.parameters(),lr=1.e-5)]


def batches(n,seed,epoch,size):
    return train.batches(list(range(n)),seed,epoch,size)


def worker_count(workers,size,training,available):
    """Estimate shared tensor payload for two outstanding batches per worker."""
    if workers<0 or size<=0:
        raise ValueError('Invalid loader options')
    payload = 2*6*256*704*3+(5*200*200*16*2 if training else 0)+65536
    needed = size*(2*workers+1)*payload
    return 0 if available is not None and available<needed else workers


def loader(dataset,order,workers,seed):
    available = shutil.disk_usage('/dev/shm').free if Path('/dev/shm').is_dir() else None
    safe = worker_count(workers,max(map(len,order)),dataset.split=='train',available)
    if workers!=safe:
        print('Insufficient shared memory for prefetched windows. Loading on the main process.',flush=True)
        workers = safe
    return DataLoader(dataset,batch_sampler=order,num_workers=workers,
        pin_memory=False,collate_fn=windows.collate,generator=torch.Generator().manual_seed(seed),
        **(dict(prefetch_factor=2,multiprocessing_context='spawn',
                worker_init_fn=windows.worker_init) if workers else {}))


def rng_state():
    n = np.random.get_state()
    return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                python=random.getstate(),numpy=(n[0],torch.from_numpy(n[1].astype(np.int64)),*n[2:]))


def restore_rng(info):
    torch.set_rng_state(info['cpu'])
    if info['cuda'] is not None:
        torch.cuda.set_rng_state(info['cuda'])
    random.setstate(info['python'])
    s = info['numpy']
    np.random.set_state((s[0],s[1].numpy().astype(np.uint32),*s[2:]))


def replace(path,write):
    """Write one complete slot and fsync it before publishing its path."""
    with tempfile.NamedTemporaryFile('wb',dir=path.parent,prefix=path.name+'.',delete=False) as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def encode(data):
    return (json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf8')


def checkpoint(folder,signature,state,core,opt,scheduler):
    slot = folder/'current.json'
    latest = json.loads(slot.read_text()) if slot.is_file() else None
    if latest and (latest['identity']!=signature or latest['step']>=state['step']):
        raise ValueError('Incompatible or non-increasing checkpoint')
    filename = 'slot1.pt' if latest and latest['file']=='slot0.pt' else 'slot0.pt'
    payload = dict(identity=signature,state=state,model=core.state_dict(),visits=core.visits,
                   opt=opt.state_dict(),schedule=scheduler.state_dict(),rng=rng_state())
    dest = folder/filename
    replace(dest,lambda f:torch.save(payload,f))
    current = dict(identity=signature,step=state['step'],file=filename,sha256=digest(dest))
    replace(slot,lambda f:f.write(encode(current)))


def resume(folder,signature,core,opt,scheduler,trainset):
    pointer = json.loads((folder/'current.json').read_text())
    if pointer['identity']!=signature or pointer['file'] not in ('slot0.pt','slot1.pt'):
        raise ValueError('Run signature or checkpoint name changed')
    file = folder/pointer['file']
    if digest(file)!=pointer['sha256']:
        raise ValueError('Incomplete or damaged training checkpoint')
    data = torch.load(file,map_location='cpu',weights_only=True)
    state = data['state']
    size,seed,n = signature['batch'],signature['seed'],len(trainset)
    steps = (n+size-1)//size
    epoch,pos = divmod(state['step'],steps)
    if (pointer['step']!=state['step'] or data['identity']!=signature
            or len(state['curves'])!=epoch or state['samples']!=pos*size
            or data['schedule']['last_epoch']!=state['step'] or data['schedule']['T_max']!=steps*signature['epochs']
            or not 0<state['step']<=steps*signature['epochs']):
        raise ValueError('Inconsistent progress or scheduler')
    visits = dict.fromkeys(trainset.tokens,epoch) if epoch else {}
    for batch in batches(n,seed,epoch,size)[:pos]:
        for i in batch:
            visits[trainset.tokens[i]] = epoch+1
    if data['visits']!=visits:
        raise ValueError('Resume would repeat or skip augmentation visits')
    core.load_state_dict(data['model'],strict=True)
    core.visits = data['visits']
    opt.load_state_dict(data['opt'])
    scheduler.load_state_dict(data['schedule'])
    restore_rng(data['rng'])
    return state


def configure_inference(core,mode,seed=0):
    if mode in ('raymean','mean_nopair','nopair'):
        recipe(mode).install(core,mode)
    else:
        # Reconstruct all inference state from the original protocol, after the
        # strict state load. Mirror flags are set only during train_step.
        core.configure(mode,seed)
    core.eval()
    if core.projector is not None:
        raise ValueError('Inference must not carry a training dataset')
    return core


@torch.inference_mode()
def predictions(core,val,batch,workers):
    if val.split!='val' or core.projector is not None or core.training:
        raise ValueError('Expected validation windows and an unlabelled model')
    order = [list(range(i,min(len(val),i+batch))) for i in range(0,len(val),batch)]
    for data in loader(val,order,workers,100):
        if set(data)!=train.ar.adapter.INPUT_KEYS:
            raise ValueError('Evaluation inputs must not contain supervision')
        output = core(return_loss=False,**data)
        if [r['sample_token'] for r in output]!=list(data['token']):
            raise ValueError('Validation output alignment mismatch')
        yield from output


def fit(core,trainset,signature,folder,args):
    n,size,seed = len(trainset),signature['batch'],signature['seed']
    steps = (n+size-1)//size
    target = steps*signature['epochs']
    if args.stop_after and args.stop_after>target:
        raise ValueError('Partial step limit exceeds full schedule')
    core.cuda().train()
    opt = torch.optim.AdamW(groups(core),weight_decay=1.e-4,fused=True)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=target)
    params = [p for p in core.parameters() if p.requires_grad]
    torch.manual_seed(631+seed)
    progress = dict(step=0,samples=0,stats={},curves=[])
    if args.resume:
        progress = resume(folder,signature,core,opt,schedule,trainset)
        if args.stop_after and args.stop_after<=progress['step']:
            raise ValueError('Partial limit must exceed recovered step')
    start = time.monotonic()
    begin = progress['step']
    torch.cuda.reset_peak_memory_stats()
    while progress['step']<target:
        epoch,skip = divmod(progress['step'],steps)
        order = batches(n,seed,epoch,size)[skip:]
        loader_iter = loader(trainset,order,args.workers,seed+epoch)
        for j,data in enumerate(loader_iter):
            tokens = tuple(trainset.tokens[i] for i in order[j])
            if tuple(data['token'])!=tokens:
                raise ValueError('Loader changed paired window order')
            opt.zero_grad(set_to_none=True)
            result = core.train_step(data)
            if result['num_samples']!=len(tokens):
                raise ValueError('Incomplete temporal batch')
            result['loss'].backward()
            if progress['step']==begin:
                grads = train.norms(core)
                if hasattr(core.head,'vertical'):
                    grad = core.head.vertical.kernel.grad
                    if grad is None:
                        raise ValueError('Missing height gradient')
                    grads.extend(grad.norm(dim=(0,2)).tolist())
                if (not np.isfinite(grads).all() or min(grads)<0 or
                    (args.init=='mini' and min(grads)==0)):
                    raise ValueError('Missing gradient')
                print('first gradient norms',grads,flush=True)
            norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            stats = progress['stats']
            for k,v in dict(result['log_vars'],norm=float(norm)).items():
                stats[k] = stats.get(k,0.)+v*len(tokens)
            progress['step'] += 1
            progress['samples'] += len(tokens)
            finished = progress['step']%steps==0
            pause = args.stop_after==progress['step']
            if progress['step']==begin+1 or finished or pause or progress['step']%50==0:
                print('steps',progress['step'],'of',target,'batch',len(tokens),
                      'epoch',epoch+1,'loss',round(stats['loss']/progress['samples'],6),
                      'seconds',round(time.monotonic()-start,3),'peak_MiB',
                      round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
            del data,result
            if finished:
                if progress['samples']!=n or core.visits!=dict.fromkeys(trainset.tokens,epoch+1):
                    raise ValueError('Unexpected epoch coverage')
                progress['curves'].append(dict(epoch=epoch+1,n=n,batches=steps,
                                              **{k:v/n for k,v in stats.items()}))
                progress.update(samples=0,stats={})
            if finished or pause or progress['step']%args.save_every==0:
                checkpoint(folder,signature,progress,core,opt,schedule)
            if pause and progress['step']<target:
                return progress,False
    if progress['step']!=target or schedule.last_epoch!=target or len(progress['curves'])!=args.epochs:
        raise ValueError('Training schedule mismatch')
    return progress,True


def save_student(folder,signature,core,progress):
    if len(progress['curves'])!=signature['epochs']:
        raise ValueError('Partial student cannot be exported as a trained model')
    path = folder/'student.pt'
    replace(path,lambda f:torch.save(core.state_dict(),f))
    meta = dict(identity=signature,curves=progress['curves'],sha256=digest(path))
    replace(folder/'student.json',lambda f:f.write(encode(meta)))
    return path


def evaluate(args,signature,path,val,destination):
    if destination.exists():
        raise FileExistsError('Scoring destination must be fresh')
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta['identity']!=signature or meta['sha256']!=digest(path):
        raise ValueError('Expected matching weights and protocol')
    core = make_model(args.mode,args.backbone)
    core.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    core = configure_inference(core,args.mode,args.seed).cuda()
    result,counts = stream.accumulate(val,predictions(core,val,args.batch,args.workers))
    destination.mkdir(parents=True,exist_ok=False)
    stream.save_counts(destination/'counts.npz',val,counts)
    summary = dict(scores=result,student=meta['sha256'],counts=digest(destination/'counts.npz'))
    replace(destination/'scores.json',lambda f:f.write(encode(summary)))
    print('mIoU',result['mIoU_3d'],result['mIoU_avg'],result['mIoU_2.0s'],flush=True)
    return result


def configure(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False


def main(args):
    if min(args.epochs,args.batch,args.save_every)<1 or min(args.seed,args.workers,args.stop_after)<0:
        raise ValueError('Invalid schedule')
    if args.resume and args.check:
        raise ValueError('Use either --resume or --check')
    if args.report is not None and not args.evaluate:
        raise ValueError('An alternate report is for --evaluate only')
    if not (args.check or args.resume or args.evaluate) and args.out.exists():
        raise FileExistsError('Fresh run requires a new directory')
    configure(args.seed)
    trainset,val = windows.build_datasets(args.root,args.version,check_files=True)
    paths = inputs(args,trainset,val)
    signature = identity(args,trainset,val,paths)
    print('Verified',len(trainset),'training windows,',len(val),'validation frames',flush=True)
    if args.check:
        core = initialize(args,trainset,paths)
        print('Loaded',args.mode,'from',args.init,'with',sum(p.numel() for p in core.parameters()),
              'parameters. No optimisation.',flush=True)
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise ValueError('Expected CUDA with bfloat16 support')
    if args.evaluate:
        return evaluate(args,signature,args.out/'student.pt',val,
                        args.report if args.report is not None else args.out/'evaluation')
    if not args.resume:
        args.out.mkdir(parents=True,exist_ok=False)
        replace(args.out/'run.json',lambda f:f.write(encode(signature)))
    else:
        if json.loads((args.out/'run.json').read_text())!=signature:
            raise ValueError('The run metadata changed')
        if (args.out/'student.json').exists():
            raise ValueError('Completed run. Use --evaluate for missing evaluation')
    core = initialize(args,trainset,paths)
    progress,finished = fit(core,trainset,signature,args.out,args)
    if not finished:
        print('Closed partial checkpoint at step',progress['step'],flush=True)
        return
    path = save_student(args.out,signature,core,progress)
    del core,trainset
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(args,signature,path,val,args.out/'evaluation')


def parser():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--version',choices=('v1.0-mini','v1.0-trainval'),required=True)
    p.add_argument('--backbone',type=Path,default=train.ar.BACKBONE)
    p.add_argument('--spatial-dir',type=Path,default=train.TRAIN)
    p.add_argument('--route-dir',type=Path,default=train.REFERENCE)
    p.add_argument('--init',choices=('mini','backbone'),default='mini')
    p.add_argument('--mode',default='reflect')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--seed',type=int,choices=(0,1),default=0)
    p.add_argument('--epochs',type=int,default=6)
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--report',type=Path,help='Alternate fresh destination with --evaluate')
    p.add_argument('--save-every',type=int,default=250)
    p.add_argument('--stop-after',type=int,default=0)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--resume',action='store_true')
    action.add_argument('--evaluate',action='store_true')
    action.add_argument('--check',action='store_true')
    return p


if __name__=='__main__':
    main(parser().parse_args())
