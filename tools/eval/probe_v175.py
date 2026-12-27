"""Exercise live JPEG loading, recovery and scoring without a full paid run."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import student_run_v175 as run

train,stream = run.train,run.stream


def build(args,root):
    return run.parser().parse_args(['--root',str(args.root),'--out',str(root),
             '--workers',str(args.workers),'--version','v1.0-mini','--seed',str(args.seed)])


def compare_first(trainset,val,args):
    from tools.eval import train_matched_student as matched
    _,origin,archive,_ = matched.load_data()
    matched.verify_reference('v166',origin,archive)
    if (tuple(archive.rows[i]['token'] for i in archive.ids)!=trainset.tokens
            or not torch.equal(trainset.weights,archive.weights)):
        raise ValueError('Order of training rows or class weights changed')
    ids = run.batches(len(trainset),args.seed,0,args.batch)[0]
    inputs = trainset.batch(ids)
    reference = archive.batch([archive.ids[j] for j in ids])
    for k in inputs:
        if torch.is_tensor(reference[k]):
            if not torch.equal(reference[k],inputs[k]):
                raise ValueError(('Batch mismatch',k))
        elif list(reference[k])!=list(inputs[k]):
            raise ValueError(('Origin mismatch',k))
    del archive
    return ids


def saved(folder):
    pointer = json.loads((folder/'current.json').read_text())
    file = folder/pointer['file']
    if run.digest(file)!=pointer['sha256']:
        raise ValueError('Final slot mismatch')
    return torch.load(file,map_location='cpu',weights_only=True)


def compare_states(first,second):
    if (first['identity']!=second['identity'] or first['visits']!=second['visits']
            or first['schedule']!=second['schedule'] or first['state']['step']!=second['state']['step']
            or not torch.equal(first['rng']['cuda'],second['rng']['cuda'])
            or not torch.equal(first['rng']['cpu'],second['rng']['cpu'])):
        raise ValueError('Step, visit or random state changed after recovery')
    def check(items):
        norm,delta,worst = 0.,0.,0.
        for a,b in items:
            if a.dtype!=b.dtype or a.shape!=b.shape:
                raise ValueError('Parameter alignment mismatch')
            if a.dtype.is_floating_point:
                diff = (a-b).double()
                norm += float(a.double().square().sum())
                delta += float(diff.square().sum())
                worst = max(worst,float(diff.abs().max()))
            elif not torch.equal(a,b):
                raise ValueError('Index changed')
        rms = float((delta/max(norm,1.e-24))**.5)
        if not np.isfinite(rms):
            raise ValueError('Nonfinite state mismatch')
        return dict(relative_l2=rms,max_abs=worst)
    weights = check((t,second['model'][k]) for k,t in first['model'].items())
    opts = check((a,second['opt']['state'][j][k]) for j,v in first['opt']['state'].items()
                 for k,a in v.items() if k in ('exp_avg','exp_avg_sq'))
    n = first['state']['samples']
    loss = [item['state']['stats']['loss']/n for item in (first,second)]
    return dict(weights=weights,optimizer=opts,loss=loss,delta_loss=abs(loss[0]-loss[1]),
                completed=first['state']['step'],visits=len(first['visits']))


def exercise(opts,args,trainset,val):
    paths = run.inputs(args,trainset,val)
    signature = run.identity(args,trainset,val,paths)
    first = compare_first(trainset,val,args)
    intervals = []
    for kind,restart,steps in [('whole',False,3),('paused',False,1),('paused',True,3)]:
        folder = opts.work/kind
        if not restart:
            folder.mkdir(parents=True,exist_ok=False)
        args.stop_after,args.resume = steps,restart
        run.configure(args.seed)
        core = run.initialize(args,trainset,paths)
        started = time.monotonic()
        progress,finished = run.fit(core,trainset,signature,folder,args)
        if finished or progress['step']!=steps:
            raise ValueError('Missing partial boundary')
        intervals.append(dict(arm=kind,resumed=restart,step=steps,elapsed=time.monotonic()-started,
                    peak_mib=torch.cuda.max_memory_allocated()/2**20,
                    reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        del core
        gc.collect()
        torch.cuda.empty_cache()
    comparison = compare_states(saved(opts.work/'whole'),saved(opts.work/'paused'))
    metadata = dict(protocol=signature,first=first,intervals=intervals,comparison=comparison)
    (opts.out/'restore.json').write_bytes(run.encode(metadata))
    print('Restore',comparison,flush=True)


def score(opts,args,val):
    ref = Path('experiment_reports/v150/reflect')
    for s in opts.eval_seeds:
        meta = json.loads((ref/f'{train.BASE_MODEL}_{s}.json').read_text())
        path = Path('work_dirs/v150_finetune/reflect')/f'student_{s}.pt'
        if (run.digest(path)!=meta['sha256'] or meta['mode']!='reflect' or meta['seed']!=s
                or set(meta['train_scenes'])&set(val.ordered_scenes)
                or run.digest(args.backbone)!=meta['backbone_origin']):
            raise ValueError('Unexpected replay origin')
        core = run.make_model('reflect',args.backbone)
        core.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        core = run.configure_inference(core,'reflect').cuda()
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        summary,counts = stream.accumulate(val,run.predictions(core,val,args.batch,args.workers))
        elapsed = time.monotonic()-started
        diff = stream.compare_mini(counts,val,ref/'counts.csv.gz',s)
        report = dict(seed=s,sha256=meta['sha256'],workers=args.workers,exact=diff,
                      dataset=val.identity,scores=summary,seconds=elapsed,
                      peak_mib=torch.cuda.max_memory_allocated()/2**20)
        (opts.out/f'score_{s}.json').write_bytes(run.encode(report))
        print('Replay',s,diff,summary['mIoU_3d'],summary['mIoU_avg'],elapsed,flush=True)
        del core
        gc.collect()
        torch.cuda.empty_cache()


def main(opts):
    args = build(opts,opts.work)
    run.configure(args.seed)
    trainset,val = run.windows.build_datasets(args.root,args.version)
    opts.out.mkdir(parents=True,exist_ok=False)
    if not opts.only_eval:
        exercise(opts,args,trainset,val)
    if opts.eval_seeds:
        score(opts,args,val)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v175'))
    p.add_argument('--work',type=Path,default=Path('work_dirs/v175_probe'))
    p.add_argument('--seed',type=int,default=0,choices=(0,1))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--only-eval',action='store_true')
    p.add_argument('--eval-seeds',type=int,nargs='*',default=[0,1],choices=(0,1))
    main(p.parse_args())
