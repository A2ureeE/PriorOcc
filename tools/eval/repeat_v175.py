"""Separate the restore boundary from repeat-training variation in the JPEG runner.

One uninterrupted job exports step one while continuing to step three. Two
fresh jobs independently restore those exact bytes. A second uninterrupted
job repeats the training from the start. All data pass through the live loader.
"""
from argparse import ArgumentParser
import gc
from itertools import combinations
from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import probe_v175 as probe

run = probe.run


def exact(a,b,key='root'):
    if isinstance(a,torch.Tensor):
        if not torch.is_tensor(b) or a.dtype!=b.dtype or a.shape!=b.shape or not torch.equal(a.cpu(),b.cpu()):
            raise ValueError('Changed tensor at '+key)
        return a.numel()
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():
            raise ValueError('Changed mapping at '+key)
        return sum(exact(x,b[k],key+'.'+str(k)) for k,x in a.items())
    if isinstance(a,(tuple,list)):
        if len(a)!=len(b) or type(a)!=type(b):
            raise ValueError('Changed sequence at '+key)
        return sum(exact(x,y,key+'.'+str(k)) for k,(x,y) in enumerate(zip(a,b)))
    if a!=b or type(a)!=type(b):
        raise ValueError('Changed scalar at '+key)
    return 0


def branch(name,root,args,paths,ds,signature):
    resumed = name.startswith('replay')
    folder = root/name
    folder.mkdir(exist_ok=False)
    run.configure(args.seed)
    args.stop_after,args.resume,args.save_every = 3,resumed,1
    model = run.initialize(args,ds,paths)
    save,restore = run.checkpoint,run.resume
    audit = {}
    def capture(dest,identity,state,core,opt,scheduler):
        if state['step']==1 and name=='first':
            save(root/'prefix',identity,state,core,opt,scheduler)
        if state['step']==3:
            save(dest,identity,state,core,opt,scheduler)
    def recover(dest,identity,core,opt,scheduler,trainset):
        state = restore(root/'prefix',identity,core,opt,scheduler,trainset)
        before = probe.saved(root/'prefix')
        check = dict(identity=identity,state=state,model=core.state_dict(),visits=core.visits,
                     opt=opt.state_dict(),schedule=scheduler.state_dict(),rng=run.rng_state())
        if set(check)!=set(before):
            raise ValueError('Missing checkpoint fields')
        audit.update({k:exact(v,check[k],k) for k,v in before.items()})
        return state
    with patch.object(run,'checkpoint',capture),patch.object(run,'resume',recover):
        state,finished = run.fit(model,ds,signature,folder,args)
    if finished or state['step']!=3 or bool(audit)!=resumed:
        raise ValueError('Incorrect trial length or missing restore')
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print('Completed',name,'restore values',audit,flush=True)
    return audit


def main(opts):
    args = probe.build(opts,opts.work)
    run.configure(args.seed)
    ds,val = run.windows.build_datasets(args.root,args.version)
    paths = run.inputs(args,ds,val)
    signature = run.identity(args,ds,val,paths)
    if opts.out.exists() or opts.work.exists():
        raise FileExistsError('Use new work and report destinations')
    (opts.work/'prefix').mkdir(parents=True,exist_ok=False)
    names = ['first','replay_1','replay_2','second']
    audits = {name:branch(name,opts.work,args,paths,ds,signature) for name in names}
    rows = []
    for a,b in combinations(names,2):
        delta = probe.compare_states(probe.saved(opts.work/a),probe.saved(opts.work/b))
        rows.append(dict(a=a,b=b,**delta))
        print(a,b,delta,flush=True)
    report = dict(identity=signature,workers=opts.workers,restore_elements=audits,pairs=rows,
                  common_prefix_sha=run.digest(opts.work/'prefix/slot0.pt'),gpu=torch.cuda.get_device_name(),
                  deterministic=torch.are_deterministic_algorithms_enabled())
    opts.out.parent.mkdir(parents=True,exist_ok=True)
    opts.out.write_bytes(run.encode(report))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--work',type=Path,default=Path('work_dirs/v175_repeat'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v175/repeat.json'))
    p.add_argument('--workers',type=int,default=0)
    p.add_argument('--seed',type=int,default=0,choices=(0,1))
    main(p.parse_args())
