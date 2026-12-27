"""Reproducible single-GPU spatial adaptation for PriorOcc or native FlashOcc M1.

The six-camera encoder remains fixed. The fitted image prior and temporal
parameters stay in the checkpoint, unchanged during this spatial stage.
See doc/priorocc_v347_plan.md for the scope of the experiment.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import islice
from time import perf_counter
import json
import sys
import torch
from torch.utils.data import DataLoader

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.eval import train_v340 as prior
from projects.priorocc31 import sequence,model,camera

driver,learn = prior.driver,prior.driver.learn
require,digest = driver.require,model.digest


def method(args):
    if args.model=='m1':
        from tools.eval import cross_v344
        return cross_v344.Baseline()
    return prior.Study()


def network(args,study):
    if args.model=='m1':
        from types import SimpleNamespace
        net = SimpleNamespace(body=camera.Camera().load_m1(args.source))
    else:
        net = driver.initial(args)
    net = study.initialize(net,'blind')
    require(sum(p.numel() for p in net.parameters() if p.requires_grad)==19820192,
            'Only the BEV and 16-height decoder should train')
    return net


def code(study):
    path = Path(sys.modules[type(study).__module__].__file__)
    adapter = sequence.source
    extra = (__file__,prior.__file__,path,adapter.JOINT,adapter.PLUGIN/'datasets/priorocc_student_window.py',
             adapter.PLUGIN/'models/model_utils/priorocc_student_inputs.py')
    return driver.sources((*study.files,*extra))


def signature(args,train,val,study):
    files = None if args.model=='m1' else dict(bundle=digest(args.bundle/'record.json'),
                                              weights=digest(args.bundle/f'model{args.replica}.npz'))
    return dict(format='priorocc34-spatial-1',model=args.model,source=digest(args.source),prior=files,
                version=args.version,train=train.identity,val=val.identity,seed=args.seed,replica=args.replica,
                batch=args.batch,epochs=args.epochs,lr=args.lr,decay=args.decay,torch=str(torch.__version__),
                code=code(study),optimizer='AdamW-fused',precision='bf16',draw=4096,policy='blind')


def validate(args):
    require(args.batch>0 and args.epochs>0 and min(args.workers,args.steps,args.save_every,args.seed)>=0,
            'Invalid budget or seed')
    require(0.<args.lr<1 and 0.<=args.decay<1 and all(n>=1 for n in args.save_at),'Invalid optimizer or save interval')
    require(not args.out.exists(),'Use a fresh output folder, including for continuation runs')


def run(args):
    validate(args)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,val = sequence.splits(args.root,args.version)
    study = method(args)
    ds = study.clips(train,args.seed,'blind')
    cfg = signature(args,train,val,study)
    net = network(args,study).to('cuda',memory_format=torch.channels_last).train()
    params = study.parameters(net,'blind')
    opt = torch.optim.AdamW(params,lr=args.lr,weight_decay=args.decay,fused=True)
    prior_state = None if args.resume is None else learn.restore(args.resume,net,opt,cfg,train)
    start = 0 if prior_state is None else prior_state['step']
    per_epoch = (len(ds)+args.batch-1)//args.batch
    total = per_epoch*args.epochs
    end = min(start+args.steps,total) if args.steps else total
    require(start<end,'No remaining updates')
    stream = sequence.order(len(ds),args.batch,args.epochs,args.seed,start)
    extra = dict(prefetch_factor=1) if args.workers else {}
    loader = DataLoader(ds,batch_sampler=islice(stream,end-start),num_workers=args.workers,pin_memory=True,
                        generator=torch.Generator().manual_seed(args.seed),**extra)
    args.out.mkdir(parents=True)
    (args.out/'config.json').write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    print('training',args.model,len(ds),per_epoch,start,end,flush=True)
    saved = []
    log = args.out/'training.jsonl'
    peak = 0.
    seen = 0
    begin = last = perf_counter()
    expected = sequence.order(len(ds),args.batch,args.epochs,args.seed,start)
    with log.open('x',buffering=1) as f:
        for step,clip in enumerate(loader,start+1):
            arrived = perf_counter()
            order = [[int(epoch),train.anchors[i]] for epoch,i in next(expected)]
            require(clip.index.tolist()==[i for _,i in order],'Training positions out of order')
            if step==start+1 and prior_state:
                require(order==prior_state['next_batch'],'Skipped a saved example')
            opt.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            check = step in (start+1,end) or step%per_epoch==0
            _,loss,stats = study.loss(net,clip,'blind',check)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            norms = learn.gradients(net) if check else None
            grad = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            finish = perf_counter()
            row = dict(step=step,order=order,loss=float(loss.detach()),norm=float(grad),stats=stats,
                       gradients=norms,wait=arrived-last,update=finish-arrived,
                       allocated=torch.cuda.max_memory_allocated()/2**20,
                       reserved=torch.cuda.max_memory_reserved()/2**20)
            f.write(json.dumps(row,allow_nan=False)+'\n')
            peak = max(peak,row['allocated'])
            seen += len(order)
            if check or step%50==0:
                print(step,round(row['loss'],4),round(row['allocated'],2),round(finish-begin,2),flush=True)
            if step in args.save_at or step==end or (args.save_every and step%args.save_every==0):
                saved.append(learn.save(args.out,net,opt,cfg,step,train))
            last = perf_counter()
    require(len(opt.state)==len(params) and saved[-1]['step']==end and code(study)==cfg['code'],
            'Incomplete optimization or changed code')
    report = dict(config=cfg,device=torch.cuda.get_device_name(),data=len(ds),workers=args.workers,peak=peak,
                  steps_per_epoch=per_epoch,start=start,end=end,seen=seen,elapsed=perf_counter()-begin,
                  tensors=len(params),parameters=sum(p.numel() for p in params),resume=prior_state,
                  checkpoints=saved,log=digest(log))
    (args.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def parser():
    p = ArgumentParser()
    for key in ('root','source','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--version',choices=['v1.0-mini','v1.0-trainval'],required=True)
    p.add_argument('--model',choices=['prior','m1'],default='prior')
    p.add_argument('--bundle',type=Path,default=learn.DEFAULT)
    p.add_argument('--seed',type=int,default=327)
    p.add_argument('--replica',type=int,choices=[0,1],default=0)
    p.add_argument('--lr',type=float,default=1.e-5)
    p.add_argument('--decay',type=float,default=1.e-4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--steps',type=int,default=0,help='Maximum additional steps. Zero uses remaining epochs.')
    p.add_argument('--resume',type=Path)
    p.add_argument('--save-every',type=int,default=0)
    p.add_argument('--save-at',type=int,nargs='*',default=[])
    return p


if __name__=='__main__':
    run(parser().parse_args())
