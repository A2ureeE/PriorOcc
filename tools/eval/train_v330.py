"""Single-epoch paired experiments with raw nuScenes inputs and causal replay."""
from pathlib import Path
from argparse import ArgumentParser
from time import perf_counter
from itertools import islice
import sys
import gc
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import adaptation as method, sequence, model
from tools.eval import train_v327 as learn, validate_v327 as valid

digest = model.digest


def require(ok,message):
    if not ok:
        raise ValueError(message)


def sources(extra=()):
    scripts = (__file__,valid.__file__,valid.online.__file__,valid.online.fast.__file__,
               valid.online.live.fast.__file__,method.__file__,method.sampling.__file__,
               method.paired.__file__,*extra)
    return {**learn.inputs(),**{str(Path(p).resolve().relative_to(Path.cwd())):digest(Path(p)) for p in scripts}}


class Trial:
    modes = method.MODES
    files = ()

    def clips(self,train,seed,arm):
        return method.Dataset(train,seed,arm)

    def initialize(self,net,arm):
        return net

    def parameters(self,net,arm):
        return [v for v in net.parameters() if v.requires_grad]

    def loss(self,net,clip,arm,check):
        return method.objective(net,clip,check)

    def predictor(self,net,arm):
        return valid.Predictor(net)


def initial(args):
    return model.Network().load_bundle(args.source,args.bundle,args.replica)


def train_one(trial,arm,train,args,code):
    torch.manual_seed(args.seed)
    cfg = dict(seed=args.seed,batch=args.batch,epochs=1)
    ds = trial.clips(train,args.seed,arm)
    net = trial.initialize(initial(args),arm).to('cuda',memory_format=torch.channels_last).train()
    params = trial.parameters(net,arm)
    optimizer = torch.optim.AdamW(params,lr=args.lr,weight_decay=args.decay,fused=True)
    batches = sequence.order(len(ds),args.batch,1,args.seed)
    total = (len(ds)+args.batch-1)//args.batch
    end = min(args.smoke or total,total)
    options = dict(prefetch_factor=1) if args.workers else {}
    loader = DataLoader(ds,batch_sampler=islice(batches,end),num_workers=args.workers,pin_memory=True,
                        generator=torch.Generator().manual_seed(args.seed),**options)
    start = previous = perf_counter()
    steps = []
    for i,clip in enumerate(loader,1):
        arrived = perf_counter()
        order = learn.next_batch(train,i-1,cfg)
        require(clip.index.tolist()==[j for _,j in order],'Unpaired minibatch')
        check = i==1 or i==end
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        occupancy,semantic,checks = trial.loss(net,clip,arm,check)
        loss = occupancy+semantic
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite loss')
        loss.backward()
        groups = learn.gradients(net) if check else {}
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        finish = perf_counter()
        row = dict(step=i,ids=clip.index.tolist(),wait=arrived-previous,update=finish-arrived,
                   occupancy=float(occupancy.detach()),semantic=float(semantic.detach()),gradient=float(norm),
                   groups=groups,checks=checks,peak=torch.cuda.max_memory_allocated()/2**20)
        steps.append(row)
        if check or not i%15:
            print(arm,i,*(round(row[k],4) for k in ('occupancy','semantic','update','peak')),flush=True)
        previous = perf_counter()
    require(len(steps)==end and len(optimizer.state)==len(params),'Incomplete optimizer updates')
    state = {k:x.detach().cpu() for k,x in net.state_dict().items()}
    summary = dict(steps=steps,parameters=sum(p.numel() for p in params),tensors=len(params),
                   seconds=perf_counter()-start,state=learn.content_hash(state),name=arm)
    path = args.store/(arm+'.pt')
    with path.open('xb') as f:
        torch.save(state,f)
    summary['file'] = digest(path)
    summary['code'] = code
    with (args.store/(arm+'.json')).open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')
    return summary


def bodies(trial,rows,args):
    controls = {'initial':valid.Predictor(initial(args))}
    # An unmodified replay can always be compared to a stored reference.
    for arm,r in rows.items():
        path = args.store/(arm+'.pt')
        require(digest(path)==r['file'],'Changed trial file')
        params = torch.load(path,map_location='cpu',weights_only=True)
        require(learn.content_hash(params)==r['state'],'Snapshot mismatch')
        net = trial.initialize(initial(args),arm)
        net.load_state_dict(params,strict=True)
        controls[arm] = trial.predictor(net,arm)
    return controls


@torch.inference_mode()
def evaluate(trial,rows,data,args):
    predictors = bodies(trial,rows,args)
    n = len(data.tokens)
    scoring = {k:valid.Delayed(n,data.anchors,data.scenes) for k in predictors}
    for i in range(n):
        f = data.current(i)
        inputs = (f.k[None],f.extrinsics[None],f.motion.numpy(),f.gaps.numpy())
        values = {k:op.step(f.rgb,inputs).cpu().numpy() for k,op in predictors.items()}
        y,mask = data.read(i)
        for name,result in values.items():
            scoring[name].score(i,result,y,mask)
        if i%40==0:
            print('validated',i,flush=True)
    cm = np.stack([r.finish() for r in scoring.values()])
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))
    path = Path('experiment_reports/v327/counts.npz')
    require(json.loads(path.with_name('record.json').read_text())['outputs']['counts.npz']==digest(path),
            'Unexpected validation control')
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(data.tokens,f['tokens'])
        np.testing.assert_array_equal(data.scenes,f['scenes'])
        np.testing.assert_array_equal(np.flatnonzero(f['anchors']),data.anchors)
        previous = f['cm'][0]
        np.testing.assert_array_equal(previous.sum(-1),cm[0].sum(-1))
    difference = int(np.abs(cm[0].astype('i8')-previous).sum()//2)
    if args.replica==0:
        require(difference/previous.sum()<.003,'Unknown initial model')
    names = list(predictors)
    anchors = np.zeros(n,dtype=bool)
    anchors[list(data.anchors)] = True
    return (dict(cm=cm,scenes=np.asarray(data.scenes),arms=names,anchors=anchors,tokens=data.tokens),
            dict(reference=digest(path),minimum=difference))


def main(trial):
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--bundle',type=Path,default=learn.DEFAULT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--store',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=327)
    parser.add_argument('--replica',type=int,choices=[0,1],default=0)
    parser.add_argument('--batch',type=int,default=4)
    parser.add_argument('--lr',type=float,default=1.e-5)
    parser.add_argument('--decay',type=float,default=1.e-4)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--arms',nargs='+',choices=trial.modes,default=trial.modes)
    parser.add_argument('--smoke',type=int,default=0,help='Short training only. No published scores.')
    parser.add_argument('--resume',action='store_true',help='Reuse only complete, hash-matched arms')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    require(len(set(args.arms))==len(args.arms) and not args.out.exists(),'New evaluation only')
    require(args.batch>0 and args.lr>0 and args.smoke>=0 and args.workers>=0,'Invalid training settings')
    args.store.mkdir(parents=True,exist_ok=args.resume)
    train,test = sequence.splits(args.root,'v1.0-mini')
    spec = dict(source=digest(args.source),bundle=digest(args.bundle/'record.json'),replica=args.replica,
                train=train.identity,val=test.identity,batch=args.batch,seed=args.seed,lr=args.lr,decay=args.decay,
                smoke=args.smoke,code=sources(trial.files),torch=str(torch.__version__))
    cfg = args.store/'spec.json'
    if cfg.exists():
        require(args.resume and json.loads(cfg.read_text())==spec,'Existing trial settings differ')
    else:
        cfg.write_text(json.dumps(spec,indent=2,allow_nan=False)+'\n')
    steps = {}
    for arm in args.arms:
        path = args.store/(arm+'.json')
        if args.resume and path.exists():
            r = json.loads(path.read_text())
            require(r['code']==spec['code'] and r['name']==arm and
                    digest(path.with_suffix('.pt'))==r['file'],'Incomplete result')
            steps[arm] = r
        else:
            steps[arm] = train_one(trial,arm,train,args,spec['code'])
        gc.collect()
        torch.cuda.empty_cache()
    if args.smoke:
        return
    report,reference = evaluate(trial,steps,test,args)
    require(sources(trial.files)==spec['code'],'Code changed during training')
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'counts.npz',**report)
    valid.csv(args.out,report['cm'],report['arms'],report['scenes'])
    record = dict(spec=spec,control=reference,arms=steps,device=torch.cuda.get_device_name(),
                  outputs={x.name:digest(x) for x in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(Trial())
