"""Hold the transported readout training budget fixed across class memory rules."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import sys
import json
import gc
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v312 as ref, compare_v313 as research

x,t,joint,old = ref.x,ref.t,ref.joint,ref.old
tip,base,keep = ref.tip,ref.base,research.method
engine,require,digest = ref.engine,ref.require,ref.digest
field,setup,stamps = ref.field,ref.setup,ref.stamps
EPOCHS,COUNT = ref.EPOCHS,ref.COUNT
ARMS = ('class_mass','root','image','wrong','uniform','raw_root','raw_image','raw_wrong')
ROOT = Path('experiment_reports/v315_fit')


def files():
    paths = [Path(v.__file__) for v in (ref,keep,research.instant,research)]
    return {**ref.files(),**{str(p):digest(p) for p in [*paths,Path(__file__)]}}


def step_one(arm,calibrated,raw,prev,cue,wrong,step,maps,links):
    now = raw if arm.startswith('raw_') else calibrated
    mode = arm.removeprefix('raw_')
    if step.cold:
        require(links is None and prev is None,'A scene starts without a trajectory')
        return now,now,now,None,None
    require(prev is not None,'Uninitialized history')
    second = engine.sparse.transfer(prev,links[1],True) if links is not None else None
    if mode=='class_mass':
        saved = ref.state.update(now,prev,cue,maps[0,1],second)
        latest = research.instant.blend(now,saved,cue,'class_mass')
    elif mode=='refit':
        saved = ref.state.update(now,prev,cue,maps[0,1],second)
        latest = now
    else:
        source = wrong if mode=='wrong' else cue
        saved = latest = keep.update(now,prev,source,maps[0,1],second,'image' if mode=='wrong' else mode)
    first = engine.sparse.transfer(latest,links[0]) if links is not None else None
    return saved,latest,prev,first,second


@torch.no_grad()
def build(net,images,data,gt,train,hold,fold,smoke,arms):
    study = setup(net,train,hold,fold)
    _,heads,_,motion = study
    history = joint.Memory()
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    length = 6 if smoke else len(set(train)&data.anchors)
    count = 512 if smoke else COUNT
    size = (length,5,count)
    banks = {s:dict(labels=torch.empty(*size,dtype=torch.long),
                    **{k:torch.empty(*size,4,18,dtype=torch.float16) for k in arms}) for s in t.SEEDS}
    memory = {}
    labels,masks = gt
    stats,anchors = [],[]
    for step in plan:
        j = step.index
        anchor = j in data.anchors
        if step.cold:
            memory.clear()
        raw,cue,wrong = research.observe(net,x.c.frame(images,j),study,step.cold)
        plain = raw.float().softmax(-1).half().contiguous()
        tracks = history.observe(raw,data,step,motion,False)
        maps = old.route.trajectory(step.pose,200,200,raw.device)
        if anchor:
            require(not step.cold and tracks[1] is not None,'No motion before anchor')
            i = data.ids[j]
            n = len(anchors)
            anchors.append(j)
        for seed,(cfg,adjust) in enumerate(heads):
            bank = banks[seed]
            if anchor:
                ids,y = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,seed)
                ids = ids[:,:count].contiguous().cuda()
                bank['labels'][n].copy_(y[:,:count])
            current = adjust.volume(raw,cue,2)
            for tag in arms:
                record = step_one(tag,current,plain,memory.get((seed,tag)),cue,wrong,step,maps,tracks[seed+1])
                saved,now,prev,first,second = record
                memory[seed,tag] = saved
                if anchor:
                    votes = ref.law.rows(now,prev,maps,first,second,ids)
                    bank[tag][n].copy_(votes)
                    if n==0 or n%90==0:
                        live = old.route.predict(prev,now,maps,cfg,first,second)
                        k = torch.arange(5,device=ids.device)[:,None].expand_as(ids)
                        target = tip.law.decide(*tip.law.scores(votes.view(-1,4,18),k.flatten(),cfg)).view_as(ids)
                        actual = live.view(5,-1).gather(1,ids)
                        diff = int((target!=actual).sum())
                        require(diff<=1,'Changed spatial votes')
                        stats.append(dict(j=j,tag=tag,seed=seed,diff=diff,sites=ids.numel()))
        if len(anchors)==length:
            break
    require(len(anchors)==length and stats,'No training samples')
    totals = [b['labels'].reshape(-1).bincount(minlength=18).tolist() for b in banks.values()]
    if not smoke:
        prior = json.loads((ref.ROOT/'refit'/str(fold)/'record.json').read_text())['stats']
        require(prior['anchors']==anchors and prior['counts']==totals,'Unmatched v31.2 supervision')
    return banks,dict(anchors=anchors,checks=stats,counts=totals)


def fit_arm(tag,bank,seed,smoke):
    return ref.fit_arm('raw',dict(raw=bank[tag],labels=bank['labels']),seed,smoke)


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    data = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==stamps(fold) and
            data['epochs']==EPOCHS and data['size']==COUNT and len(data['fit'])==2 and
            all(len(r['losses'])==EPOCHS for r in data['fit']),'Changed training procedure')
    return [ref.restore('raw',r) for r in data['fit']]


def main(args):
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    images = field.control.prev.select(data,'pyramid')
    source = net.signature['checkpoint']
    for fold in args.folds:
        start = monotonic()
        train,hold = old.fit.fits.split(data,folds,fold)
        arms = []
        for arm in args.arms:
            if (args.out/arm/str(fold)/'record.json').exists() and args.resume:
                read(arm,fold,train,hold,source,inputs,args.out)
            else:
                arms.append(arm)
        if not arms:
            continue
        banks,stats = build(net,images,data,gt,train,hold,fold,args.smoke,arms)
        print('cache',fold,len(stats['anchors']),stats['checks'][0],round(monotonic()-start,2),flush=True)
        for arm in arms:
            tic = monotonic()
            row = [fit_arm(arm,banks[s],s,args.smoke) for s in t.SEEDS]
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row[0]['losses'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            meta = dict(arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
                        epochs=EPOCHS,size=COUNT,inputs=inputs,source=source,prior=stamps(fold))
            (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del banks
        gc.collect()
        torch.cuda.empty_cache()
    require(files()==inputs,'Changed training sources')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--folds',nargs='+',type=int,choices=[-1,0,1,2,3],default=[0,1,2,3,-1])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    main(p.parse_args())
