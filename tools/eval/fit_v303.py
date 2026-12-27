"""Refit matched clocks for a continuous semantic field without re-encoding each arm."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v302 as run

x,t,field,v,dense = run.x,run.t,run.field,run.v,run.dense
require,digest,bank,ref = run.require,run.digest,run.history.bank,run.history.fit
ROOT = Path('experiment_reports/v303_fit')
ARMS = ('offset','range','displaced','tail','tail_wrong','coarse','teacher','roll')


def files():
    paths = [Path(__file__),Path(run.__file__),Path(dense.__file__)]
    return {**ref.inputs(),**run.training.files(),**{str(p):digest(p) for p in paths}}


def priors(arm,fold):
    key = {'coarse':'offset','tail':'offset','tail_wrong':'displaced'}.get(arm,arm)
    return [digest(root/k/str(fold)/'record.json') for root,k in
            ((ref.fits.ROOT,'height'),(run.training.ROOT,key))]


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    report = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(report['train']==train and report['hold']==hold and report['arm']==arm
            and report['fold']==fold and report['source']==source and report['inputs']==inputs
            and report['priors']==priors(arm,fold) and report['seeds']==list(t.SEEDS)
            and report['epochs']==6 and report['checks']['verified'],'Invalid fitted readout')
    return ref.decode(report)


def origins(ids,maps):
    if ids.ndim!=3 or ids.shape[1]!=5 or maps.shape!=(5,3,40000):
        raise ValueError('Expected per-horizon training sites')
    # Use native XYZ before any parent pooling, with -1 meaning no source.
    q = (ids//16).unsqueeze(2).expand(-1,-1,2,-1)
    xy = maps[None,:,:2].expand(len(ids),-1,-1,-1).gather(3,q).long()
    a,b = torch.where(xy>=0,xy*16+(ids%16)[:,:,None],-1).unbind(2)
    return torch.stack([a,b,ids,ids],-1)


def batches(plan):
    result,needed = {},{}
    for step in plan:
        if step.maps is None:
            continue
        j = step.index
        require(not step.cold and j not in result,'Unregistered frame')
        ids,y = [torch.stack(tup) for tup in zip(*(step.samples[s] for s in t.SEEDS))]
        site = origins(ids,step.maps)
        result[j] = [ids,y,site]
        for i in range(2):
            needed.setdefault(j-i,[]).append(site[...,i::2])
    unique = {}
    offset = 1
    for j,rows in sorted(needed.items()):
        union = torch.stack(rows).cuda()
        values,inv = torch.unique(union,return_inverse=True)
        start = int(values[0].item()<0)
        unique[j] = values[start:].cpu()
        index = (inv+offset-start).masked_fill_(union<0,0).int().cpu()
        for data,pos in zip(rows,index):
            data.copy_(pos)
        offset += len(unique[j])
    return result,unique,offset


@torch.no_grad()
def extract(mat,cam,k,e,students,arms,sites,check):
    # Normalize against the same reference as the complete grid in v30.2.
    q = field.trace('height',mat,cam,students['old'],check)
    size = q[:,:17].float().square().sum(1)
    parent = x.tr.compact(sites,2)
    for factor in (1,2):
        names = [s for s in arms if (s=='coarse')==(factor==2)]
        if not names:
            continue
        loc = sites if factor==1 else parent
        points = v.rays.centers(factor,k.device)[loc]
        layout = dense.pack(v.coordinates(points,k,e,cam.p))
        for arm in names:
            value = run.field_values(students,cam,arm)
            mass = layout.depth_mass if arm in ('tail','tail_wrong') else size[parent]*layout.active
            yield arm,dense.evidence(dense.logits(value,layout),mass)[:,:17]


def restore(data,sites):
    return torch.nn.functional.pad(data[sites],(0,3))


@torch.no_grad()
def make(net,old,students,images,plan,arms):
    draws,unique,count = batches(plan)
    n = len(draws)
    shape = (len(t.SEEDS),n,5,t.train.SAMPLES)
    raw = torch.empty(*shape,4,18,dtype=torch.float16)
    idx = torch.empty(*shape,4,dtype=torch.int32)
    labels = torch.empty(*shape,dtype=torch.long)
    cache = {arm:torch.zeros(count,17,dtype=torch.float16) for arm in arms}
    first = min(draws)
    at,base = 0,1
    checks = dict(verified=False,max_error={},sites=count-1,anchors=n)
    for step in plan:
        j = step.index
        if j not in unique:
            continue
        image,k,e = x.c.frame(images,j)
        mat,cam = field.decompose(net,old,image,k,e)
        cur = net.spatial(field.visual.distribute(mat,'blind'))[0]
        points = unique[j].cuda()
        for arm,hint in extract(mat,cam,k,e,students,arms,points,j==first-1):
            cache[arm][base:base+len(points)].copy_(hint)
        base += len(points)
        if j in (first-1,first):
            full = {a:(h,f) for a,h,f in run.variants(mat,cam,k,e,students,[],False) if a in arms}
        if j in draws:
            require(last==j-1 and not step.cold,'Missing observation')
            ids,y,source = draws.pop(j)
            labels[:,at].copy_(y)
            idx[:,at].copy_(source)
            maps = step.maps.to('cuda',dtype=torch.long)
            for s in t.SEEDS:
                loc = ids[s].cuda()
                vote = t.w.selected_votes(cur[None],prev[None],maps[None],loc[None])
                raw[s,at].copy_(vote.half())
                if j==first:
                    for arm,(h,f) in full.items():
                        test = restore(cache[arm],source[s]).cuda()
                        truth = x.tr.gather(h,prior[arm][0],maps,loc,f)
                        error = (test-truth).abs().float()
                        checks['max_error'][arm] = max(error.max().item(),checks['max_error'].get(arm,0.))
                        require(error.max()<=.002 and error.mean()<2.e-6,'Compressed hint mismatch')
            at += 1
        if j==first-1:
            prior = full
        elif j==first:
            del full,prior
            checks['verified'] = True
        prev,last = cur,j
    require(base==count and at==n and not draws and checks['verified'],'Incomplete readout bank')
    return raw,labels,idx,cache,checks


def refit(net,images,plan,train,hold,arms,fold,inputs,root):
    start = monotonic()
    students = run.parameters(fold,train,hold,run.training.files())
    old = field.reference(fold,train,hold)
    raw,labels,idx,cache,checks = make(net,old,students,images,plan,arms)
    print(fold,checks,round(monotonic()-start,2),flush=True)
    for arm in arms:
        report = {}
        tic = monotonic()
        trace = cache.pop(arm).cuda()
        for s in t.SEEDS:
            values = torch.empty((*raw[s].shape[:-1],38),device='cuda',dtype=torch.float16)
            for i in range(0,len(values),10):
                a = slice(i,i+10)
                values[a,...,:18].copy_(raw[s,a])
                values[a,...,18:].copy_(restore(trace,idx[s,a].cuda()))
            _,row = x.v.fit((values,labels[s]),s,'only_prior',False)
            report['only_prior'+str(s)] = row
            del values
        del trace
        path = root/arm/str(fold)
        data = dict(arm=arm,fold=fold,train=train,hold=hold,inputs=inputs,source=net.signature['checkpoint'],
                    priors=priors(arm,fold),seeds=list(t.SEEDS),epochs=6,training=report,checks=checks,
                    seconds=monotonic()-tic)
        path.mkdir(parents=True)
        (path/'record.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        read(arm,fold,train,hold,net.signature['checkpoint'],inputs,root)
        print(arm,fold,round(data['seconds'],2),round(report['only_prior0']['losses'][-1],6),flush=True)


def main(args):
    require(len(args.arms)==len(set(args.arms)) and len(args.folds)==len(set(args.folds)),'Duplicate trial')
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    images = ref.control.prev.select(data,'pyramid')
    groups = x.outer.grouping(data)
    for fold in args.folds:
        train,hold = ref.fits.split(data,groups,fold)
        require(data.name=='train' and len(train)+len(hold)==242,'Training split only')
        arms = []
        for arm in args.arms:
            if (args.out/arm/str(fold)/'record.json').exists() and args.resume:
                read(arm,fold,train,hold,net.signature['checkpoint'],inputs,args.out)
            else:
                arms.append(arm)
        if arms:
            plan = bank.prepare_train(data,x.subset(data,gt,train),train,t.SEEDS)
            refit(net,images,plan,train,hold,arms,fold,inputs,args.out)
            del plan
            gc.collect()
    require(inputs==files(),'Changed supervision or source')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    parser.add_argument('--folds',nargs='+',type=int,choices=[0,1,2,3,-1],default=[0,1,2,3,-1])
    parser.add_argument('--resume',action='store_true')
    main(parser.parse_args())
