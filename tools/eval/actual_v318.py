"""One paired protocol for causal interventions before and after temporal alignment.

A family provides observations and the pure per-frame update. It never gets
ground truth, sample positions or any image following the observation.
"""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import gc
import json
import sys

import numpy as np
import torch

from tools.eval import fit_v316 as parallel, fit_v315 as memory, fit_v312 as ref

tip, x, t, field, joint, old = ref.tip, ref.x, ref.t, ref.field, ref.joint, ref.old
EPOCHS, COUNT = ref.EPOCHS, ref.COUNT
require, digest = ref.require, ref.digest


class Family:
    loss = 'batch'

    def dependencies(self):
        return {}

    def stamps(self,fold):
        return ref.stamps(fold)

    def modules(self,fold,train,hold):
        return None

    def observe(self,net,frame,visual,extra,check):
        raw,cue,other = memory.research.observe(net,frame,visual,check)
        return raw,dict(refit=cue,wrong=other)

    def step(self,arm,raw,plain,mod,previous,cues,step,maps,link):
        cue = cues['refit' if arm=='raw' else arm]
        current = plain if arm=='raw' else mod.volume(raw,cue,2)
        return memory.step_one('refit',current,plain,previous,cue,None,step,maps,link)


def sources(study):
    paths = (Path(__file__),Path(parallel.__file__),Path(sys.modules[type(study).__module__].__file__))
    return {**parallel.files(),**study.dependencies(),**{str(p):digest(p) for p in paths}}


@torch.no_grad()
def build(study,net,images,data,gt,train,hold,fold,smoke,arms):
    visual = ref.setup(net,train,hold,fold)
    extra = study.modules(fold,train,hold)
    _,heads,_,motion = visual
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
        raw,cues = study.observe(net,x.c.frame(images,j),visual,extra,step.cold)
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
            for tag in arms:
                record = study.step(tag,raw,plain,adjust,memory.get((seed,tag)),cues,step,maps,tracks[seed+1])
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


def read(study,arm,fold,train,hold,source,inputs,root):
    data = json.loads((root/arm/str(fold)/'record.json').read_text())
    require(data['arm']==arm and data['fold']==fold and data['train']==train and data['hold']==hold and
            data['inputs']==inputs and data['source']==source and data['prior']==study.stamps(fold) and
            data['epochs']==EPOCHS and data['size']==COUNT and len(data['fit'])==2 and
            all(len(r['losses'])==EPOCHS for r in data['fit']),'Unexpected training record')
    return [ref.restore('raw',r) for r in data['fit']]


def train_models(study,args):
    inputs = sources(study)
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
                read(study,arm,fold,train,hold,source,inputs,args.out)
            else:
                arms.append(arm)
        if not arms:
            continue
        banks,stats = build(study,net,images,data,gt,train,hold,fold,args.smoke,arms)
        print('cache',fold,len(stats['anchors']),stats['checks'][0],round(monotonic()-start,2),flush=True)
        for arm in arms:
            tic = monotonic()
            row = [parallel.fit_arm(study.loss+'_'+arm,banks[s],s,args.smoke) for s in t.SEEDS]
            seconds = monotonic()-tic
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),
                  row[0]['losses'][-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            meta = dict(arm=arm,fold=fold,train=train,hold=hold,fit=row,seconds=seconds,stats=stats,
                        epochs=EPOCHS,size=COUNT,inputs=inputs,source=source,prior=study.stamps(fold))
            (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
            read(study,arm,fold,train,hold,source,inputs,args.out)
        del banks
        gc.collect()
        torch.cuda.empty_cache()
    require(sources(study)==inputs,'Changed training sources')


def inputs(family,name):
    paths = [Path('experiment_reports/v312')/name/'record.json']
    for fold in (range(4) if name=='train' else [-1]):
        paths.extend(family.root/k/str(fold)/'record.json' for k in family.arms)
        paths.extend(ref.ROOT/k/str(fold)/'record.json' for k in ref.law.LEGACY)
    return {**joint.files(name),**sources(family),**{str(p):digest(p) for p in paths}}


def setup(family,net,data,groups,name):
    source,prior = sources(family),ref.files()
    result = {}
    for i in set(groups):
        k = int(i) if name=='train' else -1
        a,b = (list(range(242)),[]) if k<0 else old.fit.fits.split(data,groups,k)
        update = {}
        for arm in (*ref.law.LEGACY,*family.arms):
            if arm in ref.law.LEGACY:
                models = ref.read(arm,k,a,b,net.signature['checkpoint'],prior)
            else:
                models = read(family,arm,k,a,b,net.signature['checkpoint'],source,family.root)
            update[arm] = [t.kernel.prepare(m) for m in models]
        result[i] = ref.setup(net,a,b,k),update,family.modules(k,a,b)
    return result


@torch.inference_mode()
def evaluate(family,net,name,args):
    arms = ('base','refit','raw',*family.arms)
    root = args.out/name
    require(not root.exists(),'New experiment only')
    sources = inputs(family,name)
    data,images,gt,groups,legacy = joint.temporal.ref.dataset(name,net)
    study = setup(family,net,data,groups,name)
    plan = old.bank.prepare_eval(data,gt,list(range(len(groups))))
    n = 6 if args.smoke else len(plan)
    cm = np.zeros((len(arms),2,n,5,18,18),'i4')
    stats = np.zeros((len(arms),2,n,2,2),'f8')
    scenes = sorted(set(data.scenes))
    events = np.zeros((len(arms),2,len(scenes),4,18,18,18),'i8')
    original,active = joint.Memory(),joint.Memory()
    start = monotonic()
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or groups[j]==groups[j-1]),'Invalid sequence')
        if step.cold:
            states = {}
        group = groups[j]
        visual,updates,extra = study[group]
        pupils,heads,constant,motion = visual
        frame = x.c.frame(images,j)
        maps = old.route.trajectory(step.pose,200,200,torch.device('cuda'))
        model,clocks = legacy[group]
        prim,initial = model(*frame)
        tracks = original.observe(prim,data,step,motion,False)
        raw,cues = family.observe(net,frame,visual,extra,step.cold)
        paths = active.observe(raw,data,step,motion,False)
        uncorrected = raw.float().softmax(-1).half().contiguous()
        preds = {arm:[] for arm in arms}
        for s,(cfg,mod) in enumerate(heads):
            a = clocks[s][1].volume(prim,initial,2)
            preds['base'].append(joint.predict(a,a if step.cold else states[s],maps,step,clocks[s][0],tracks[0]))
            states[s] = a
            for arm in arms[1:]:
                clock = updates[arm][s]
                link = paths[s+1]
                saved,now,prev,first,second = family.step(
                    arm,raw,uncorrected,mod,states.get((s,arm)),cues,step,maps,link)
                states[s,arm] = saved
                if link is None:
                    vol = t.kernel.predict((prev,now),step.pose,clock,first=step.cold)
                else:
                    vol = old.route.predict(prev,now,maps,clock,first,second)
                preds[arm].append(vol)
            for i,arm in enumerate(arms):
                link = tracks[0] if arm=='base' else paths[s+1]
                if link is not None:
                    stats[i,s,j] = [[len(p.site),p.weight.sum()] for p in link]
        rows = [preds[k] for k in arms]
        cm[:,:,j],changes = joint.temporal.score(rows,data,gt,step)
        events[:,:,scenes.index(data.scenes[j])] += changes
        if j%40==0:
            np.testing.assert_array_equal(cm[:,:,j],old.bank.count([p for row in rows for p in row],step)
                                          .reshape(len(arms),2,5,18,18))
            print(name,j,round(monotonic()-start,2),round(torch.cuda.max_memory_allocated()/2**20),flush=True)
        del preds,rows
    joint.compare(cm,arms,name,[(k,'v312',k) for k in ('refit','raw')])
    require(sources==inputs(family,name),'Changed sources')
    joint.temporal.finish(root,data,groups,name,arms,cm,events,stats,args.smoke,sources,start)


def main(study):
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    parser.add_argument('--fit',action='store_true')
    parser.add_argument('--folds',nargs='+',type=int,choices=[-1,0,1,2,3],default=[0,1,2,3,-1])
    parser.add_argument('--arms',nargs='+',choices=study.arms,default=list(study.arms))
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    require(len(set(args.arms))==len(args.arms) and not set(study.arms)&{'base','refit','raw'},
            'Repeated or reserved name')
    if args.fit:
        train_models(study,args)
    else:
        model = x.backbone(args.source)
        for name in args.names:
            evaluate(study,model,name,args)
            gc.collect()
            torch.cuda.empty_cache()
