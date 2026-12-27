"""Fit both observation and temporal readouts on the same training draws.

Fold -1 is six-scene training for transfer. Never construct a test dataset
in this script. The independent control reuses the *same* image weights as
the joint field and retains both measured marginals.
"""
from pathlib import Path
import json
import gc
import sys
from argparse import ArgumentParser
from time import monotonic
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import field_v290 as field, bank_v264 as bank

control,x,fits = field.control,field.x,field.fits
t,digest,require = x.t,x.digest,x.require
ROOT = Path('experiment_reports/v291_fit')
ARMS = ('legacy','flat','range','height','height_mean','height_reverse','height_image',
        'displaced','clear','roll','oldflat')


def inputs():
    paths = [Path(m.__file__) for m in (field,bank,control,control.prev,control.visual,control.visual.lift,
             control.visual.companion,x,x.v,x.tr,t,t.kernel,t.w,field.dev)]
    paths += [Path(__file__),field.dev.OUT,fits.v.OUT/'summary.json']
    return {**fits.files(),**{str(p):digest(p) for p in paths}}


def record(arm,fold,train,hold,source,sources,out=ROOT):
    path = out/arm/str(fold)/'record.json'
    report = json.loads(path.read_text())
    require(report['train']==train and report['hold']==hold and report['arm']==arm
            and report['fold']==fold and report['inputs']==sources and report['source']==source
            and report['prior']==stamp(arm,fold),'Unmatched training')
    require(report['seeds']==list(t.SEEDS) and report['epochs']==6,'Unmatched clock')
    return report


def stamp(arm,fold):
    kind = arm.split('_')[0]
    if kind in ('legacy','oldflat'):
        return None
    return digest(fits.ROOT/kind/str(fold)/'record.json')


def decode(report):
    heads = []
    for s in t.SEEDS:
        item = report['training']['only_prior'+str(s)]
        require(item['seed']==s and len(item['losses'])==6 and item['config']['mode']=='only_prior',
                'Truncated supervision')
        head,mod = x.v.restore(item['config'])
        heads.append((t.kernel.prepare(head),mod))
    return heads


def fit_one(net,old,student,images,plan,train,hold,arm,fold,out,sources):
    dest = out/arm/str(fold)
    require(not dest.exists(),'Readout already exists')
    obs = field.View(net,old,student,arm)
    start = monotonic()
    _,results = bank.fit(obs,images,plan)
    item = dict(arm=arm,fold=fold,train=train,hold=hold,inputs=sources,source=net.signature['checkpoint'],
                seeds=list(t.SEEDS),epochs=6,training=results,prior=stamp(arm,fold),
                anchors=sum(row.maps is not None for row in plan),seconds=monotonic()-start)
    dest.mkdir(parents=True)
    (dest/'record.json').write_text(json.dumps(item,indent=2,allow_nan=False)+'\n')
    decode(record(arm,fold,train,hold,net.signature['checkpoint'],sources,out))
    print(arm,fold,round(item['seconds'],2),round(results['only_prior0']['losses'][-1],6),flush=True)


def main(args):
    require(len(args.arms)==len(set(args.arms)) and len(args.folds)==len(set(args.folds)),'Duplicate trial')
    sources = inputs()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    images = control.prev.select(data,'pyramid')
    folds = x.outer.grouping(data)
    for fold in args.folds:
        train,hold = fits.split(data,folds,fold)
        assert data.name=='train' and len(train)+len(hold)==242
        old = field.reference(fold,train,hold)
        plan = bank.prepare_train(data,x.subset(data,gt,train),train,t.SEEDS)
        for arm in args.arms:
            if (args.out/arm/str(fold)/'record.json').exists() and args.resume:
                decode(record(arm,fold,train,hold,net.signature['checkpoint'],sources,args.out))
                continue
            prior = field.load(arm,fold,train,hold)
            fit_one(net,old,prior,images,plan,train,hold,arm,fold,args.out,sources)
            gc.collect()
    require(sources==inputs(),'Changed source during refit')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    parser.add_argument('--folds',nargs='+',type=int,choices=[0,1,2,3,-1],default=[0,1,2,3,-1])
    parser.add_argument('--resume',action='store_true')
    main(parser.parse_args())
