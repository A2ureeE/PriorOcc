"""Re-fit the causal readout after changing the 2D feature and ray transport.

Camera geometry, depth, temporal training budget and target sampling are
shared. Only per-training-fold semantic networks can enter the front end.
"""
from argparse import ArgumentParser
from pathlib import Path

import gc
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bank_v264 as bank, cross_v262 as prev, dev_v263 as visual
x,require,digest,field,taps = prev.x,prev.require,prev.digest,prev.field,prev.taps
BASE = Path('experiment_reports/v255/geometry')
TEACH = ('clear','roll','hard')
TAPPED = ('pyramid',*TEACH)
ARMS = ('same-original-self','blind-original-self','coupled-original-self','same-original-pyramid',
        'blind-original-pyramid','coupled-original-pyramid','shuffle-original-pyramid',
        'blind-paired-pyramid','blind-reverse-pyramid','blind-survive-pyramid','blind-mismatch-pyramid',
        'blind-uniform-pyramid','blind-density-pyramid','blind-paired-clear','blind-paired-roll',
        'blind-paired-self')


def decode(arm):
    style,mode,source = arm.split('-')
    require(style in visual.MODES and mode in ('original',*field.MODES)
            and source in ('self','balanced',*TAPPED),'Unknown experiment')
    return style,mode,source


def paths(teacher):
    require(teacher in TEACH,'Unknown supervision')
    return Path('work_dirs/v261_'+teacher),Path('experiment_reports/v261_'+teacher)


def load(source,fold,train,hold,device='cuda'):
    if source not in TEACH:
        return prev.load(source,fold,train,hold,6,device)
    work,out = paths(source)
    require(json.loads((out/'summary.json').read_text())['loss']==source,'Wrong image teacher treatment')
    return taps.load('pyramid',fold,train,hold,6,device,work=work,out=out)


def inputs(sources):
    files = [Path(m.__file__) for m in (bank,visual,visual.lift,visual.companion)]+[Path(__file__)]
    for source in set(sources).intersection(TEACH):
        files.append(paths(source)[1]/'summary.json')
    parents = prev.input_files(['pyramid' if k in TAPPED else k for k in sources])
    return {**parents,**{str(f):digest(f) for f in files}}


def render(mat,k,e,mode):
    if mode=='original':
        return mat.field
    p = x.o.flatten(mat.p)
    sites = field.lookup(field.centers(2,p.device,p.dtype),k,e)
    return field.trace(sites,p,mat.z,mat.a,mat.valid,mode).half()


class View:
    factor = 2

    def __init__(self,model,prior,style,mode,tapped):
        self.model,self.prior,self.style,self.mode = model,prior,style,mode
        self.tapped = tapped

    def __call__(self,image,k,e):
        base,other = prev.separate(image)
        if self.tapped and image.ndim!=5:
            raise ValueError('Missing shared layer')
        def prior(frame,xyz):
            return self.prior(other if self.tapped else frame,xyz)
        mat = visual.lift.obtain(self.model,prior,base,k,e)
        grid = visual.distribute(mat,self.style)
        cue = render(mat,k,e,self.mode)
        return self.model.spatial(grid)[0],cue


def replay_error(names,tally,fold):
    path = BASE/str(fold)
    meta = json.loads((path/'record.json').read_text())
    require(digest(path/'counts.npz')==meta['counts'],'Different baseline')
    with np.load(path/'counts.npz',allow_pickle=False) as data:
        orig = np.stack([data['cm'][data['modes'].tolist().index(name)] for name in names])
    require(np.array_equal(orig.sum(-1),tally.sum(-1)),'Different evaluation mask')
    err = np.abs(orig-tally).sum()/orig.sum()
    require(err<.001,'Self re-fit cannot reproduce original')
    return float(err)


def main(args):
    require(not args.out.exists() and len(args.arms)==len(set(args.arms)),'New experiment only')
    model = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    sources = {decode(arm)[2] for arm in args.arms}
    programs = inputs(sources)
    with_tap = prev.select(data,'pyramid') if sources.intersection(TAPPED) else None
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        valid_gt = x.subset(data,gt,hold)
        sample = bank.prepare_train(data,x.subset(data,gt,train),train,x.t.SEEDS)
        check = bank.prepare_eval(data,valid_gt,hold)
        for arm in args.arms:
            start = time.monotonic()
            style,mode,source = decode(arm)
            current = with_tap if source in TAPPED else data
            prior = load(source,fold,train,hold)
            obs = View(model,prior,style,mode,source in TAPPED)
            modes = x.BOTH if arm in ('same-original-self','blind-original-self') else ('only_prior',)
            heads,training = bank.fit(obs,current,sample,modes=modes)
            fit_at = time.monotonic()-start
            names,tally = bank.score(obs,current,check,heads,verify=valid_gt)
            meta = dict(source=model.signature['checkpoint'],arm=arm,inputs=programs,seeds=x.t.SEEDS,
                        average_positions=False,prior=source,epoch=6,fit=fit_at,elapsed=time.monotonic()-start)
            if arm=='same-original-self':
                meta['replay_error'] = replay_error(names,tally,fold)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,tally,training,meta)
            print(fold,arm,round(fit_at,2),round(meta['elapsed'],2),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    p.add_argument('--arms',nargs='+',default=ARMS)
    main(p.parse_args())
