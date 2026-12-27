"""Re-fit our original observation/forecast readout with multi-label priors."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import sys
import json
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v264 as control, train_v265 as fitted
bank,x,require,digest = control.bank,control.x,control.require,control.digest
ARMS = ('blind-paired-center','blind-paired-density','blind-paired-presence','blind-paired-merge',
        'blind-paired-wide','blind-paired-joint','blind-mismatch-presence','blind-reverse-presence',
        'blind-survive-presence','blind-original-presence','same-paired-presence','same-original-presence')
BASE = Path('experiment_reports/v264/blind-paired-pyramid')


def decode(arm):
    style,mode,kind = arm.split('-')
    require(kind in fitted.MODES and style in ('same','blind') and mode in ('original',*control.field.MODES),
            'Unregistered target')
    return style,mode,kind


def input_files():
    deps = [Path(__file__),Path(control.__file__),Path(fitted.__file__),fitted.OUT/'summary.json',
            fitted.area.OUT/'checks.json']
    return {**control.inputs(['pyramid']),**{str(p):digest(p) for p in deps}}


def reference(names,tally,fold):
    root = BASE/str(fold)
    meta = json.loads((root/'record.json').read_text())
    require(digest(root/'counts.npz')==meta['counts'],'Bad reference')
    with np.load(root/'counts.npz',allow_pickle=False) as v:
        require(v['modes'].tolist()==names,'Different ablations')
        cm = v['cm']
    require(np.array_equal(cm.sum(-1),tally.sum(-1)),'Different mask')
    err = np.abs(cm-tally).sum()/cm.sum()
    require(err<.001,'Center cannot reproduce the pyramid model')
    return float(err)


def main(args):
    require(not args.out.exists() and len(args.arms)==len(set(args.arms)),'Fresh run required')
    if 'blind-paired-center' in args.arms:
        require(all((BASE/str(f)/'record.json').is_file() for f in args.folds),'Compare against v264')
    model = x.backbone(args.source)
    original,pack = x.f.labels.open_train()
    data = control.prev.select(original,'pyramid')
    gt = x.t.train.score_targets(pack,data.ids)
    folds = x.outer.grouping(data)
    programs = input_files()
    for fold in args.folds:
        train,hold = x.outer.split(data,folds,fold)
        valid_gt = x.subset(data,gt,hold)
        sample = bank.prepare_train(data,x.subset(data,gt,train),train,x.t.SEEDS)
        check = bank.prepare_eval(data,valid_gt,hold)
        for arm in args.arms:
            start = time.monotonic()
            style,mode,kind = decode(arm)
            prior = fitted.load(kind,fold,train,hold)
            obs = control.View(model,prior,style,mode,True)
            heads,training = bank.fit(obs,data,sample)
            elapsed = time.monotonic()-start
            names,tally = bank.score(obs,data,check,heads,verify=valid_gt)
            meta = dict(source=model.signature['checkpoint'],arm=arm,inputs=programs,seeds=x.t.SEEDS,
                        average_positions=False,prior=kind,epoch=6,fit=elapsed,elapsed=time.monotonic()-start)
            if arm=='blind-paired-center':
                meta['replay_error'] = reference(names,tally,fold)
            x.save(args.out/arm/str(fold),data,fold,train,hold,names,tally,training,meta)
            print(fold,arm,round(elapsed,2),round(meta['elapsed'],2),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    p.add_argument('--arms',nargs='+',default=ARMS)
    main(p.parse_args())
