"""Refit on the six scenes, then evaluate historical four-scene development data."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v270 as classifier, taps_v270 as features, cross_v264 as compare
x,digest,require,bank = compare.x,compare.digest,compare.require,compare.bank
ARMS = ('same-original-self','blind-original-self','same-original-center','blind-original-center',
        'blind-paired-center','blind-paired-presence','blind-paired-density','blind-paired-merge',
        'blind-original-presence','blind-original-center1','blind-paired-presence1',
        'coupled-original-center','shuffle-original-center','blind-paired-clear','blind-paired-roll')


def decode(arm):
    style,field,learner = arm.split('-')
    seed = int(learner.endswith('1'))
    if seed:
        learner = learner[:-1]
    require(learner in ('self',*classifier.MODES) and style in ('same','blind','coupled','shuffle')
            and field in ('original',*compare.field.MODES),'Unknown configuration')
    return style,field,learner,seed


def sources():
    paths = [Path(__file__),Path(compare.__file__),Path(classifier.__file__),Path(features.__file__),
             classifier.OUT,features.OUT]
    return {**compare.inputs(['pyramid']),**{str(p):digest(p) for p in paths}}


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'New experiment only')
    model,frozen = x.c.models(args.source)
    original,gt = x.c.observations()
    data = {s:features.attach(d) for s,d in original.items()}
    train = original['train']
    indices = list(range(len(train.ids)))
    require(len(indices)==242 and len(train.anchors)==206 and len(original['test'].ids)==162,
            'Wrong six to four scene replay')
    plan = bank.prepare_train(train,gt['train'],indices,x.t.SEEDS)
    hashes = sources()
    for name in args.arms:
        start = time.monotonic()
        style,field,kind,seed = decode(name)
        shared = kind!='self'
        sample = data if shared else original
        prior = classifier.load(kind,seed=seed) if shared else x.f.load(0).cuda().eval().requires_grad_(False)
        obs = compare.View(model,prior,style,field,shared)
        table,history = bank.fit(obs,sample['train'],plan)
        heads = {s:table['only_prior'+str(s)] for s in x.t.SEEDS}
        records = {s:history['only_prior'+str(s)] for s in x.t.SEEDS}
        out = args.out/name
        metrics,checks = x.v.evaluate(out,obs,sample['test'],gt['test'],heads,frozen,False)
        if name=='same-original-self':
            _,old = compare.visual.readout(model)
            for s in x.t.SEEDS:
                key = 'fitted'+str(s)
                for stat in ('now','future_mean','two_seconds'):
                    require(abs(metrics[key][stat]-old['metrics'][key][stat])<.015,'Reference mismatch')
        compare.visual.save(out,model,'development_refit',records,metrics,checks,start,hashes,name,'refit')
        del table,heads,obs,prior
        gc.collect()


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--arms',nargs='+',default=ARMS)
    main(parser.parse_args())
