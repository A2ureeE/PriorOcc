"""Transfer the locked world-motion protocol to four development scenes.

The same inferred raw movements are used with and without a fitted
semantic correction. There is no history of previous forecast outputs.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import move_v280 as trial, dev_v270 as dev, stream_v230 as st
from tools.eval import audit_v211 as reference

x,t,digest,require = trial.x,trial.t,trial.digest,trial.require
flow,older,ex = trial.flow,trial.old,trial.ex
SEEDS,CASES = trial.SEEDS,trial.CASES
MODELS = dict(prior='v270/blind-original-center',base='v277/m1range')
ROOT = Path('experiment_reports/v282')


def load(model,name):
    root = Path('experiment_reports')/MODELS[name]
    ref,ids,rec = reference.load(root)
    require(rec.get('provenance',rec)['source']==model.signature['checkpoint'],'Unmatched M1')
    configs = []
    for s in SEEDS:
        values = rec['training'][str(s)]
        if name=='base':
            heads = st.heads(dict(training={k:z['temporal'] for k,z in rec['training'].items()}),'cuda')
            configs.append((heads[s],None))
        else:
            h,m = x.v.restore(values['config'])
            configs.append((t.kernel.prepare(h),m))
    return configs,np.stack([ref['fitted'+str(s)] for s in SEEDS]),ids


def actions(j,motions,velocities):
    record = flow.load('test',j,motions)
    speeds = trial.unpack(record,'raw','continuous')
    options = dict(raw=speeds,reverse=-speeds,hard3=trial.unpack(record,'raw','hard3'),
                   pair=trial.unpack(record,'raw','pair'),oldshape=velocities)
    for name in ('bias','aligned','shift'):
        options[name] = trial.unpack(record,name,'continuous')
    result = {k:ex.prepare(v).to('cuda') for k,v in options.items()}
    result.update({k:result['raw'] for k in trial.MODES})
    require(set(result)==set(CASES)-{'still'},'Changed transport')
    return result


def check(counts,ref,order):
    np.testing.assert_array_equal(counts[0].sum(-1),ref[:,order].sum(-1))
    minimum = np.abs(counts[0].astype('i8')-ref[:,order]).sum((1,2,3,4))//2
    total = counts[0,0].sum()
    require(np.all(minimum/total<.0001),'Different frozen model')
    return dict(positions=int(total),minimum=minimum.tolist())


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Fresh replay only')
    net = x.backbone(args.source)
    pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    data = t.split_data('test',pack)
    images = dev.features.attach(data)
    gt = t.train.score_targets(pack,data.ids)
    views = trial.view.View(net,dev.classifier.load('center'),'blind','original',True)
    models = {name:load(net,name) for name in MODELS}
    for _,_,identity in models.values():
        np.testing.assert_array_equal(identity['tokens'],data.geometry['tokens'])
        np.testing.assert_array_equal(identity['indices'],data.ids)
    scenes = sorted(set(data.scenes))
    old = older.cache.read('test')
    motions = flow.read('test')
    order = np.arange(6 if args.smoke else len(data.ids))
    counts = np.zeros((len(MODELS),len(CASES),len(SEEDS),len(order),5,18,18),'i4')
    events = np.zeros((len(MODELS),len(CASES),len(SEEDS),len(scenes),4,18,18,18),'i4')
    stats = np.zeros((len(MODELS),len(order),len(SEEDS),len(CASES)-1,6))
    started = time.monotonic()
    for j in order:
        cold = x.begin(data,j,j-1)
        if cold:
            state = {}
            previous = None
        pose = t.get_pose(data.geometry,j)
        require(old['frames'][j]['token']==data.geometry['tokens'][j],'Image split mismatch')
        actor = older.component(older.cache.load('test',j,old))
        plan = None
        if j in data.anchors:
            transform = trial.fc.planar(data.geometry['prev2cur'][j,1])
            dt = float(data.geometry['gaps'][j,1])
            shape = older.reference(actor,previous,transform,dt).numpy()
            plan = actions(j,motions,shape)
        previous = actor
        raw,trace = views(*x.c.frame(images,j))
        plain = raw.softmax(-1).half().contiguous()
        outcomes = []
        for m,model in enumerate(MODELS):
            for s,(config,mod) in enumerate(models[model][0]):
                now = plain if mod is None else mod.volume(raw,trace,2)
                last = now if cold else state[m,s]
                answers,log = trial.predicted(last,now,pose,config,plan,cold,(j%20<3 or args.smoke))
                if log is not None:
                    stats[m,j,s] = log
                state[m,s] = now
                outcomes.append((m,s,answers))
        for m,s,pred in outcomes:
            trial.transition(data,gt,j,pred,counts[m,:,s,j],events[m,:,s,scenes.index(data.scenes[j])])
        if j%20==0:
            print(j,round(time.monotonic()-started,2),flush=True)
    for arr in (counts,events):
        totals = arr.sum(-1)
        require(np.array_equal(totals,np.broadcast_to(totals[0,0,0],totals.shape)),'Population mismatch')
    checks = {name:check(counts[m],models[name][1],order) for m,name in enumerate(MODELS)}
    args.out.mkdir(parents=True)
    paths = {k:args.out/(k+'.npz') for k in ['counts','events','accounting']}
    np.savez_compressed(paths['counts'],cm=counts,arms=CASES,models=list(MODELS),positions=order,
                        scenes=np.asarray(data.scenes)[order],tokens=data.geometry['tokens'][order],
                        anchors=np.array([j in data.anchors for j in order]))
    np.savez_compressed(paths['events'],cm=events,arms=CASES,models=list(MODELS),scenes=scenes)
    np.savez_compressed(paths['accounting'],mass=stats,arms=CASES[1:],models=list(MODELS))
    deps = [Path(__file__),flow.OUT/'test.json',older.cache.OUT,dev.features.OUT,dev.classifier.OUT]
    deps.extend(Path('experiment_reports')/v/'results.json' for v in MODELS.values())
    deps.extend(Path(m.__file__) for m in [trial,ex,trial.route,flow,older,flow.p,dev,trial.view,t.kernel])
    record = dict(arms=CASES,smoke=args.smoke,positions=len(order),models=MODELS,checks=checks,
                  source={str(f):digest(f) for f in deps},outputs={k:digest(f) for k,f in paths.items()},
                  seconds=time.monotonic()-started)
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(checks)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
