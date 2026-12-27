"""End-to-end negative and positive controls of the v24.8 paired predictions.

No optimizer. All arms share the *same* v248/paired weights for each seed.
The deliberately corrupted arms are diagnostic interventions only. No label
is read by any of the forward paths. A NumPy implementation checks the
allocation and XYZ accumulation. The final decisions are also spot checked
against a separate PyTorch implementation of the time head.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v248 as src, probe_v252 as ref, audit_v211 as report
v,c,t,f,tr,o = src.v,src.c,src.t,src.f,src.tr,src.o
require,digest = c.require,c.digest
PARENT = Path('experiment_reports/v248/paired')
CONTROL = ('paired','independent','reverse')
MODES = CONTROL+('strong','opposite','erase','uniform','wrong_class','wrong_pixel')
CHECK = {0,3,41,86,127,161}


def load(model):
    raw = json.loads((PARENT/'results.json').read_text())
    meta = raw['provenance']
    require(meta['source']==model.signature['checkpoint'] and not raw['smoke'] and
            meta['origin']=='pixel' and meta['arm']=='paired' and meta['factor']==2 and
            raw['counts']==digest(PARENT/'counts.npz') and raw['camera']==digest(t.cache.REPORT),
            'Incompatible previous experiment')
    for path,sha in meta['sources'].items():
        require(digest(Path(path))==sha,'Changed '+path)
    saved = {s:v.restore(raw['training'][str(s)]['config']) for s in t.SEEDS}
    require(all(m.mode=='only_prior' and m.weight[4:,:3].abs().min()>.01 for h,m in saved.values()),
            'Observation was not enabled')
    return saved


def proposals(observers,frame,j):
    obs = observers['paired']
    x,k,e = frame
    xyz = t.space.frustum(k,e)
    p = o.flatten(t.space.distributions(obs.model,x)[0])
    loc,ok = map(o.flatten,f.labels.cell_indices(xyz))
    z,a = obs.image_cues(x,xyz,p)
    raw = obs.front(x,k,e)
    plans,fields = {},{}
    valid = p*ok
    stat = dict(position=j,total=float(valid.sum()),sites=int(ok.sum()),rays=int(ok.any(1).sum()))
    for mode in CONTROL:
        plans[mode] = plan = o.assign(p,ok,a,z,mode)
        fields[mode] = field = tr.reduce(p,ok,loc,z,a,mode,2)
        sign = ref.conflict(valid,plan.mobile,a)
        stat[mode+'_correct'] = int((sign>1.e-8).sum())
        stat[mode+'_inverted'] = int((sign< -1.e-8).sum())
        stat[mode+'_cov'] = float(sign.sum())
        stat[mode+'_budget_err'] = float((plan.mobile.sum(1)-valid.sum(1)*plan.share[:,0]).abs().max())
        require(stat[mode+'_budget_err']<2.e-6 and plan.mobile.min()>-1.e-6 and
                (plan.mobile-valid).max()<1.e-6,'Allocation outside constraints')
        if j in CHECK:
            expected,grid = ref.manual(p,ok,a,z,loc,mode)
            stat[mode+'_cpu'] = float(np.abs(expected-plan.mobile.cpu().numpy()).max())
            mass = field[:,:17].square()*field[:,17:18].exp()
            stat[mode+'_cpu_pool'] = float(np.abs(grid-mass.cpu().numpy()).sum()/stat['total'])
            require(stat[mode+'_cpu']<1.e-5 and stat[mode+'_cpu_pool']<1.e-5,'Independent role check failed')
            # Exact public operator used in the original experiment including
            # its argument wiring and the pre-time half precision conversion.
            observed,actual = observers[mode](*frame)
            rmse = float((raw-observed).norm()/raw.norm())
            diff = float((actual.float()-field.half().float()).abs().sum()/field.sum())
            stat[mode+'_forward'] = diff
            stat[mode+'_spatial'] = rmse
            require(diff<1.e-4 and rmse<1.e-4,'Experiment routed different inputs')
    require(stat['paired_cov']>0 and stat['reverse_cov']<0 and abs(stat['independent_cov'])<1.e-3,
            'Expected order inversion did not occur')
    mass = {key:plans[key].mobile for key in CONTROL}
    base = fields['paired']
    den = base[:,17:18].exp()
    for name in ('strong','opposite'):
        mobile = ref.extreme(valid,plans['paired'].share,a,name=='opposite')
        require((mobile.sum(1)-valid.sum(1)*plans['paired'].share[:,0]).abs().max()<2.e-6,
                'Stress control changed class budget')
        joint = ref.fields(mobile,valid,z,loc,ok)
        fields[name] = torch.cat([(joint/den).sqrt(),base[:,17:]],1)
        mass[name] = mobile
    for pair,l,r in [('normal','paired','reverse'),('stress','strong','opposite'),
                     ('center','paired','independent')]:
        shifted = (mass[l]-mass[r]).abs().sum(1)
        stat[pair+'_shift'] = float(shifted.sum())
        stat[pair+'_large'] = int((shifted>.01).sum())
        def pool(x):
            return x[:,:17].float().square()*den
        stat[pair+'_pooled'] = float(.5*(pool(fields[l])-pool(fields[r])).abs().sum())
        stat[pair+'_quant'] = float(.5*(pool(fields[l].half())-pool(fields[r].half())).abs().sum())
    fields['erase'] = torch.zeros_like(base)
    fields['uniform'] = tr.reduce(p,ok,loc,torch.zeros_like(z),torch.zeros_like(a),'paired',2)
    fields['wrong_class'] = torch.cat([base[:,:17].roll(8,1),base[:,17:]],1)
    u,b = src.intervene(z,a,'roll')
    fields['wrong_pixel'] = tr.reduce(p,ok,loc,u,b,'paired',2)
    return raw,{key:fields[key].half() for key in MODES},stat


def verify_time(pair,head,pred,pose,cold):
    ids = torch.arange(0,640000,37,device=pred.device)
    errors = 0
    for k in range(5):
        votes = t.fp.query(pair,t.fp.indices(pose,k,200,200,'cuda'),ids)
        if cold:
            votes[:,1::2] = 0.
            votes[:,4] = 0.
        errors += int((head.decide(votes,k)!=pred[k].flatten()[ids]).sum())
    require(errors/(len(ids)*5)<1.e-4,'Time implementation diverged')
    return errors,5*len(ids)


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'New audit output required')
    model,_ = c.models(args.source)
    data,gt = c.observations()
    dev = data['test']
    labels,masks = gt['test']
    order = list(range(5 if args.smoke else len(dev.ids)))
    observers = {name:src.Observe(model,'pixel',name,2) for name in CONTROL}
    heads = load(model)
    configs = {s:t.kernel.prepare(h) for s,(h,_) in heads.items()}
    tests = [(name,s) for name in MODES for s in t.SEEDS]
    names = [name+str(s) for name,s in tests]
    tally = np.zeros((len(tests),len(order),5,18,18),np.int32)
    previous = {}
    metrics,events = [],[]
    independent = np.array([0,0],dtype=np.int64)
    for j in order:
        cold = not bool(dev.geometry['gaps'][j,1])
        require(cold==(j==0 or dev.scenes[j]!=dev.scenes[j-1]),'History reached another scene')
        raw,traces,stat = proposals(observers,c.frame(dev,j),j)
        pose = t.get_pose(dev.geometry,j)
        current,answer = {},{}
        for n,(name,s) in enumerate(tests):
            head,mod = heads[s]
            now = mod.volume(raw,traces[name],2)
            key = (name,s)
            pair = (now if cold else previous[key],now)
            pred = t.kernel.predict(pair,pose,configs[s],first=cold)
            if j in CHECK and name in ('paired','reverse','erase','wrong_class'):
                independent += np.array(verify_time(pair,head,pred,pose,cold))
            previous[key] = now
            if name=='paired':
                current[s] = now
            stat[names[n]+'_tv'] = float(.5*(now.float()-current[s].float()).abs().sum()/640000.)
            answer[key] = pred
        metrics.append(stat)
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            idx = dev.ids[j+k]
            y,visible = labels[idx].cuda().long(),masks[idx].cuda().bool()
            visible = visible&(y<18)
            # Independent histogram. Prediction-major indices, then transpose.
            use = torch.where(visible.flatten())[0]
            truth = y.flatten()[use]
            preds = torch.stack([answer[key][k].flatten() for key in tests]).index_select(1,use)
            old = preds[:2].repeat(len(tests)//2,1)
            change = preds!=old
            nums = torch.stack([change.sum(1),((preds==truth)&change).sum(1),((old==truth)&change).sum(1),
                                ((preds==17)!=(old==17)).sum(1),((preds!=17)&(old!=17)&change).sum(1)],1).cpu().tolist()
            # Block by groups on CPU to avoid GPU atomics for frequent empty labels.
            truth,preds = truth.cpu().numpy(),preds.cpu().numpy()
            for n,(name,s) in enumerate(tests):
                cm = np.bincount(preds[n].astype(np.int32)*18+truth,minlength=324).reshape(18,18).T
                tally[n,j,k] = cm
                if j in CHECK:
                    np.testing.assert_array_equal(cm,t.mini_scores.confusion(labels[idx].numpy(),masks[idx].numpy(),
                                                                  answer[(name,s)][k].cpu().numpy()))
                switched,win,loss,binary,semantic = nums[n]
                require(switched==binary+semantic and win-loss==int(cm.trace()-tally[s,j,k].trace()),
                        'Invalid count of changed decisions')
                events.append(dict(frame=j,scene=dev.scenes[j],step=k,arm=name,seed=s,visible=len(use),
                                   changed=switched,fixed=win,broken=loss,binary=binary,semantic=semantic))
        if j%32==0:
            print(j,stat['normal_shift']/stat['total'],stat['normal_pooled']/stat['total'],flush=True)
    with np.load(PARENT/'counts.npz',allow_pickle=False) as saved:
        refs = [list(saved['modes']).index('fitted'+str(s)) for s in t.SEEDS]
        parent = saved['cm'][refs,:len(order)].astype(np.int64)
        repeat = float(.5*np.abs(tally[:2]-parent).sum()/parent.sum())
        require(repeat<1.e-4,'Fixed source did not reproduce')
    args.out.mkdir(parents=True)
    rec = c.summarize(args.out,tally,dev,order,names)
    c.reference_support(args.out,names)
    report.write(args.out/'trace.csv',metrics)
    report.write(args.out/'changes.csv',events)
    for n,name in enumerate(names):
        scores = [ref.miou(x) for x in tally[n].sum(0)]
        np.testing.assert_allclose([scores[0],np.mean(scores[1:]),scores[4]],
                                   [rec[name][m] for m in ('now','future_mean','two_seconds')],atol=1.e-6)
        print(name,*[round(v,4) for v in (scores[0],np.mean(scores[1:]),scores[4])],flush=True)
    sources = [Path(m.__file__) for m in [src,v,c,t,tr,o,ref,t.kernel,t.fp]]+[Path(__file__),PARENT/'results.json']
    meta = dict(inputs={str(p):digest(p) for p in sources},smoke=args.smoke,repeat=repeat,
                torch_reference=dict(changes=int(independent[0]),sites=int(independent[1])),
                intervention='same paired model weights for all inputs, diagnostic only',metrics=rec,
                outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
