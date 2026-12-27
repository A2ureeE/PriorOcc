"""Unchanged v211 observer and v210 motion, with separate retrospective pose audits."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v220 as camera
from tools.eval import evaluate_v216 as prior

ref,stats,fp = camera.ref,camera.stats,camera.fp
api,study = prior.api,prior.study
CAUSAL = (*prior.ARMS,'static','no_history','motion_only')
RETRO = ('pose_still','pose_geometry','pose_no_history','pose_motion_only')
ARMS = (*CAUSAL,*RETRO)
DIST = ('support','base_hit','geometry_hit','positive','negative','both','untouched',
        'missed_untouched','missed_credit','missed_debit','missed_both','claim_restored',
        'claim_lost','claim_untouched','claim_credit','claim_debit','claim_both')
PROBE = ('entered','entered_low','vacated','parked','stopped','departed_floor','retained_floor',
         'parked_floor','stopped_floor','ground_below','car_higher')
SOURCE = camera.SOURCE


def observed_table(odom,k,poses,i):
    """Audit only. Replace forecast ego motion, never relative object velocity."""
    desired = fp.tr.fc.planar(np.linalg.inv(poses[i+k])@poses[i])
    step,forecast = ref.ego_motion.unpack(odom)
    step = fp.tr.fc.planar(step)
    delta = np.linalg.inv(desired)@(forecast[k] if forecast is not None else np.linalg.matrix_power(step,k))
    ids = np.arange(40000,dtype=np.int32).reshape(200,200)
    maps = [fp.tr.fc.warp(ids,t,fill=-1) for t in (desired,desired@step,step)]
    table = torch.from_numpy(np.stack(maps,-1).reshape(-1,3))
    return table,float(np.linalg.norm(delta[:2,2])),float(np.degrees(np.arctan2(delta[1,0],delta[0,0])))


def fresh(x):
    a,b,c,d = x
    return a,torch.zeros_like(b),c,torch.zeros_like(d)


def edited(x,index,changes):
    i,j,z = index
    a,b = changes
    left = a.index[i]
    right = b.index[j] if b is not None else torch.full_like(j,-1)
    live = ((left>=0)|(right>=0)).nonzero().flatten()
    new = [v[live] for v in x]
    for slot,q,edit in ((0,left,a),(1,right,b)):
        if edit is None:
            continue
        chosen = q[live]
        keep = chosen>=0
        new[slot][keep] = edit.values[chosen[keep],z[live[keep]]]
    return live,new


def classify(heads,now,old,table,k,selected,actions):
    """Trace actual signed changes in the two world routes at each scored site."""
    logits = []
    signed = []
    for ids in selected.split(32768):
        votes,index = camera.gather(now,old,table,ids)
        baseline = torch.stack([camera.direct(h,*votes,k) for h in heads])
        solo = fresh(votes)
        single = torch.stack([camera.direct(h,*solo,k) for h in heads])
        results = {'still':baseline,'no_history':single,'motion_only':single}
        trace = np.zeros(len(ids),np.int8)
        for name,changes in actions.items():
            live,new = edited(votes,index,changes)
            labels = baseline.clone()
            if len(live):
                labels[:,live] = torch.stack([camera.direct(h,*new,k) for h in heads])
                if name=='geometry':
                    diff = torch.stack([new[q][:,4]-votes[q][live,4] for q in (0,1)])
                    trace[live.numpy()] = ((diff>0).any(0).byte()+2*(diff<0).any(0).byte()).numpy()
                    moved = single.clone()
                    zero = fresh(new)
                    moved[:,live] = torch.stack([camera.direct(h,*zero,k) for h in heads])
                    results['motion_only'] = moved
            results[name] = labels
        results.setdefault('geometry',baseline)
        signed.append(trace)
        logits.append({name:x.byte().numpy() for name,x in results.items()})
    return {name:np.concatenate([p[name] for p in logits],1) for name in logits[0]},np.concatenate(signed)


def evaluate(heads,now,old,odom,k,selected,actions,static):
    """Causal path. Selected indices are an independent observation mask."""
    table = fp.indices(odom,k,200,200,'cpu')
    pred,trace = classify(heads,now,old,table,k,selected,actions)
    for name in prior.ARMS:
        pred.setdefault(name,pred['still'])
    pred['static'] = np.broadcast_to(static[k].ravel()[selected.numpy()],pred['still'].shape)
    if k==2 and not np.array_equal(pred['current_world'],pred['geometry']):
        raise ValueError('Prior action must expire after 0.5 s')
    return pred,trace,table


def diagnostics(heads,now,old,odom,k,selected,actions,poses,i,table,base,trace):
    if k==0:
        return {'pose_'+name:base[name] for name in ('still','geometry','no_history','motion_only')},trace,(0,0.,0.)
    other,metres,yaw = observed_table(odom,k,poses,i)
    changed = int((other[:,:2]!=table[:,:2]).any(1).sum())
    if not torch.equal(other[:,2],table[:,2]):
        raise ValueError('Changed measured prior step')
    only = {'geometry':actions['geometry']} if actions else {}
    pred,trace = classify(heads,now,old,other,k,selected,only)
    return {'pose_'+name:x for name,x in pred.items()},trace,(changed,metres,yaw)


def layers(truth,pred,masks):
    if len(ARMS)!=2*len(prior.ARMS)-1:
        raise ValueError('Unexpected protocol')
    first = prior.layer_scores(truth,pred[:8],masks)
    rest = prior.layer_scores(truth,pred[[0,*range(8,15)]],masks)
    return {name:np.vstack((a,rest[name][1:])) for name,a in first.items()}


def reach(truth,before,after,trace,masks):
    """Disjoint categories of realized credit/debit, not inferred displacements."""
    hit,was = after==truth,before==truth
    for name in PROBE:
        live = masks[name]
        if not live.any():
            continue
        right,left,basis = hit[live],was[live],trace[live]
        types = [basis==j for j in range(4)]
        errors = [int((~right&q).sum()) for q in types]
        claims = [int(((after[live]==4)&q).sum()) for q in types]
        yield name,np.asarray((len(right),left.sum(),right.sum(),*(int(q.sum()) for q in (*types[1:],types[0])),
                               *errors,(~left&right).sum(),(left&~right).sum(),*claims),dtype=np.int64)


def observe(scope,heads,key,j,pair,odom,actions,static,jobs,storage,parity,levels,detail,counts,controls):
    scene,i,k = key
    if k:
        truth,selected,areas = study.fit.targets(scope,i,k)
    else:
        visible = scope.strata.masks[i].flatten()
        grid = scope.strata.labels[i].flatten()
        selected = (visible&(grid<18)).nonzero().flatten()
        truth,areas = grid[selected].numpy(),[]
    ix = selected.numpy()
    pred,trace,table = evaluate(heads,*pair,odom,k,selected,actions,static)
    retro,observed,errors = diagnostics(heads,*pair,odom,k,selected,actions,scope.strata.pose,i,table,pred,trace)
    if set(pred)!=set(CAUSAL) or set(retro)!=set(RETRO):
        raise ValueError('Incomplete readout')
    pred.update(retro)
    events = jobs.pop((i,k),())
    masks,_,departed = study.strata(truth,ix,areas,events)
    for seed in camera.SEEDS:
        frame = np.stack([pred[name][seed] for name in ARMS])
        alias = {'still':'fitted'+str(seed),'static':'static','no_history':'no_image_history'+str(seed)}
        for row,(name,x) in enumerate(zip(ARMS,frame)):
            cm = camera.camera.counts(truth,x)
            counts[seed,row,j,k] = cm
            if name in alias and (seed==0 or name!='static'):
                refname = alias[name]
                desired = controls[refname][j,k]
                if not np.array_equal(desired.sum(1),cm.sum(1)):
                    raise ValueError('GPU truth counts or token mismatch')
                parity.append((*key,refname,len(ix),int(abs(cm-desired).sum()//2)))
        for layer,totals in layers(truth,frame,masks).items():
            levels[seed,scene,k,layer] += totals
        for name,row in prior.scores(key,truth,frame,areas,events,departed,ix):
            storage[seed][name].append(row)
        if actions:
            for prefix,direction in (('',trace),('pose_',observed)):
                for mask,x in reach(truth,pred[prefix+'still'][seed],pred[prefix+'geometry'][seed],direction,masks):
                    detail[seed,scene,k,prefix+'geometry',mask] += x
    return errors


@torch.inference_mode()
def run(root,source):
    out = root/'stream'
    if out.exists():
        raise FileExistsError(out)
    start = monotonic()
    model,heads,pack,data,controls = camera.load(source)
    pilot = root/'probe'
    tested = json.loads((pilot/'run.json').read_text())
    if (tested['threads']!=1 or stats.digest(pilot/'parity.csv')!=tested['table'] or
        any(stats.digest(Path(p))!=h for p,h in tested['inputs'].items())):
        raise ValueError('Changed CPU reference check')
    groups,sites = prior.prior.ground.sites(Path('experiment_reports/v190'),Path('work_dirs/v190_sites'),'dev')
    scope,jobs,files = prior.score_support(pack,data,groups,sites)
    modules = (__file__,camera.__file__,prior.__file__,api.__file__,api.shape.__file__,study.__file__,
               prior.flow.__file__,prior.surface.__file__,prior.prior.ground.__file__,prior.boxes.__file__,
               study.fit.__file__,study.fit.audit.__file__,prior.memory.__file__,fp.tr.fc.__file__)
    inputs = {str(q):stats.digest(Path(q)) for q in (*modules,*files.values(),pilot/'run.json',
              Path('experiment_reports/v190/dev/run.json'),camera.REFERENCE/'results.json',source)}
    counts = np.zeros((2,len(ARMS),162,5,18,18),np.int32)
    storage = [defaultdict(list) for _ in heads]
    parity,timing,odometry = [],[],[]
    levels = defaultdict(lambda:np.zeros((len(ARMS),len(study.COUNTS)),np.int64))
    detail = defaultdict(lambda:np.zeros(len(DIST),np.int64))
    state,last = None,None
    for j,i in enumerate(data.ids):
        scene = data.scenes[j]
        if scene!=last:
            state,last = None,scene
        clock = monotonic()
        raw,current,now,odom = camera.infer(model,data,j)
        first = monotonic()
        code = api.encode(now)
        second = monotonic()
        static = ref.static_labels(raw,odom)
        del raw,current
        old = state[0] if state is not None else None
        active = j in data.anchors
        plans = {}
        if active:
            if state is None or state[2]!=i-1:
                raise ValueError('Missing anonymous visual history')
            pose = fp.tr.fc.planar(data.geometry['prev2cur'][j,-1])
            dt = float(data.geometry['gaps'][j,-1])
            tick = monotonic()
            plans,linked,n = prior.plan(now,old,pose,dt,code,state[1])
            done = monotonic()
            costs = tuple(1000*x for x in (first-clock,second-first,linked-tick,done-linked))
            size = code.part.count,n,state[1].part.count
            for k,q in plans.items():
                amount = tuple(0. if p is None else p.info['debit'] for name in prior.ARMS[1:] for p in q[name])
                timing.append((scene,i,k,*costs,*size,*amount))
        for k in range(5 if active else 1):
            err = observe(scope,heads,(scene,i,k),j,(now,old),odom,plans.get(k,{}),static,jobs,storage,
                          parity,levels,detail,counts,controls)
            if k:
                odometry.append((scene,i,k,*err))
        state = now,code,i
        del plans,old,static
        if j<3 or (j+1)%12==0:
            prior.memory.release_memory()
            print('M1',j+1,scene,round(monotonic()-start,1),round(prior.memory.memory_mib(),1),flush=True)
    if (jobs or len(parity)!=714*5 or len(timing)!=276 or len(odometry)!=552 or
        Counter(r[2] for r in parity if r[3]=='static')!=stats.COVERAGE):
        raise ValueError('Incomplete forecast stream')
    witness = {(int(r['anchor']),int(r['step']),r['method']):int(r['cuda_count_distance'])
               for r in stats.read(pilot/'parity.csv')}
    if len(witness)!=35 or any(witness.get((i,k,name),err)!=err for s,i,k,name,n,err in parity):
        raise ValueError('CPU probe did not reproduce')
    out.mkdir(parents=True)
    np.savez_compressed(out/'counts.npz',cm=counts,indices=data.ids,anchor=[j in data.anchors for j in range(162)],
                        scenes=data.scenes,tokens=data.geometry['tokens'],methods=ARMS)
    stats.write(out/'parity.csv.gz',(*prior.KEY,'method','visible','cuda_count_distance'),parity)
    stats.write(out/'odometry.csv.gz',(*prior.KEY,'changed_columns','translation_m','yaw_deg'),odometry)
    stats.write(out/'timing.csv.gz',(*prior.KEY,*prior.CLOCK,*prior.ACTIONS),timing)
    for seed,r in enumerate(storage):
        stats.write(out/f'tracks_{seed}.csv.gz',(*prior.EVENT,*(a+'_'+b for a in ARMS for b in prior.MEASURE)),r['tracks'])
        stats.write(out/f'ground_{seed}.csv.gz',(*prior.GROUND,*(a+'_'+b for a in ARMS for b in ('hit','body','joint'))),
                    r['ground'])
    rows = ((*key,name,*x) for key,terms in sorted(levels.items()) for name,x in zip(ARMS,terms))
    stats.write(out/'layers.csv.gz',('seed','scene','step','layer','method',*study.COUNTS),rows)
    stats.write(out/'reach.csv.gz',('seed','scene','step','method','layer',*DIST),
                ((*key,*v) for key,v in sorted(detail.items())))
    info = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
                windows=len(data.ids),anchors=len(data.anchors),controls=len(parity),methods=ARMS,
                labels=len(storage[0]['tracks']),surfaces=len(storage[0]['ground']),threads=torch.get_num_threads(),
                seconds=monotonic()-start,peak_mib=prior.memory.memory_mib())
    (out/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('verified',len(parity),info['labels'],info['surfaces'],round(info['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v220'))
    cli.add_argument('--source',type=Path,default=SOURCE)
    opt = cli.parse_args()
    camera.camera.initialize()
    run(opt.root,opt.source)
