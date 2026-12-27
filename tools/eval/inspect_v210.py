"""Audit frozen transport by visible height, motion status and camera availability."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import transport_v210 as api
from tools.eval import evaluate_v210 as prior

fit,outer,m,tp,stats = prior.fit,prior.outer,prior.m,prior.tp,prior.stats
surface,flow = prior.surface,prior.flow
ARMS = ('frozen','cover','geometry','local','empty_source','restricted','skip_below','skip_low')
COUNTS = ('support','hit','corrected','damaged','car','surface','empty',
          'car_to_floor','floor_to_car','car_to_empty','empty_to_car','surface_to_empty',
          'empty_to_surface','changed')
KEY = ('scene','anchor','step')
EVENT = (*KEY,'track','kind','entered','vacated','target','columns')
MEASURE = ('entry','stale','floor','clear','joint')


def stream(d,model,held):
    """One spatial forward pass per time step and cache past predictions."""
    previous = last = None
    for j,i in enumerate(d.ids):
        s = d.pack['scenes'][i]
        if s not in held:
            continue
        if last!=s:
            previous,last = None,s
        s2e,K = d.pack['s2e'][i],d.pack['K'][i]
        pts = m.bench.make_frustum_ego(s2e,K,'cpu')
        with fit.sparse.capture(model) as evidence:
            raw = model.forward_frame(d.pack['feats'][i].float(),None,pts)[0][0].softmax(-1).half().contiguous()
        if len(evidence)!=1:
            raise ValueError('One current-frame activation required')
        now = tp.normalized(raw)
        current = api.encode(now,lambda xy:fit.sparse.camera_vectors(xy,*evidence[0],s2e,K))
        del evidence
        if j in d.anchors:
            if previous is None or previous[0]!=i-1:
                raise ValueError('Nonconsecutive scene history')
            gaps = [d.times[h]-d.times[h-1] for h in (i-1,i)]
            deltas = d.pack['prev2cur'][[i-1,i]].numpy()
            motion = m.fp.ego_motion.extrapolate(deltas,gaps,'acceleration')
            pose = m.fp.tr.fc.planar(deltas[-1])
            prev = previous[1]
            proposal = fit.prop.propose((current.part,current.peak),(prev.part,prev.peak),pose,gaps[-1])
            yield SimpleNamespace(i=i,scene=s,now=now,old=previous[2],motion=motion,proposal=proposal,
                                  current=current,previous=prev,pose=pose,dt=gaps[-1])
        previous = i,current,now


def limit(volume,packet,mode):
    """Remove the specified height set and propagate the new common capacity."""
    src,plus,minus = packet[:3]
    y = volume.reshape(-1,16,18)
    profile = y[src]
    if mode=='restricted':
        keep = flow.available(profile,True)
    else:
        z = torch.arange(16)[None]
        bottom = torch.where(profile.argmax(-1)==4,z,16).amin(1)
        keep = z>=(bottom[:,None]+int(mode=='skip_low'))
    index = torch.full((40000,),-1,dtype=torch.long)
    index[src] = torch.arange(len(src))
    room = tuple(y[d,:,17]+y[d,:,11:15].sum(-1) for d in (plus,minus))
    amount,it = flow.capacity(packet.amount*keep,room,(index[plus],index[minus]))
    return packet._replace(amount=amount,iterations=it)


def variants(volume,other,view,warp,k,standalone,geo):
    original = flow.plan(volume,view,k,True)
    result = {'frozen':flow.patch(volume,original,'forward')}
    moved = surface.candidates(volume,original,True)
    table = surface.ledger(volume,moved)
    seen = surface.observed(other,warp,table.ids)
    ref = surface.compose(table,'history_both',seen)
    if (not torch.equal(standalone.index,ref[0]) or not torch.equal(standalone.values,ref[1]) or
            standalone.info!=ref[2]):
        raise ValueError('Standalone movement disagrees with frozen v210')
    result.update(cover=standalone,geometry=geo,local=surface.compose(table,'both_surface'),
                  empty_source=surface.compose(table,'target_surface'))
    for name in ARMS[5:]:
        trimmed = surface.ledger(volume,limit(volume,moved,name))
        result[name] = surface.compose(trimmed,'history_both',seen)
    return result


def schedule(obs):
    t = obs.pose
    views = flow.matched(obs.now,obs.old,obs.proposal,t,obs.dt)
    maps = surface.context_maps(t)
    full = api.forecast(obs.now,obs.old,t,obs.dt,current=obs.current,previous=obs.previous)
    geom = api.forecast(obs.now,obs.old,t,obs.dt)
    for k in (1,2):
        a = variants(obs.now,obs.old,views[0],maps[0],k,full[k][0],geom[k][0])
        b = variants(obs.old,obs.now,views[1],maps[1],k,full[k][1],geom[k][1]) if k==1 else {}
        yield k,{name:(a[name],b.get(name)) for name in ARMS}


def strata(truth,positions,areas,events):
    """Disjoint full grid strata, plus independent overlapping instance subsets."""
    q,z = positions//16,positions%16
    car,ground = truth==4,surface.ground_type(truth)
    base = np.full(40000,16,dtype=np.uint8)
    np.minimum.at(base,q[car],z[car])
    low = car&(z==base[q])
    below = ground&(base[q]<16)&(z+1==base[q])
    seen = np.zeros(40000,bool)
    seen[q[below]] = True
    masks = dict(car_low_known=low&seen[q],car_low_other=low&~seen[q],car_higher=car&~low,
                 ground_below=below,ground_other=ground&~below,air=truth==17,
                 other=~car&~ground&(truth!=17))
    if not np.all(np.stack(list(masks.values())).sum(0)==1):
        raise ValueError('Invalid height partition')
    for name in ('entered','vacated','parked','stopped','departed_floor','retained_floor',
                 'parked_floor','stopped_floor','parked_low','stopped_low','entered_low'):
        masks[name] = np.zeros(len(truth),bool)
    members = {}
    for token,cls,status,pos,neg in areas:
        if cls!=4:
            continue
        if status=='moving':
            masks['entered'][pos] = True
            masks['vacated'][neg] = True
        else:
            masks[status][pos] = True
        members[token] = (status,pos,neg)
    for name in ('parked','stopped','entered'):
        masks[name+'_low'] = masks[name]&low
    departed = {}
    for key,(floor,body) in events:
        if key[-3]!='source':
            continue
        token,kind = key[4],key[-2]
        p,r = np.searchsorted(positions,floor),np.searchsorted(positions,body)
        if not np.array_equal(positions[p],floor) or not np.array_equal(positions[r],body):
            raise ValueError('Missing referenced column')
        masks[kind+'_floor'][p] = True
        if kind=='departed':
            if token in departed or not np.all(truth[r]==17) or not ground[p].all():
                raise ValueError('Ambiguous or inconsistent departure')
            departed[token] = p,r
    return masks,members,departed


def effects(truth,pred,masks):
    """All comparisons use v202 at the identical positions."""
    before = pred[0]
    car,ground,empty = pred==4,surface.ground_type(pred),pred==17
    hit = pred==truth
    changed = pred!=before
    common = changed.any(0)
    # Unchanged sites still contribute support, count, and class prevalence.
    masks = {n:q for n,q in masks.items() if q.any()}
    counters = {}
    for name,mask in masks.items():
        base = np.array([int(mask.sum()),int((hit[0]&mask).sum()),0,0,
                         int((car[0]&mask).sum()),int((ground[0]&mask).sum()),
                         int((empty[0]&mask).sum()),0,0,0,0,0,0,0])
        counters[name] = np.repeat(base[None,:],len(ARMS),0)
    hit,car,ground,empty,changed = (x[:,common] for x in (hit,car,ground,empty,changed))
    shifts = (np.zeros_like(hit),hit,hit&~hit[0],~hit&hit[0],car,ground,empty,
              car[0]&ground,ground[0]&car,car[0]&empty,empty[0]&car,ground[0]&empty,
              empty[0]&ground,changed)
    stacked = np.stack(shifts,1)
    for name,mask in masks.items():
        x = stacked[:,:,mask[common]].sum(2)
        counters[name] += x-x[:1]
    return counters


def instances(key,truth,pred,members,departed):
    for token,(kind,pos,neg) in members.items():
        moved = bool(len(neg))
        p,b = departed.get(token,(np.empty(0,dtype=int),np.empty(0,dtype=int)))
        entry = (pred[:,pos]==4).sum(1)
        stale = (pred[:,neg]!=17).sum(1)
        floor,clear = pred[:,p]==truth[p],pred[:,b]==17
        values = np.stack([entry,stale,floor.sum(1),clear.sum(1),(floor&clear).sum(1)],1)
        yield (*key,token,kind,len(pos) if moved else 0,len(neg),0 if moved else len(pos),len(p),*values.ravel())


def original(path):
    prior.old.verified(path)
    result = {}
    for row in stats.read(path/'counts.csv.gz'):
        if row['method'] in ('frozen','cover'):
            key = (*prior.old.frame(row),row['method'])
            result[key] = np.array([int(row[f]) for f in stats.CM]).reshape(18,18)
    return result


@torch.no_grad()
def run(d,root,source,groups,x,fold,seed):
    out = root/'audit'/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    model,head,training,held,anchors,inputs = fit.restore(d,seed,fold)
    scope = fit.with_targets(d,held)
    ref = root/'held'/f'{fold}_{seed}'
    reference = original(ref)
    jobs = prior.scheduled(scope,held,groups,x)
    for p in (Path(__file__),Path(surface.__file__),Path(flow.__file__),Path(outer.__file__),
              Path(prior.__file__),Path(api.__file__),Path(api.shape.__file__),
              source/'v190'/'train'/'run.json',ref/'run.json'):
        inputs[str(p)] = stats.digest(p)
    seen,hist,tracks = [],[],[]
    totals = defaultdict(lambda:np.zeros((len(ARMS),len(COUNTS)),dtype=np.int64))
    for obs in stream(d,model,held):
        if obs.i in anchors or obs.scene not in held:
            raise ValueError('Fold leakage')
        seen.append(obs.i)
        for k,plans in schedule(obs):
            # The full action in both worlds is fixed before selecting scoring sites.
            key = (obs.scene,obs.i,k)
            table = m.fp.indices(obs.motion,k,200,200,'cpu')
            truth,positions,areas = fit.targets(scope,obs.i,k)
            scores = torch.cat([outer.query(obs,head,table,k,q,plans) for q in positions.split(16384)],1)[1:].numpy()
            for name,cm in zip(ARMS,tp.confusion(truth,scores)):
                if name in ('frozen','cover') and not np.array_equal(cm,reference.pop((*key,name))):
                    raise ValueError('Original confusion changed')
                a,b = plans[name]
                hist.append((*key,name,a[2]['debit'],b[2]['debit'] if b is not None else 0.,*cm.ravel()))
            masks,members,departed = strata(truth,positions.numpy(),areas,jobs.pop((obs.i,k),()))
            for layer,counts in effects(truth,scores,masks).items():
                totals[obs.scene,k,layer] += counts
            tracks.extend(instances(key,truth,scores,members,departed))
    if reference or jobs or len(hist)!=len(seen)*2*len(ARMS):
        raise ValueError('Incomplete held-out replay')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',(*KEY,'method','a','b',*stats.CM),hist)
    stats.write(out/'tracks.csv.gz',(*EVENT,*(a+'_'+b for a in ARMS for b in MEASURE)),tracks)
    rows = ((*key,n,*x) for key,items in sorted(totals.items()) for n,x in zip(ARMS,items))
    stats.write(out/'layers.csv.gz',('scene','step','layer','method',*COUNTS),rows)
    meta = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
            seed=seed,fold=fold,training=training,held=held,anchors=seen,matched_confusions=4*len(seen),
            matched_patches=3*len(seen),tracks=len(tracks),
            seconds=monotonic()-tic,threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('verified',fold,seed,len(seen),len(tracks),round(meta['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v210'))
    cli.add_argument('--source',type=Path,default=Path('experiment_reports'))
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v190_sites'))
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    d = fit.inputs()
    groups,x = prior.ground.sites(opt.source/'v190',opt.cache,'train')
    for seed in opt.seeds:
        for fold in opt.folds:
            run(d,opt.root,opt.source,groups,x,fold,seed)
