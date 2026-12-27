"""Matched out-of-fold replay of local surface competition and car motion."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import surface_v210 as surface
from tools.eval import score_v190 as ground
from tools.eval import report_v202 as old

outer = surface.earlier
flow,fit,m,tp,stats = outer.flow,outer.fit,outer.m,outer.tp,outer.stats
ARMS = ('still','short',*surface.SERIES)
TRACK = outer.TRACK
GROUND = ('group','scene','anchor','step','track','origin','kind','columns')
FLOOR = ('hit','body','joint','floor_car','floor_empty','body_car','body_ground',
         'corrected','damaged','new_joint','lost_joint')
CHANGES = ('changed','corrected','damaged','new_air_error','lost_car','new_car',
           'lost_ground','new_ground','lost_ped','new_ped')
FRAME = ('scene','anchor','step')


def original(folder):
    old.verified(folder)
    known = {}
    for row in stats.read(folder/'counts.csv.gz'):
        s,i,h = old.frame(row)
        names = {'still':'still','short':'short','joint' if h==1 else 'whole':'frozen'}
        if row['method'] in names:
            key = i,h,names[row['method']]
            if key in known:
                raise ValueError('Repeated control')
            known[key] = np.array([int(row[f]) for f in stats.CM]).reshape(18,18)
    traces = {}
    for row in stats.read(folder/'tracks.csv.gz'):
        key = int(row['anchor']),int(row['step']),row['track']
        if key in traces:
            raise ValueError('Repeated track')
        traces[key] = row
    return known,traces


def scheduled(d,held,groups,x):
    relevant = [r for r in groups if r['scene'] in held and r['step']<=2 and r['supported_ground']]
    witnesses = ground.body_indices(relevant,x,d.strata)
    jobs = defaultdict(list)
    for j,r in enumerate(groups):
        if r['scene'] not in held or r['step']>2 or not r['supported_ground']:
            continue
        sub = ground.selection(r)
        q = np.flatnonzero(x['visible'][sub]&x['support'][sub])+sub.start
        sites = x['ground'][q],witnesses[q]
        if len(q)!=r['supported_ground'] or min(sites[1])<0:
            raise ValueError('Missing surface or body')
        tasks = [(r['start'],r['step'],'source')]
        if r['common_target']:
            tasks.extend((r['target_frame']-k,k,'same_target') for k in (1,2))
        for i,k,origin in tasks:
            if i+k!=r['target_frame'] or d.pack['scenes'][i]!=r['scene']:
                raise ValueError('Wrong forecast time')
            key = (j,r['scene'],i,k,r['track'],origin,r['kind'],len(q))
            jobs[i,k].append((key,sites))
    return jobs


def surface_score(jobs,positions,truth,prediction):
    for key,(floor,body) in jobs:
        p,q = np.searchsorted(positions,floor),np.searchsorted(positions,body)
        if (not np.array_equal(positions[p],floor) or not np.array_equal(positions[q],body) or
            not surface.ground_type(truth[p]).all() or
            np.any(truth[q]!=(17 if key[-2]=='departed' else 4))):
            raise ValueError('Unmatched visible ground event')
        hit,clear = prediction[:,p]==truth[p],prediction[:,q]==truth[q]
        joint = hit&clear
        base = ARMS.index('frozen')
        metrics = [hit,clear,joint,prediction[:,p]==4,prediction[:,p]==17,prediction[:,q]==4,
                    surface.ground_type(prediction[:,q]),hit&~hit[base],~hit&hit[base],
                    joint&~joint[base],~joint&joint[base]]
        counts = np.stack([v.sum(1) for v in metrics],1)
        for arm,values in zip(ARMS,counts):
            yield (*key,arm,*values)


def effects(truth,prediction):
    ref = prediction[ARMS.index('frozen')]
    for name,x in zip(ARMS,prediction):
        change = x!=ref
        hit = change&(x==truth)
        miss = change&(ref==truth)
        floor = surface.ground_type(truth)
        flags = (change,hit,miss,miss&(truth==17),miss&(truth==4),hit&(truth==4),
                 miss&floor,hit&floor,miss&(truth==7),hit&(truth==7))
        yield name,tuple(int(v.sum()) for v in flags)


def plans(obs,views,maps,k):
    short = fit.transfer.plan(obs.now,obs.proposal,k)
    base = fit.transfer.patch(obs.now,short,obs.proposal.permit,'forward')
    a = surface.actions(obs.now,obs.old,views[0],maps[0],k)
    b = surface.actions(obs.old,obs.now,views[1],maps[1],k) if k==1 else {}
    patches = {'short':(base,None)}
    patches.update({name:(a[name],b.get(name)) for name in surface.SERIES})
    if tuple(patches)!=ARMS[1:]:
        raise ValueError('Candidate order')
    return patches


def record(obs,d,k,views,maps,head,reference,jobs,hist,tracks,changes,events):
    key = (obs.scene,obs.i,k)
    table = m.fp.indices(obs.motion,k,200,200,'cpu')
    actions = plans(obs,views,maps,k)
    # No selected site, target class, mask or truth pose is seen above.
    truth,selected,areas = fit.targets(d,obs.i,k)
    scores = torch.cat([outer.query(obs,head,table,k,q,actions) for q in selected.split(16384)],1).numpy()
    for name,cm in zip(ARMS,tp.confusion(truth,scores)):
        if name in ('short','still','frozen') and not np.array_equal(cm,reference[0].pop((obs.i,k,name))):
            raise ValueError('Original v202 output changed')
        hist.append((*key,name,*cm.ravel()))
    for token,c,status,pos,neg in areas:
        row = reference[1].pop((obs.i,k,token))
        ident = (*key,token,c,status,0 if len(neg) else len(pos),len(pos) if len(neg) else 0,len(neg))
        hit = (scores[:,pos]==c).sum(1)
        stale = (scores[:,neg]!=17).sum(1)
        if any(str(v)!=row[f] for f,v in zip(TRACK,ident)):
            raise ValueError('Original v202 trajectory changed')
        for j,name in enumerate(('still','short','joint' if k==1 else 'whole')):
            if hit[j]!=int(row[name+'_hit']) or stale[j]!=int(row[name+'_stale']):
                raise ValueError('Original movement prediction changed')
        tracks.append((*ident,*np.column_stack([hit,stale]).ravel()))
    for name,counts in effects(truth,scores):
        p,q = actions.get(name,(None,None))
        budget = [v[2]['debit'] if v is not None else 0. for v in (p,q)]
        changes.append((*key,name,*budget,*counts))
    events.extend(surface_score(jobs.pop((obs.i,k),()),selected.numpy(),truth,scores))


@torch.no_grad()
def run(d,root,source,groups,x,fold,seed):
    out = root/f'{fold}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    model,head,training,held,anchors,inputs = fit.restore(d,seed,fold)
    scope = fit.with_targets(d,held)
    ref = source/'v202'/'held'/f'{fold}_{seed}'
    reference = original(ref)
    jobs = scheduled(scope,held,groups,x)
    for p in (Path(__file__),Path(surface.__file__),Path(flow.__file__),Path(outer.__file__),
              Path(old.__file__),Path(ground.__file__),source/'v190'/'train'/'run.json',ref/'run.json'):
        inputs[str(p)] = stats.digest(p)
    seen,hist,tracks,changes,events = [],[],[],[],[]
    for obs in fit.stream(d,model,held):
        if obs.i in anchors or obs.scene not in held:
            raise ValueError('Fold leakage')
        seen.append(obs.i)
        pose = m.fp.tr.fc.planar(d.pack['prev2cur'][obs.i].numpy())
        dt = d.times[obs.i]-d.times[obs.i-1]
        views = flow.matched(obs.now,obs.old,obs.proposal,pose,dt)
        maps = surface.context_maps(pose)
        for k in (1,2):
            record(obs,scope,k,views,maps,head,reference,jobs,hist,tracks,changes,events)
    if reference[0] or reference[1] or jobs or len(hist)!=len(seen)*2*len(ARMS):
        raise ValueError('Incomplete held-out replay')
    out.mkdir(parents=True)
    stats.write(out/'counts.csv.gz',(*FRAME,'method',*stats.CM),hist)
    stats.write(out/'tracks.csv.gz',(*TRACK,*(a+'_'+b for a in ARMS for b in ('hit','stale'))),tracks)
    stats.write(out/'changes.csv.gz',(*FRAME,'method','a_debit','b_debit',*CHANGES),changes)
    stats.write(out/'ground.csv.gz',(*GROUND,'method',*FLOOR),events)
    meta = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
            seed=seed,fold=fold,training=training,held=held,anchors=seen,matched_confusions=6*len(seen),
            matched_tracks=len(tracks),ground_events=len(events)//len(ARMS),
            seconds=monotonic()-tic,threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('verified',fold,seed,len(seen),len(tracks),len(events)//len(ARMS),round(meta['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v210/held'))
    cli.add_argument('--source',type=Path,default=Path('experiment_reports'))
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v190_sites'))
    cli.add_argument('--folds',nargs='+',choices=tuple(m.FOLDS),default=list(m.FOLDS))
    cli.add_argument('--seeds',nargs='+',type=int,choices=(0,1),default=(0,1))
    opt = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    d = fit.inputs()
    groups,x = ground.sites(opt.source/'v190',opt.cache,'train')
    for seed in opt.seeds:
        for fold in opt.folds:
            run(d,opt.out,opt.source,groups,x,fold,seed)
