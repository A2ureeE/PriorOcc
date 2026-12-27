"""Where can the four causal paths find the same car or pedestrian?

Privileged coverage study on six training scenes. Ground-truth membership
selects the source voxels. Only the v130 replay velocities are predicted,
and only the two controls with "future" in the name use future poses.
This is a geometric diagnostic, never an occupancy model or a test score.
"""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import motion_outer_v130 as legacy
from tools.eval import pair_targets_v165 as labels
from tools.eval import replay_v169 as replay
from tools.eval import summarize_v169 as stats

TRAIN = tuple(sorted(legacy.SCENES))
MOTION = ('history','reverse','grid169','v130_0','v130_1','rev130_0','rev130_1','future','future_ego')
MODES = ('world','four',*(m+s for m in MOTION for s in ('','_replace','_union')))
REGIONS = ('entered','vacated','target','all_vacated')
IDENTITY = ('scene','anchor','step','track','cls','status','static','previous_box',
            'previous_visible','current_visible','v130_available','paired')
EMPTY = np.empty(0,np.int64)


def shifted(ids,metres):
    """Transport source voxels in XY before world warping, preserving height."""
    if not np.isfinite(metres).all():
        raise ValueError('Nonfinite displacement')
    xy = np.column_stack((ids//3200,ids//16%200))
    dst = xy+np.rint(np.asarray(metres)/.4).astype(np.int64)
    valid = ((dst>=0)&(dst<200)).all(axis=1)
    return ((dst[:,0]*200+dst[:,1])*16+ids%16)[valid]


def expanded(src,velocity):
    """v130 saved one estimate per lexicographically ordered occupied column."""
    columns,index = np.unique(src//16,return_inverse=True)
    if velocity.shape!=(len(columns),2) or not np.isfinite(velocity).all():
        raise ValueError('Inconsistent v130 site order or count')
    return velocity[index]


def paths(q,src,old,table,true_a,motion):
    a,b = (table[q//16,:2].astype(np.int64)*16+(q%16)[:,None]).T
    world = np.isin(a,src)
    remain = np.isin(b,old)|np.isin(q,src)|np.isin(q,old)
    result = dict(world=world,four=world|remain)
    for mode,disp in motion.items():
        sample = true_a[q//16].astype(np.int64)*16+q%16 if mode=='future_ego' else a
        hit = np.isin(sample,shifted(src,disp))
        result[mode] = hit
        result[mode+'_replace'] = hit|remain
        result[mode+'_union'] = hit|result['four']
    return result


def read_velocity(d,inputs):
    estimates = {}
    expected = {(r['frame'],r['track_id']):r['pillars'] for r in d.meta}
    for seed,fold in product((0,1),legacy.FOLDS):
        path = Path('experiment_reports')/f'v130_spatial_{fold}_{seed}'
        src,config = path/'velocity.npz',path/'protocol.json'
        meta = json.loads(config.read_text())
        inputs[str(src)] = stats.digest(src)
        inputs[str(config)] = stats.digest(config)
        test = set(legacy.FOLDS[fold])
        if (meta['seed']!=seed or meta['fold']!=fold or set(meta['test_scenes'])!=test
            or set(meta['train_scenes'])!=set(TRAIN)-test or meta['epochs']!=6
            or meta['student']!='Real_v109_both' or meta['motion_epochs']!=20):
            raise ValueError('Unexpected v130 fold')
        with np.load(src,allow_pickle=False) as z:
            pred = z['xy_mps']
            start = 0
            for i,name,n in zip(z['frame'],z['track'],z['count']):
                key = seed,int(i),str(name)
                if key in estimates or d.pack['scenes'][i] not in test or expected[key[1:]]!=int(n):
                    raise ValueError('Duplicate or misaligned velocity source')
                estimates[key] = pred[start:start+n]
                start += n
            if start!=len(pred):
                raise ValueError('Unexpected v130 velocity shape')
    if len(estimates)!=2*len(expected):
        raise ValueError('Incomplete velocity archive')
    return estimates


def displacement(d,velocities,candidates,i,t,track,src):
    box = d.strata.box
    hist = track in box[i-1] and track in box[i]
    last = (legacy.displacement(d.strata,i,track,i-1,i)/(d.times[i]-d.times[i-1])
            if hist else np.zeros(2))
    quant = candidates[np.linalg.norm(candidates-last,axis=1).argmin()]
    dt = .5*(t-i)
    future = legacy.displacement(d.strata,i,track,i,t) if track in box[i] else np.zeros(2)
    result = dict(history=last*dt,reverse=-last*dt,grid169=quant*dt)
    available = (0,i,track) in velocities
    for seed in (0,1):
        v = (expanded(src,velocities[seed,i,track])*dt if available else np.zeros(2))
        result[f'v130_{seed}'] = v
        result[f'rev130_{seed}'] = -v
    result.update(future=future,future_ego=future)
    return result,available


def observations(d,velocities,candidates,i,k,table):
    t = i+k
    e = d.strata
    true_step = np.linalg.inv(e.pose[t])@e.pose[i]
    real = legacy.fp.tr.fc.warp(np.arange(40000).reshape(200,200),
                                legacy.fp.tr.fc.planar(true_step),fill=-1).ravel()
    both = {g.track:g for g in labels.groups(e,i,t)}
    by = defaultdict(dict)
    for token,c,status,kind,ids in e.subsets(i,t):
        by[token,c,status][kind] = ids
    for (token,c,status),r in sorted(by.items()):
        old = e.tracks(i-1).get(token,(EMPTY,))[0]
        src = e.tracks(i).get(token,(EMPTY,))[0]
        static = 'target' in r and replay.stationary(e.box[i].get(token),e.box[t][token],len(src)>0)
        if not (static or 'entered' in r or 'vacated' in r):
            continue
        mov,has_velocity = displacement(d,velocities,candidates,i,t,token,src)
        q = [r.get('entered',EMPTY),both[token].vacated if token in both else EMPTY,
             r.get('target',EMPTY) if static else EMPTY,r.get('vacated',EMPTY)]
        sizes = np.array([len(x) for x in q])
        out = paths(np.concatenate(q),src,old,table,real,mov)
        table_counts = np.column_stack([out[m] for m in MODES])
        row = dict(scene=d.pack['scenes'][i],anchor=i,step=k,track=token,cls=c,status=status,
                   static=int(static),previous_box=int(token in e.box[i-1]),
                   previous_visible=int(bool(len(old))),current_visible=int(bool(len(src))),
                   v130_available=int(has_velocity),paired=int(token in both))
        pieces = np.split(table_counts,np.cumsum(sizes)[:-1])
        for name,n,hit in zip(REGIONS,sizes,pieces):
            row[name] = int(n)
            row[name+'_hits'] = hit.sum(0)
        yield row


def validate(rows,support):
    for ref in stats.read(support):
        k,c = int(ref['step']),int(ref['cls'])
        block = [r for r in rows if (r['step'],r['cls'])==(k,c)]
        both = [r for r in block if r['paired']]
        found = dict(pairs=len(both),positive=sum(r['entered'] for r in both),
                     negative=sum(r['vacated'] for r in both),
                     static_both=sum(r['static'] for r in block),
                     entered_sites=sum(r['entered'] for r in block),
                     vacated_sites=sum(r['all_vacated'] for r in block))
        if any(int(ref[field])!=x for field,x in found.items()):
            raise ValueError(f'Training support mismatch at {k},{c} {found}')


def result_rows(rows):
    for k,c in product(range(1,5),(4,7)):
        eligible = [r for r in rows if (r['step'],r['cls'])==(k,c)]
        for group in ('paired','entered','all_vacated','static'):
            part = [r for r in eligible if r[group]]
            if not part:
                continue
            def fractions(name):
                return np.stack([r[name+'_hits']/r[name] for r in part])
            if group=='paired':
                h,z = fractions('entered'),fractions('vacated')
                values = np.stack([h,z,h*(1-z)],axis=2)
                fields = ('entered','vacated','joint')
            else:
                values = fractions('target' if group=='static' else group)[:,:,None]
                fields = (group,)
            records = stats.balance(part,values,TRAIN)
            if group=='all_vacated':
                for r in part:
                    if r['all_vacated']<r['vacated']:
                        raise ValueError('Bad vacated support')
                # The common count field is reserved for eligible vacated sites.
                # On this separate marginal report, include all vacated sites.
                records = stats.balance([dict(r,vacated=r['all_vacated']) for r in part],values,TRAIN)
            if group!='paired':
                focus = 'target' if group=='static' else group
                total = sum(r[focus] for r in part)
                support = records['all','track'][0]
                records['all','voxel'] = support,(sum(r[focus+'_hits'] for r in part)/total)[:,None]
            for (scope,weight),(counts,x) in records.items():
                modes = dict(zip(MODES,x))
                for prefix,suffix in product(('v130','rev130'),('','_replace','_union')):
                    modes[prefix+suffix] = .5*(modes[prefix+'_0'+suffix]+modes[prefix+'_1'+suffix])
                for name,m in modes.items():
                    for v,f in zip(m,fields):
                        yield (k*.5,c,group,scope,weight,*counts,name,f,f'{100*v:.8f}')


def run(out):
    start = time.monotonic()
    if out.exists():
        raise FileExistsError(out)
    inputs = {}
    support = Path('experiment_reports/v165_audit/support.csv')
    for p in (Path(__file__),Path(legacy.__file__),Path(legacy.probe.__file__),
              Path(labels.__file__),Path(replay.__file__),Path(stats.__file__),support):
        inputs[str(p)] = stats.digest(p)
    data = legacy.load_data()
    vel = read_velocity(data,inputs)
    candidates = legacy.probe.velocities().numpy()
    if candidates.shape!=(169,2):
        raise ValueError('Wrong v130 basis')
    rows = []
    for count,j in enumerate(sorted(data.anchors),1):
        i = data.ids[j]
        if any(data.pack['scenes'][i]!=data.pack['scenes'][i+k] for k in range(-2,5)):
            raise ValueError('Scene boundary')
        gaps = np.diff([data.times[q] for q in (i-2,i-1,i)])
        odom = legacy.fp.ego_motion.extrapolate(data.pack['prev2cur'][[i-1,i]].numpy(),gaps,'acceleration')
        for k in range(1,5):
            table = legacy.fp.indices(odom,k,200,200,'cpu').numpy()
            rows.extend(observations(data,vel,candidates,i,k,table))
        if count%50==0:
            print('anchors',count,'seconds',round(time.monotonic()-start,2),flush=True)
    validate(rows,support)
    out.mkdir(exist_ok=False,parents=True)
    columns = (*IDENTITY,*REGIONS,*(name+'_'+mode for name in REGIONS for mode in MODES))
    def records():
        for r in rows:
            yield [*(r[q] for q in (*IDENTITY,*REGIONS)),*(v for n in REGIONS for v in r[n+'_hits'])]
    stats.write(out/'support.csv.gz',columns,records())
    head = ('seconds','class','group','scope','weight','scenes','tracks','observations',
            'target','entered','vacated','method','metric','percent')
    scores = list(result_rows(rows))
    stats.write(out/'coverage.csv.gz',head,scores)
    keep = {'world','four','history','history_union','history_replace','reverse','grid169',
            'v130','rev130','v130_replace','v130_union','future','future_ego'}
    stats.write(out/'overall.csv',head,(r for r in scores if r[3]=='all' and r[-3] in keep))
    report = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
        scenes=TRAIN,anchors=len(data.anchors),rows=len(rows),threads=torch.get_num_threads(),
        saved_track_windows_with_seed=len(vel),seconds=time.monotonic()-start,
        peak_mib=replay.base.memory_mib())
    (out/'run.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('observations',len(rows),'seconds',round(report['seconds'],2),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v169/reach'))
    legacy.initialize(0)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().out)
