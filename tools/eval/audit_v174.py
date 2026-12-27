"""Frozen geometric audit for causal whole-footprint motion on training outer folds."""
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
from tools.eval import cache_v174 as cache
from tools.eval import reach_v169 as reach
from tools.eval import shape_v174 as shape
from tools.eval import summarize_v169 as stats

m,TRAIN = reach.legacy,reach.TRAIN
CLASSES = (4,7)
DIRECT = ('point','pooled','one','no_camera','whole')
MODES = ('still',*DIRECT,*('reverse_'+n for n in DIRECT))
ORACLE = ('still','point','mean','median','history')
INFO = ('scene','anchor','step','track','cls','status','target','entered','vacated')


def frame_inputs(d,root,seed,manifest):
    files = {}
    for fold,test in m.FOLDS.items():
        path = root/f'{fold}_{seed}'
        src = path/'cache.json'
        metadata = json.loads(src.read_text())
        manifest[str(src)] = stats.digest(src)
        if (metadata['seed']!=seed or metadata['fold']!=fold or metadata['threads']!=1
            or metadata['inputs'][str(Path(cache.__file__))]!=stats.digest(Path(cache.__file__))):
            raise ValueError('Cache metadata mismatch')
        for p,sha in metadata['inputs'].items():
            if stats.digest(Path(p))!=sha:
                raise ValueError('Unverified archive source')
        for token,info in metadata['frames'].items():
            i = int(token)
            if (i in files or d.pack['scenes'][i]!=info['scene'] or info['scene'] not in test
                or info['anchor']!=(d.ids.index(i) in d.anchors)):
                raise ValueError('Unmatched held-out scene')
            files[i] = path/f'{i}.npz',info
    if set(files)!=set(d.ids):
        raise ValueError('Missing training frames')
    return files


def load(path,info):
    if stats.digest(path)!=info['sha256']:
        raise ValueError('Frame digest mismatch')
    with np.load(path,allow_pickle=False) as f:
        frame = {k:f[k] for k in f.files if k!='peak'}
    if (len(frame['xy'])!=info['pillars'] or ('velocity' in frame)!=info['anchor']
        or not all(np.isfinite(x).all() for x in frame.values())):
        raise ValueError('Invalid frame evidence')
    return frame


def histories(d,i):
    t = d.pack['prev2cur'][i].numpy()
    earlier = t@d.pack['prev2cur'][i-1].numpy()
    return [(i-h,m.fp.tr.fc.planar(q),d.times[i]-d.times[i-h]) for h,q in enumerate((t,earlier),1)]


def estimates(part,frame,matched):
    """One velocity per active pillar and per predicted class."""
    idx = part.index
    point = frame['velocity']
    pooled = part.pool(point)
    directions = dict(point=point[idx],pooled=pooled[part.group],
                      **{k:v[part.group] for k,v in matched.items()})
    speed = np.stack([directions[name] for name in DIRECT],axis=1)
    vel = np.concatenate([np.zeros_like(speed[:,:1]),speed,-speed],axis=1)
    if not np.isfinite(vel).all():
        raise ValueError('Nonfinite estimate')
    j,z = np.nonzero(frame['label'][idx]==part.cls)
    xyz = np.column_stack((frame['xy'][idx[j]],z)).astype(np.int64)
    return xyz,vel[j]


def masks(xyz,vel,dt):
    # Sentinel -1 is always empty. Same-class incoming votes are a union.
    result = np.zeros((640001,len(MODES)),bool)
    for col in range(len(MODES)):
        dst = shape.destinations(xyz,vel[:,col],dt)
        result[dst[dst>=0],col] = True
    return result


def sample(ids,table):
    raw = table[ids//16,0].astype(np.int64)*16+ids%16
    return np.maximum(raw,-1)


def observation(d,i,k):
    t = i+k
    e = d.strata
    for g in reach.labels.groups(e,i,t):
        yield g.track,g.cls,'moving',g.entered,g.vacated
    for track,b in e.box[t].items():
        if track in e.tracks(t) and reach.replay.stationary(e.box[i].get(track),b,track in e.tracks(i)):
            yield track,b['class_id'],b['status'],e.tracks(t)[track][0],reach.EMPTY


def original(d,i,k,track,ids,velocity):
    """Known-group diagnostic on true source cells. Never fed to the student."""
    src = d.strata.tracks(i)[track][0]
    v = velocity.get((i,track))
    if v is None:
        v = np.zeros((len(np.unique(src//16)),2))
    past = (m.displacement(d.strata,i,track,i-1,i)/(d.times[i]-d.times[i-1])
            if track in d.strata.box[i-1] else np.zeros(2))
    speed = (np.zeros(2),reach.expanded(src,v),v.mean(0),np.median(v,axis=0),past)
    return np.stack([np.isin(ids,reach.shifted(src,q*(.5*k))) for q in speed],axis=1)


def source_check(d,i,vel,frame):
    lookup = np.full(40000,-1,int)
    xy = frame['xy'].astype(np.int64)
    lookup[xy[:,0]*200+xy[:,1]] = np.arange(len(xy))
    total,error = 0,0.
    for track,(ids,_) in d.strata.tracks(i).items():
        if (i,track) not in vel:
            continue
        idx = lookup[np.unique(ids//16)]
        keep = idx>=0
        if keep.any():
            total += int(keep.sum())
            x = frame['velocity'][idx[keep]]
            error = max(error,float(abs(x-vel[i,track][keep]).max()))
    return total,error


def measure(d,i,k,table,pred,vel,boxes,hist):
    t = i+k
    gt = d.strata.labels[t].numpy().ravel()
    visible = d.strata.masks[t].numpy().ravel()
    valid = np.flatnonzero(visible & (gt<18))
    idx = sample(valid,table)
    scene = d.pack['scenes'][i]
    for cls in CLASSES:
        covered = pred[cls][idx]
        is_true = gt[valid]==cls
        tp = covered[is_true].sum(0)
        fp = covered[~is_true].sum(0)
        hist[scene,k,cls] += np.stack([tp,fp,is_true.sum()-tp],axis=1)
    for track,c,status,pos,neg in observation(d,i,k):
        a,b = sample(pos,table),sample(neg,table)
        shifted = original(d,i,k,track,np.concatenate([a,b]),vel)
        same = pred[c][a].sum(0)
        stale = (pred[4][b]|pred[7][b]).sum(0)
        moving = len(b)>0
        boxes.append(dict(scene=scene,anchor=i,step=k,track=track,cls=c,status=status,
                          target=0 if moving else len(a),entered=len(a) if moving else 0,
                          vacated=len(b),student=np.stack((same,stale),1),
                          oracle=np.stack([shifted[:len(a)].sum(0),shifted[len(a):].sum(0)],1)))


def stream(d,seed,files,vel):
    boxes,timing = [],[]
    hist = defaultdict(lambda:np.zeros((len(MODES),3),np.int64))
    parts = {}
    details = []
    for j,i in enumerate(d.ids):
        frame = load(*files[i])
        start = time.monotonic()
        parts[i] = {c:shape.components(frame,c) for c in CLASSES}
        elapsed = time.monotonic()-start
        parts.pop(i-3,None)
        if j not in d.anchors:
            continue
        history = histories(d,i)
        start = time.monotonic()
        matched = {c:shape.resolve(parts[i][c],[(parts[q][c],transform,dt)
                                               for q,transform,dt in history]) for c in CLASSES}
        elapsed += time.monotonic()-start
        sources = {c:estimates(parts[i][c],frame,matched[c]) for c in CLASSES}
        same,max_error = source_check(d,i,vel,frame)
        count = [parts[i][c].count for c in CLASSES]
        moved = [int((np.linalg.norm(matched[c]['whole'],axis=1)>.4).sum()) for c in CLASSES]
        timing.append([seed,d.pack['scenes'][i],i,len(frame['xy']),*count,*moved,elapsed*1000,same,max_error])
        for c in CLASSES:
            part = parts[i][c]
            pooled = part.pool(frame['velocity'])
            for h in range(part.count):
                details.append([seed,d.pack['scenes'][i],i,c,h,int((part.group==h).sum()),
                    *[round(float(x),6) for v in (pooled[h],matched[c]['one'][h],
                        matched[c]['no_camera'][h],matched[c]['whole'][h]) for x in v]])
        gaps = [d.times[q]-d.times[q-1] for q in (i-1,i)]
        motion = m.fp.ego_motion.extrapolate(d.pack['prev2cur'][[i-1,i]].numpy(),gaps,'acceleration')
        for k in range(1,5):
            table = m.fp.indices(motion,k,200,200,'cpu').numpy()
            pred = {c:masks(*sources[c],.5*k) for c in CLASSES}
            measure(d,i,k,table,pred,vel,boxes,hist)
        if len(timing)%50==0:
            print('processed',seed,len(timing),len(boxes),flush=True)
    return boxes,hist,timing,details


def indicators(rows,kind):
    active = np.stack([r[kind] for r in rows])
    nz = np.array([r['entered']+r['target'] for r in rows])[:,None]
    h = active[:,:,0]/nz
    if rows[0]['entered']:
        z = active[:,:,1]/np.array([r['vacated'] for r in rows])[:,None]
        return np.stack([h,z,h*(1-z)],axis=2),('entered','vacated','joint')
    return h[:,:,None],('static',)


def summarize(boxes):
    out = {}
    for k,c,moving in product(range(1,5),CLASSES,(True,False)):
        rows = [r for r in boxes if (r['step'],r['cls'],bool(r['entered']))==(k,c,moving)]
        for name,modes in (('student',MODES),('oracle',ORACLE)):
            values,metrics = indicators(rows,name)
            for (scope,weight),(sizes,v) in stats.balance(rows,values,TRAIN).items():
                for method,vector in zip(modes,v):
                    for metric,x in zip(metrics,vector):
                        out[name,k*.5,c,scope,weight,method,metric] = sizes,float(x)
    return out


def compare(data):
    for key in sorted(data[0]):
        info,x = data[0][key]
        j,y = data[1][key]
        if info!=j:
            raise ValueError('Seed support mismatch')
        for s,q in ((0,x),(1,y),('avg',.5*(x+y))):
            yield (s,*key,*info,f'{q*100:.8f}')


def full_overlap(hist):
    for (scope,active),(k,c) in product(stats.scopes(TRAIN),product(range(1,5),CLASSES)):
        group = []
        for s in (0,1):
            counts = sum(hist[s][n,k,c] for n in sorted(active))
            iou = 100*counts[:,0]/np.maximum(1,counts.sum(1))
            group.append(np.column_stack((counts,iou)))
        for seed,values in ((0,group[0]),(1,group[1]),('avg',.5*(group[0]+group[1]))):
            for mode,row in zip(MODES,values):
                yield (seed,k*.5,c,scope,mode,*[round(x,8) for x in row])


def audit_support(boxes,support):
    for item in stats.read(support):
        k,c = int(item['step']),int(item['cls'])
        rows = [r for r in boxes if r['step']==k and r['cls']==c]
        expected = dict(pairs=sum(r['entered']>0 for r in rows),positive=sum(r['entered'] for r in rows),
                        negative=sum(r['vacated'] for r in rows),static_both=sum(r['target']>0 for r in rows))
        if any(v!=int(item[f]) for f,v in expected.items()):
            raise ValueError('Training pair support mismatch')
    if len({(r['anchor'],r['track'],r['step']) for r in boxes})!=len(boxes):
        raise ValueError('Duplicate trajectory observation')


def export(path,boxes,hist,timing,details):
    mode_columns = [name+'_'+mode+'_'+label for name,modes in (('oracle',ORACLE),('student',MODES))
                    for mode in modes for label in ('hit','stale')]
    stats.write(path/'tracks.csv.gz',(*INFO,*mode_columns),
           ([*(r[k] for k in INFO),*r['oracle'].ravel(),*r['student'].ravel()] for r in boxes))
    stats.write(path/'frames.csv',('seed','scene','anchor','points','cars','people','cars_over_04',
               'people_over_04','whole_ms','v130_checked','v130_max_abs_difference'),timing)
    stats.write(path/'footprints.csv.gz',('seed','scene','anchor','cls','component','pillars',
            *(m+'_'+q for m in ('pooled','one','no_camera','whole') for q in ('x','y'))),details)
    stats.write(path/'confusions.csv',('scene','step','class','method','tp','fp','fn'),
            ((*key,mode,*v) for key,values in sorted(hist.items()) for mode,v in zip(MODES,values)))


def run(root,out):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    d = m.load_data()
    hashes = {str(p):stats.digest(p) for p in map(Path,
        (__file__,cache.__file__,shape.__file__,reach.__file__,stats.__file__,reach.labels.__file__))}
    support = Path('experiment_reports/v165_audit/support.csv')
    hashes[str(support)] = stats.digest(support)
    all_vel = reach.read_velocity(d,hashes)
    scores,hists,checks = {},{},{}
    order = None
    completed = {}
    for seed in (0,1):
        frames = frame_inputs(d,root,seed,hashes)
        velocities = {(i,t):v for (s,i,t),v in all_vel.items() if s==seed}
        boxes,hist,timing,details = stream(d,seed,frames,velocities)
        audit_support(boxes,support)
        current = [tuple(r[k] for k in INFO) for r in boxes]
        if order is not None and order!=current:
            raise ValueError('Trajectory support differs across students')
        order = current
        scores[seed],hists[seed] = summarize(boxes),hist
        elapsed = np.array([r[-3] for r in timing])
        legacy_time = sum(json.loads((root/f'{fold}_{seed}'/'cache.json').read_text())
                          ['legacy_estimation_seconds'] for fold in m.FOLDS)
        checks[seed] = dict(anchors=len(timing),track_windows=len(boxes),components=len(details),
            matching_median_ms=float(np.median(elapsed)),matching_mean_ms=float(elapsed.mean()),
            matching_p90_ms=float(np.percentile(elapsed,90)),v130_estimation_mean_ms=1000*legacy_time/len(timing),
            v130_checked=sum(r[-2] for r in timing),v130_max_difference=max(r[-1] for r in timing))
        print('finished',seed,checks[seed],round(time.monotonic()-start,2),flush=True)
        completed[seed] = boxes,hist,timing,details
    out.mkdir(parents=True,exist_ok=False)
    for seed,args in completed.items():
        path = out/f'seed_{seed}'
        path.mkdir()
        export(path,*args)
    header = ('seed','source','seconds','class','scope','weight','method','metric','scenes','tracks',
              'observations','target','entered','vacated','percent')
    rows = list(compare(scores))
    stats.write(out/'regions.csv.gz',header,rows)
    stats.write(out/'overall.csv',header,(r for r in rows if r[0]=='avg' and r[4]=='all'))
    stats.write(out/'iou.csv.gz',('seed','seconds','class','scope','method','tp','fp','fn','iou'),
                full_overlap(hists))
    report = dict(inputs=hashes,outputs={str(p.relative_to(out)):stats.digest(p)
                    for p in sorted(out.rglob('*')) if p.is_file()},scenes=TRAIN,checks=checks,
                  threads=torch.get_num_threads(),seconds=time.monotonic()-start)
    (out/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('work_dirs/v174_shapes'))
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v174'))
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    run(args.root,args.out)
