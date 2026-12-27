"""Exploratory verification of past arrival/departure evidence for shape-based motion.

The previous predictions and odometry are causal. Evaluate on exactly the same
training outer folds as the initial study. No occupancy fitting.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import map_coordinates
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v174 as base
from tools.eval import shape_v174 as shape
from tools.eval import summarize_v169 as stats


DIRECT = ('short','verify_one','verify_whole','verify_pooled','choice')
MODES = ('still',*DIRECT,*('reverse_'+n for n in DIRECT))
MAPPING = dict(zip(base.MODES,MODES))


def at(peak,xy):
    return map_coordinates(peak,(xy/.4+99.5).T,order=1,mode='constant',cval=np.nan,prefilter=False)


def score(part,vel,current,past,pose,dt):
    """One score per predicted component and velocity hypothesis.

    The minimum requires positive changes at both ends, and a preference
    for the correct end in each separate frame. Compare on common support.
    """
    if not part.count:
        return np.zeros(vel.shape[:2])
    origins = part.xy[:,None,:]-dt*vel[part.group]
    xy = np.concatenate([part.xy[:,None,:],origins],axis=1)
    points = xy.reshape(-1,2)
    before = (points-pose[:2,2])@pose[:2,:2]
    n = len(part.group)
    now = at(current,points).reshape(n,-1)
    old = at(past,before).reshape(n,-1)
    here,there = now[:,:1],now[:,1:]
    lagged,was = old[:,:1],old[:,1:]
    ok = np.isfinite(here+there+lagged+was)
    changes = np.stack([np.broadcast_to(here-lagged,there.shape),was-there,here-there,was-lagged],2)
    result = np.zeros((*vel.shape[:2],4))
    np.add.at(result,part.group,part.weight[:,None,None]*np.where(ok[:,:,None],changes,0.))
    return result.min(2)


def select(part,candidates,current,history):
    a,b = [score(part,candidates,current,previous,pose,dt) for previous,pose,dt in history]
    reliable = np.minimum(a,b)
    best = reliable[:,:2].argmax(1)
    i = np.arange(part.count)
    accepted = np.where((reliable>0.)[:,:,None],candidates,0.)
    return dict(short=np.where((a[:,0]>0.)[:,None],candidates[:,0],0.),
                verify_one=accepted[:,0],verify_whole=accepted[:,1],verify_pooled=accepted[:,2],
                choice=accepted[i,best])


def propose(frame,current,parts,old,peaks,cls):
    part = parts[current][cls]
    previous = [(parts[q][cls],t,dt) for q,t,dt in old]
    index = int(cls==7)
    history = [(peaks[q][:,:,index],t,dt) for q,t,dt in old]
    estimates = shape.resolve(part,previous)
    vel = np.stack([estimates['one'],estimates['whole'],part.pool(frame['velocity'])],axis=1)
    selected = select(part,vel,peaks[current][:,:,index],history)
    j,z = np.nonzero(frame['label'][part.index]==cls)
    xyz = np.column_stack([frame['xy'][part.index[j]],z]).astype(np.int64)
    chosen = np.stack([selected[key] for key in DIRECT],axis=1)
    # Reversals use the identical decision and exactly the opposite velocity.
    shifted = np.concatenate([np.zeros_like(chosen[:,:1]),chosen,-chosen],axis=1)
    return (xyz,shifted[part.group[j]]),np.count_nonzero(np.linalg.norm(chosen,axis=2),axis=0)


def stream(d,seed,files,vel):
    boxes,timing = [],[]
    parts,peaks = {},{}
    hist = defaultdict(lambda:np.zeros((len(MODES),3),np.int64))
    for j,i in enumerate(d.ids):
        frame = base.load(*files[i])
        with np.load(files[i][0],allow_pickle=False) as archive:
            peaks[i] = archive['peak'].astype(np.float32)
        start = time.monotonic()
        parts[i] = {c:shape.components(frame,c) for c in base.CLASSES}
        elapsed = time.monotonic()-start
        parts.pop(i-3,None)
        peaks.pop(i-3,None)
        if j not in d.anchors:
            continue
        old = base.histories(d,i)
        sources = {}
        for cls in base.CLASSES:
            start = time.monotonic()
            sources[cls],moved = propose(frame,i,parts,old,peaks,cls)
            duration = time.monotonic()-start
            timing.append((seed,d.pack['scenes'][i],i,cls,parts[i][cls].count,*moved,
                           1000*(duration+(elapsed if cls==4 else 0.))))
        gaps = [d.times[q]-d.times[q-1] for q in (i-1,i)]
        motion = base.m.fp.ego_motion.extrapolate(d.pack['prev2cur'][[i-1,i]].numpy(),gaps,'acceleration')
        for k in range(1,5):
            table = base.m.fp.indices(motion,k,200,200,'cpu').numpy()
            pred = {c:base.masks(*sources[c],.5*k) for c in base.CLASSES}
            base.measure(d,i,k,table,pred,vel,boxes,hist)
        if len(timing)%100==0:
            print('verified',seed,len(timing)//2,flush=True)
    return boxes,hist,timing


def confirm(reference,seed,boxes,hist):
    raw = list(stats.read(reference/f'seed_{seed}'/'tracks.csv.gz'))
    if len(raw)!=len(boxes):
        raise ValueError('Inconsistent track count')
    for r,b in zip(raw,boxes):
        if any(str(b[k])!=r[k] for k in base.INFO):
            raise ValueError('Unmatched track')
        if list(b['student'][0])!=[int(r['student_still_'+field]) for field in ('hit','stale')]:
            raise ValueError('Motionless control changed on the same track')
    checked = 0
    for r in stats.read(reference/f'seed_{seed}'/'confusions.csv'):
        if r['method']=='still':
            row = hist[r['scene'],int(r['step']),int(r['class'])][0]
            if list(row)!=[int(r[k]) for k in ('tp','fp','fn')]:
                raise ValueError('Motionless control changed on all visible scores')
            checked += 1
    if checked!=len(hist):
        raise ValueError('Incomplete visible counts')


def run(root,reference,out):
    if out.exists():
        raise FileExistsError(out)
    if len(MODES)!=len(base.MODES):
        raise ValueError('Need the same number of movement arms')
    start = time.monotonic()
    d = base.m.load_data()
    inputs = {str(p):stats.digest(p) for p in
              (Path(__file__),Path(base.__file__),Path(shape.__file__),reference/'checks.json')}
    motion = base.reach.read_velocity(d,inputs)
    scores,hists,tracks,timing = {},{},{},[]
    for seed in (0,1):
        files = base.frame_inputs(d,root,seed,inputs)
        velocity = {(i,t):v for (s,i,t),v in motion.items() if s==seed}
        rows,hist,values = stream(d,seed,files,velocity)
        confirm(reference,seed,rows,hist)
        hists[seed] = hist
        scores[seed] = {(source,k,c,scope,w,MAPPING[m],metric):v
                        for (source,k,c,scope,w,m,metric),v in base.summarize(rows).items()
                        if source=='student'}
        timing.extend(values)
        tracks[seed] = rows
    out.mkdir(parents=True,exist_ok=False)
    head = ('seed','source','seconds','class','scope','weight','method','metric','scenes','tracks',
            'observations','target','entered','vacated','percent')
    scores = list(base.compare(scores))
    stats.write(out/'regions.csv.gz',head,scores)
    stats.write(out/'overall.csv',head,(r for r in scores if r[0]=='avg' and r[4]=='all'))
    stats.write(out/'iou.csv.gz',('seed','seconds','class','scope','method','tp','fp','fn','iou'),
        ((*r[:4],MAPPING[r[4]],*r[5:]) for r in base.full_overlap(hists)))
    columns = ('seed',*base.INFO,*(name+'_'+field for name in MODES for field in ('hit','stale')))
    stats.write(out/'tracks.csv.gz',columns,
        ((s,*(r[k] for k in base.INFO),*r['student'].ravel()) for s in tracks for r in tracks[s]))
    stats.write(out/'timing.csv',('seed','scene','anchor','cls','components',*DIRECT,'part_ms'),timing)
    report = dict(inputs=inputs,outputs={p.name:stats.digest(p) for p in sorted(out.iterdir())},
        matched_track_windows=sum(map(len,tracks.values())),seconds=time.monotonic()-start,
        threads=torch.get_num_threads(),verification_with_all_controls_ms=sum(r[-1] for r in timing)/412)
    print(report['matched_track_windows'],report['verification_with_all_controls_ms'],flush=True)
    (out/'checks.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('work_dirs/v174_shapes'))
    parser.add_argument('--reference',type=Path,default=Path('experiment_reports/v174'))
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v174/changes'))
    args = parser.parse_args()
    base.m.initialize(0)
    torch.set_num_interop_threads(1)
    run(args.root,args.reference,args.out)
