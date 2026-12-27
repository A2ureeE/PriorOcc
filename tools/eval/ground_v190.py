"""Privileged scoring geometry of the ground beneath recently vacated cars.

No learned model is loaded here. Anchor car bodies, future poses, annotations
and visible surfaces determine scoring strata only. The camera model and
the causal image-surface test never use these data as predictive features.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_path_motion as audit
from tools.eval import motion_outer_v130 as m
from tools.eval import replay_v169 as replay
from tools.eval import summarize_v169 as stats

GRID = (200,200,16)
NZ = GRID[-1]
NCOL = GRID[0]*GRID[1]
SURFACES = (11,12,13,14)
FIELDS = ('source','projected','witness','prior_ground','prior_label','prior_visible',
          'ground','label','visible','ordinary','upper_free','lower_free','body_visible',
          'level_surface','same_car','any_car','clear','support','gt_ring','gt_ring_z')
INFO = ('scene','start','target_frame','step','common_target','track','kind','both_ends','offset','n')
COUNT = ('current_ground','stored_ground','visible_ground','invisible_ground','missing_ground',
         'same_level_ground','visible_old','free_witness','same_car','any_car','supported','supported_ground',
         'newly_visible','kept_visible','lost_visible','ordinary','upper_free','lower_free',
         'road','other_flat','sidewalk','terrain','gap_one','gap_two','gap_far',
         'ring_any','ring_class','ring_exact')
KINDS = ('departed','retained','parked','stopped')


def member(points,box):
    """XY footprint in the oriented vehicle frame, without vertical clipping."""
    xyz = (points-box['translation'])@audit.source._quat_to_rot(box['rotation'])
    return (np.abs(xyz[:,:2])<=np.asarray(box['size'])[[1,0]]*.5).all(1)


def surface_field(gt,visible):
    """Highest strictly lower ground per column and possible ceiling."""
    grid = gt.reshape(NCOL,NZ)
    flat = grid.reshape(-1)
    seen = visible.ravel()
    xyz = np.arange(flat.size,dtype=np.int32).reshape(grid.shape)
    label = (grid>=11)&(grid<=14)
    lower = np.maximum.accumulate(np.where(label,xyz,-1),axis=1)
    top = lower[:,-1].copy()
    lower[:,1:] = lower[:,:-1].copy()
    lower[:,0] = -1
    return dict(truth=flat,visible=seen,lower=lower.ravel(),top=top,
                other_object=((grid>=1)&(grid<=10)).any(1),
                any_car=((grid==4)&seen.reshape(grid.shape)).any(1))


def floor(field,ids):
    q = field['lower'][ids]
    safe = q.clip(min=0)
    return q,np.where(q>=0,field['truth'][safe].astype(np.int32),-1),((q>=0)&field['visible'][safe])


def ordinary(field,projected,query):
    """Class and height matched local control. No prediction is used for selection."""
    ids = field['top']
    cols = np.flatnonzero((ids>=0)&~field['other_object']&(projected==0)&
                          field['visible'][ids.clip(min=0)])
    def points(v):
        return np.column_stack([v//NZ//200,v//NZ%200])
    result = np.full(len(query),-1,np.int32)
    if not len(query) or not len(cols):
        return result
    targets = ids[cols]
    code = lambda v: field['truth'][v].astype(np.int64)*NZ+v%NZ
    wanted,available = code(query),code(targets)
    for key in np.unique(wanted):
        candidates = targets[available==key]
        keep = np.flatnonzero(wanted==key)
        if not len(candidates):
            continue
        distance,j = cKDTree(points(candidates)).query(points(query[keep]),distance_upper_bound=8.0000001,workers=1)
        ok = np.isfinite(distance)
        result[keep[ok]] = candidates[j[ok]]
    return result


def ring(field,source):
    """GT-only surface continuity probe. No masking by the future surface."""
    # Uniform vote over visible, top-of-column ground labels on a 5x5
    # perimeter (0.8--1.13m radius), excluding the car's own column.
    col = source//NZ
    a,b = np.mgrid[-2:3,-2:3]
    border = np.maximum(abs(a),abs(b))==2
    x = col[:,None]//200+a[border]
    y = col[:,None]%200+b[border]
    inside = (x>=0)&(x<200)&(y>=0)&(y<200)
    q = field['top'][np.where(inside,x*200+y,0)]
    live = inside&(q>=0)&field['visible'][q.clip(min=0)]
    vote = np.where(live,field['truth'][q.clip(min=0)].astype(np.int32)*NZ+q%NZ,-1)
    return majority(vote)


def majority(vote):
    if not len(vote):
        return np.empty(0,np.int32),np.empty(0,np.int32)
    counts = ((vote[:,:,None]==vote[:,None])&(vote[:,None]>=0)).sum(-1)
    best = counts.argmax(1)
    selected = vote[np.arange(len(vote)),best]
    # Strict majority of observed votes. Abstain on no votes and ties.
    valid = counts.max(1)*2>(vote>=0).sum(1)
    return np.where(valid,selected//NZ,-1),np.where(valid,selected%NZ,-1)


def projections(e,u,t):
    """One lowest visible vehicle cell per source pillar."""
    claims = np.zeros(NCOL,np.int32)
    excluded = np.zeros(NCOL,bool)
    items = {}
    for track,(ids,world) in e.tracks(u).items():
        if e.box[u][track]['class_id']!=4:
            continue
        if not (np.diff(ids)>0).all():
            raise ValueError('Source cells must be unique and ordered')
        pos = audit.grid_index(world,e.pose[t])
        ok = ((pos>=0)&(pos<GRID)).all(1)
        dest = np.full(len(ids),-1,np.int64)
        dest[ok] = np.ravel_multi_index(pos[ok].T,GRID)
        excluded[dest[ok]//NZ] = True
        _,first,which = np.unique(ids//NZ,return_index=True,return_inverse=True)
        within = ok[first]
        start = first[within]
        np.add.at(claims,dest[start]//NZ,1)
        items[track] = (ids,world,dest,first,which.reshape(-1),start)
    return items,claims,excluded


def identify(field,ids,world,dest,first,which,start,box,pose,active):
    """Find an actual visible free witness among mapped voxels of the same column."""
    target = dest[start]
    quantized = audit.world_centres(np.column_stack(np.unravel_index(target,GRID)),pose)
    source_inside = member(world[start],box)
    mapped_inside = member(quantized,box)
    outside = ~source_inside & ~mapped_inside
    retained = source_inside & mapped_inside
    representative = dest[first[which]]
    ok = (dest>=0)&(representative>=0)&(dest//NZ==representative//NZ)
    safe = dest.clip(min=0)
    visible = ok&field['visible'][safe]&(field['truth'][safe]<18)
    free = visible&(field['truth'][safe]==17)&~audit.inside(world,box)
    best = np.full(len(first),NCOL*NZ,np.int64)
    np.minimum.at(best,which[free],dest[free])
    witness = best[which[start]]
    witness = np.where(witness==NCOL*NZ,-1,witness)
    observed = np.bincount(which[visible],minlength=len(first))[which[start]]>0
    same = np.isin(target//NZ,active//NZ)
    return outside,retained,witness,observed,same


def mechanism(e,u,t,cache):
    old,new = cache[u],cache[t]
    items,claims,excluded = projections(e,u,t)
    groups = []
    check = Counter()
    vacated = {}
    entered = set()
    for token,c,status,kind,q in e.subsets(u,t):
        if c!=4 or status!='moving':
            continue
        if kind=='vacated':
            vacated[token] = q
        elif kind=='entered':
            entered.add(token)
    for track,data in items.items():
        ids,points,dest,first,which,start = data
        box = e.box[t].get(track)
        check['source'] += len(first)
        if box is None:
            continue
        status = box['status']
        moving = status=='moving'
        stable = track in e.tracks(t) and replay.stationary(e.box[u][track],box,True)
        if not (moving or stable):
            continue
        check['within'] += len(start)
        unique = claims[dest[start]//NZ]==1
        check['merged'] += int((~unique).sum())
        start = start[unique]
        if not len(start):
            continue
        active = e.tracks(t)[track][0] if track in e.tracks(t) else np.empty(0,np.int64)
        outside,inside,witness,body_visible,same = identify(new,ids,points,dest,first,which,start,
                                                           box,e.pose[t],active)
        if moving:
            reference = vacated.get(track,np.empty(0,np.int64))
            if not np.isin(witness[witness>=0],reference).all():
                raise ValueError('A free witness fails the original v169 definition')
            check['edge'] += int((~outside&~inside).sum())
            classes = (('departed',outside),('retained',inside))
        else:
            check['edge'] += int((~inside).sum())
            classes = ((status,inside),)
        for kind,keep in classes:
            if not keep.any():
                continue
            src = ids[start[keep]]
            dst = dest[start[keep]]
            current,label0,visible0 = floor(old,src)
            ground,label,visible = floor(new,dst)
            here = new['truth'][dst]
            any_car = new['any_car'][dst//NZ]
            clear = (witness[keep]>=0)&~any_car
            eligible = clear if kind=='departed' else same[keep]
            level = (here>=11)&(here<=14)&new['visible'][dst]
            def air(delta):
                q = ground+delta
                safe = np.clip(q,0,NCOL*NZ-1)
                return ((ground>=0)&(q//NZ==ground//NZ)&new['visible'][safe]&(new['truth'][safe]==17))
            prior_label,prior_z = ring(old,src)
            values = np.column_stack([src,dst,witness[keep],current,label0,visible0,
                       ground,label,visible,np.full(len(src),-1),air(1),air(-1),body_visible[keep],
                       level,same[keep],any_car,clear,eligible,prior_label,prior_z]).astype(np.int32)
            groups.append((track,kind,int(track in entered and track in vacated),values))
    check['v169_vacated'] = sum(map(len,vacated.values()))
    check['v169_columns'] = sum(len(np.unique(q//NZ)) for q in vacated.values())
    check['v169_both'] = sum(track in entered for track in vacated)
    if groups:
        matrix = np.concatenate([x[-1] for x in groups])
        x = dict(zip(FIELDS,matrix.T))
        if (len(np.unique(x['source']//NZ))!=len(matrix) or
            len(np.unique(x['projected']//NZ))!=len(matrix)):
            raise ValueError('Duplicate source or destination column')
        q = (x['visible']>0)&(x['support']>0)
        x['ordinary'][q] = ordinary(new,excluded,x['ground'][q])
        check['unique_ordinary'] = len(np.unique(x['ordinary'][x['ordinary']>=0]))
        cursor = 0
        for j,(*key,g) in enumerate(groups):
            groups[j] = (*key,matrix[cursor:cursor+len(g)])
            cursor += len(g)
    return groups,check


def counts(values):
    x = dict(zip(FIELDS,values.T))
    lab = x['label']
    prior = x['prior_visible']==1
    visible = x['visible']==1
    support = x['support']==1
    active = visible&support
    gap = x['projected']-x['ground']
    same = x['gt_ring']==lab
    hit = active&same
    predicted = x['gt_ring_z']
    # For GT ring height agreement, use source ground height in the
    # source coordinate system, which need not match future bin numbers.
    m = [prior,lab>=0,visible,(lab>=0)&~visible,lab<0,x['level_surface'],x['body_visible'],
         x['witness']>=0,x['same_car'],x['any_car'],support,active,active&~prior,active&prior,
         support&prior&~visible,x['ordinary']>=0,active&(x['upper_free']==1),active&(x['lower_free']==1),
         *(active&(lab==c) for c in SURFACES),active&(gap==1),active&(gap==2),active&(gap>2),
         active&(x['gt_ring']>=0),hit,hit&prior&(predicted==x['prior_ground']%NZ)]
    if len(m)!=len(COUNT) or np.any(gap[active]<1) or np.any(gap[active]>=NZ):
        raise ValueError('Invalid ground scoring level')
    return tuple(int(a.sum()) for a in m)


def load(phase):
    path = m.probe.CACHE
    raw = torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    pack = {k:raw[k] for k in ('gt_paths','scenes','has_prev')}
    ids = m.bench.scene_split(pack['scenes'],5)[int(phase=='dev')]
    names,anchors = m.fp.tr.fc.chronology(pack,ids)
    expected = set(stats.SCENES if phase=='dev' else m.SCENES)
    if set(names)!=expected or len(anchors)!=(138 if phase=='dev' else 206):
        raise ValueError('Unexpected scenes')
    files = {i:Path(pack['gt_paths'][i]) for i in ids}
    labels,masks = {},{}
    replay.base.load_targets(files,ids,labels,masks)
    e = audit.Strata(pack,ids,labels,masks)
    return pack,ids,{ids[j] for j in anchors},e,files


@torch.no_grad()
def run(root,store,phase):
    output,cache = root/phase,store/phase
    if output.exists() or cache.exists():
        raise FileExistsError((output,cache))
    tic = time.monotonic()
    pack,ids,anchors,e,files = load(phase)
    inputs = {str(p):stats.digest(Path(p)) for p in (__file__,audit.__file__,replay.__file__)}
    inputs.update({str(f):stats.digest(f) for f in files.values()})
    meta = files[ids[0]].parents[3]/'v1.0-mini'
    for tag in ('ego_pose','sample_data','sample','category','instance','attribute','sample_annotation'):
        p = meta/(tag+'.json')
        inputs[str(p)] = stats.digest(p)
    summaries,extent,blocks = [],[],[]
    offset = 0
    for name in sorted({pack['scenes'][i] for i in ids}):
        frames = [i for i in ids if pack['scenes'][i]==name]
        states = {i:surface_field(e.labels[i].numpy(),e.masks[i].numpy()) for i in frames}
        for u in sorted(set(frames)&anchors):
            for k in (1,2,3,4):
                t = u+k
                matched = int(k==1 and all(t-j in anchors for j in (1,2,3,4)))
                if t not in states:
                    raise ValueError('Across scene boundary')
                parts,checked = mechanism(e,u,t,states)
                for token,kind,both,data in parts:
                    summaries.append((name,u,t,k,matched,token,kind,both,offset,len(data),*counts(data)))
                    blocks.append(data)
                    offset += len(data)
                extent.append((name,u,t,k,matched,*[checked[field] for field in TOTAL]))
        del states
        e.cache.clear()
        print(phase,name,len(summaries),offset,round(time.monotonic()-tic,2),flush=True)
    if sum(r[4] for r in extent)!=len(anchors)-3*len(set(r[0] for r in extent)):
        raise ValueError('Unexpected matched target support')
    output.mkdir(parents=True)
    cache.mkdir(parents=True)
    matrix = np.concatenate(blocks)
    if matrix.shape!=(offset,len(FIELDS)):
        raise ValueError('Bad site archive')
    np.savez_compressed(cache/'sites.npz',data=matrix,names=np.array(FIELDS))
    stats.write(output/'groups.csv.gz',(*INFO,*COUNT),summaries)
    stats.write(output/'anchors.csv',(*INFO[:5],*TOTAL),extent)
    info = dict(phase=phase,inputs=inputs,rows=len(matrix),groups=len(summaries),sources=len(anchors),
                matched_targets=sum(r[4] for r in extent),cache=stats.digest(cache/'sites.npz'),
                outputs={p.name:stats.digest(p) for p in sorted(output.iterdir())},
                seconds=time.monotonic()-tic,threads=torch.get_num_threads())
    (output/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


TOTAL = ('source','within','merged','edge','v169_vacated','v169_columns','v169_both','unique_ordinary')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    cli.add_argument('--store',type=Path,default=Path('work_dirs/v190_sites'))
    cli.add_argument('--phase',choices=('train','dev'),required=True)
    args = cli.parse_args()
    m.initialize(0)
    torch.set_num_interop_threads(1)
    run(args.root,args.store,args.phase)
