"""Read frozen scoring windows. Event and vehicle annotations appear here only."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import ground_v190 as ground
from tools.eval import record_v190 as record

stats = ground.stats
ARMS = ('still','short')
MEASURES = ('hit','any_surface','empty','car','wrong_surface','other','body','body_car','body_surface',
  'joint','wrong_height','higher_air','higher_hit','ordinary','matched_hit','ordinary_hit',
  'eligible_ring','center_present','center_class','center_exact','ring_present','ring_class',
  'ring_exact','ring_extra','ring_conflict','constant_class','constant_exact','raw_car',
  'miss_recover','good_conflict','ring_new_road','ring_wrong_level','only_body_missed',
  'only_floor_missed','both_missed','floor_ring_recover','raw_car_hit','raw_car_joint',
  'raw_car_ring_exact','raw_car_recover')
PREFIX = ('group','scene','track','start','target_frame','kind','origin','lead','population',
          'method','columns')
TRACKS = ('source','before','same_target')


def verified(folder,path):
    info = json.loads((folder/'run.json').read_text())
    if (info['threads']!=1 or any(stats.digest(Path(p))!=s for p,s in info['inputs'].items())
        or any(stats.digest(folder/p)!=h for p,h in info['outputs'].items())
        or info['cache']!=stats.digest(path)):
        raise ValueError('Unverified sites or source')
    return info


def sites(root,cache,phase):
    folder = root/phase
    archive = cache/phase/'sites.npz'
    info = verified(folder,archive)
    with np.load(archive,allow_pickle=False) as f:
        data = f['data']
        if tuple(f['names'])!=ground.FIELDS or len(data)!=info['rows'] or info['phase']!=phase:
            raise ValueError('Unmatched site archive')
    rows = []
    offset = 0
    for r in stats.read(folder/'groups.csv.gz'):
        a = {k:(v if k in ('scene','track','kind') else int(v)) for k,v in r.items()}
        end = offset+a['n']
        if (a['offset']!=offset or a['kind'] not in ground.KINDS or a['n']<=0
            or tuple(a[k] for k in ground.COUNT)!=ground.counts(data[offset:end])):
            raise ValueError('Invalid grouped evidence')
        rows.append(a)
        offset = end
    if offset!=len(data) or len(rows)!=info['groups']:
        raise ValueError('Missing sites')
    return rows,dict(zip(ground.FIELDS,data.T))


def selection(g):
    return slice(g['offset'],g['offset']+g['n'])


def schedule(rows,anchors,scenes):
    by = defaultdict(lambda:defaultdict(list))
    for j,r in enumerate(rows):
        u,t,k = r['start'],r['target_frame'],r['step']
        if (t-u!=k or k not in (1,2,3,4) or u not in anchors or scenes[u]!=scenes[t]
            or bool(r['common_target'])!=(k==1 and all(t-h in anchors for h in range(1,5)))):
            raise ValueError('Wrong origin or common event time')
        by[u,0]['before',k].append(j)
        by[u,k]['source',k].append(j)
        if r['common_target']:
            for h in range(5):
                if scenes[t-h]!=scenes[t]:
                    raise ValueError('Cross-scene matched target')
                by[t-h,h]['same_target',h].append(j)
    return by


def fingerprint(pair,e,scene,i,t,k,truth,mask):
    """v169 interleaves track support after each visible frame digest.

    The inference-side recording intentionally has no box annotations,
    so it can only supply the first, site-only digest for comparison.
    """
    valid = np.flatnonzero(mask&(truth<18))
    for h in pair:
        h.update(str((scene,i,t,k)).encode())
        h.update(valid.astype('<i8',copy=False).tobytes())
        h.update(truth[valid].tobytes())
    groups = defaultdict(dict)
    for token,c,status,kind,ids in e.subsets(i,t):
        pos = np.searchsorted(valid,ids)
        if not np.array_equal(valid[pos],ids) or kind in groups[token,c,status]:
            raise ValueError('Unmatched reference region')
        groups[token,c,status][kind] = ids
    full = pair[1]
    for (token,c,status),regions in sorted(groups.items()):
        static = int(ground.replay.stationary(e.box[i].get(token),e.box[t][token],token in e.tracks(i)))
        full.update(str([scene,i,t,k,token,c,status,static]).encode())
        for tag in ground.replay.REGIONS:
            x = regions.get(tag,np.empty(0,np.int64))
            full.update(len(x).to_bytes(8,'little'))
            full.update(x.astype('<i8',copy=False).tobytes())
    return len(valid)


def body_indices(rows,x,e):
    """Witness for departing cars, lowest actual same-car hit for other strata."""
    ids = np.full(len(x['source']),-1,np.int32)
    for r in rows:
        q = selection(r)
        active = x['support'][q]==1
        if not active.any():
            continue
        t = r['target_frame']
        if r['kind']=='departed':
            body,c = x['witness'][q][active],17
        else:
            current = e.tracks(t)[r['track']][0]
            col = x['projected'][q][active]//16
            index = np.searchsorted(current//16,col)
            body,c = current[index],4
        if (not np.array_equal(body//16,x['projected'][q][active]//16)
            or np.any(body<0) or not e.masks[t].numpy().ravel()[body].all()
            or not np.all(e.labels[t].numpy().ravel()[body]==c)):
            raise ValueError('Body target mismatch')
        ids[q][active] = body
    return ids


def indicators(pred,truth,ground_ids,body_ids,control,world,history):
    """One row per scored column. Unknown prediction sentinel is 255."""
    pos,neg,ref = ground_ids,body_ids,control
    known = neg>=0
    y,z = pred[pos],np.where(known,pred[neg.clip(min=0)],255)
    c,b = truth[pos],truth[neg.clip(min=0)]
    have = ref>=0
    if (np.any(pos<0) or np.any(c<11) or np.any(c>14)
        or not np.isin(b[known],[4,17]).all() or (y==255).any() or (z[known]==255).any()
        or (pred[ref[have]]==255).any() or not np.array_equal(c[have],truth[ref[have]])
        or not np.array_equal(pos[have]%16,ref[have]%16)):
        raise ValueError('Visibility, class or ground height mismatch')
    body = (z==b)&known
    hit = y==c
    surface = (y>=11)&(y<=14)
    other = ~surface&(y!=17)&(y!=4)
    matched = have&(pred[ref.clip(min=0)]==c)
    # Count misplaced surface votes at actually visible non-class heights.
    # Do not treat an unlabelled voxel as a negative.
    col = pos//16
    slab = col[:,None]*16+np.arange(16)
    elsewhere = ((pred[slab]==c[:,None])&(truth[slab]!=c[:,None])).any(1)
    higher = slab>pos[:,None]
    air = higher&(truth[slab]==17)&(pred[slab]!=255)
    high_hit = (air&(pred[slab]>=11)&(pred[slab]<=14)).any(1)
    old = world[col]
    valid = old>=0
    center,h,ring,r,car = history[old.clip(min=0)].T
    seen = valid&(center>=0)
    direct = seen&(center==c)
    exact = direct&(h==pos%16)
    offered = valid&(ring>=0)
    same = offered&(ring==c)
    aligned = same&(r==pos%16)
    road = c==11
    detected = valid&(car==1)
    values = (hit,surface,y==17,y==4,surface&~hit,other,body,z==4,(z>=11)&(z<=14),
              hit&body,~hit&elsewhere,air.any(1),high_hit,have,have&hit,matched,
              valid,seen,direct,exact,offered,same,aligned,~exact&aligned,
              exact&offered&~aligned,road,road&(pos%16==0),detected,
              ~hit&aligned,hit&offered&~aligned,~seen&aligned,same&~aligned,
              known&hit&~body,~hit&body,known&~hit&~body,~hit&body&aligned,
              detected&hit,detected&hit&body,detected&aligned,detected&~hit&aligned)
    if len(values)!=len(MEASURES):
        raise ValueError('Missing metric')
    return np.stack(values,axis=1)


def populations(active,prior,ids,truth,role,kind):
    # "all_visible" describes the floor even when the car level is hidden.
    # Body accuracy and ordinary controls are never reported on that set.
    yield 'all_visible',np.ones(len(active),bool)
    yield 'all',active
    if role=='before':
        yield 'also_visible_after',prior&active
        return
    yield 'new_visibility',~prior&active
    yield 'also_visible_before',prior&active
    if role=='same_target' or kind=='departed':
        yield 'bottom',active&(ids%16==0)
        yield 'above_bottom',active&(ids%16!=0)
    if role=='same_target':
        for c in ground.SURFACES:
            yield 'class_'+str(c),active&(truth[ids]==c)


def frame(rows,x,jobs,body,targets,values,world,history,step,out):
    """The labels of unscored locations are represented by 255, never free."""
    truth,mask = targets
    valid = np.flatnonzero(mask&(truth<18))
    if values.shape!=(2,len(valid)) or values.max()>17 or world.shape!=(40000,):
        raise ValueError('Unexpected readout layout')
    prediction = np.full((2,len(truth)),255,np.uint8)
    prediction[:,valid] = values
    for (role,lead),indices in jobs.items():
        before = role=='before'
        pieces,groups = [],[]
        for j in indices:
            row = rows[j]
            q = selection(row)
            keep = x['prior_visible' if before else 'visible'][q]==1
            if keep.any():
                idx = np.flatnonzero(keep)+q.start
                pieces.append(idx)
                groups.append((j,x['support'][idx]==1,idx))
        if not groups:
            continue
        seq = np.concatenate(pieces)
        pos = x['prior_ground' if before else 'ground'][seq]
        witness = x['source'][seq] if before else body[seq]
        ordinary = np.full(len(seq),-1,np.int32) if before else x['ordinary'][seq]
        if not np.array_equal(truth[pos],x['prior_label' if before else 'label'][seq]):
            raise ValueError('Inconsistent surface identity')
        base = indicators(prediction[0],truth,pos,witness,ordinary,world,history)
        short = (indicators(prediction[1],truth,pos,witness,ordinary,world,history)
                 if step in (1,2) else base)
        cursor = 0
        for j,active,idx in groups:
            r = rows[j]
            lower = pos[cursor:cursor+len(idx)]
            earlier = x['visible' if before else 'prior_visible'][idx]==1
            meta = (j,*(r[f] for f in ('scene','track','start','target_frame','kind')),role,lead)
            parts = list(populations(active,earlier,lower,truth,role,r['kind']))
            if role!='before' and r['kind']=='departed':
                was_stored = x['prior_ground'][idx]>=0
                parts.extend([('prior_missing',active&~was_stored),
                              ('prior_masked',active&was_stored&~earlier)])
            for tag,keep in parts:
                n = int(keep.sum())
                if not n:
                    continue
                for method,matrix in zip(ARMS,(base,short)):
                    counts = matrix[cursor:cursor+len(idx)][keep].sum(0)
                    out.append((*meta,tag,method,n,*counts.tolist()))
            cursor += len(idx)
        if cursor!=len(seq):
            raise ValueError('Misaligned group offsets')


def evaluate(root,workspace,seed):
    out = root/'scores'/f'seed_{seed}'
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    folder = root/'replay'/f'seed_{seed}'
    manifest = json.loads((folder/'run.json').read_text())
    if (manifest['threads']!=1 or manifest['seed']!=seed or manifest['levels']!=list(record.LEVELS)
        or any(stats.digest(Path(p))!=s for p,s in manifest['inputs'].items())
        or stats.digest(folder/'frames.csv')!=manifest['frames'] or manifest['outputs']!=list(record.OUTPUTS)):
        raise ValueError('Changed replay')
    rows,x = sites(root,workspace/'v190_sites','dev')
    pack,ids,anchors,e,files = ground.load('dev')
    by = schedule(rows,anchors,pack['scenes'])
    body = body_indices(rows,x,e)
    scored = []
    seen,n,voxels = set(),0,0
    digests = sha256(),sha256()
    archive = workspace/'v190_replay'/f'seed_{seed}'
    for item in stats.read(folder/'frames.csv'):
        i = int(item['anchor'])
        path = archive/f'{i}.npz'
        if (i in seen or item['scene']!=pack['scenes'][i] or stats.digest(path)!=item['archive']
            or int(item['windows'])!=(5 if i in anchors else 1)):
            raise ValueError('Mismatched inference window')
        seen.add(i)
        with np.load(path,allow_pickle=False) as f:
            history = f['surface']
            for k in range(int(item['windows'])):
                jobs = by.pop((i,k),{})
                t = i+k
                n += 1
                values = f[f'labels_{k}']
                voxels += values.shape[1]
                gt = e.labels[t].numpy().ravel(),e.masks[t].numpy().ravel()
                if values.shape[1]!=fingerprint(digests,e,item['scene'],i,t,k,*gt):
                    raise ValueError('Visible site count mismatch')
                if jobs:
                    frame(rows,x,jobs,body,gt,values,f[f'world_{k}'],history,k,scored)
    if seen!=set(ids) or by or n!=manifest['windows']:
        raise ValueError('Unscored observations')
    if (digests[0].hexdigest()!=manifest['visible_support']
        or digests[1].hexdigest()!=manifest['support']):
        raise ValueError('Different visible voxels or track definitions')
    expected = Counter()
    for j,r in enumerate(rows):
        if r['supported_ground']:
            expected[j,'source',r['step']] = r['supported_ground']
            if r['common_target']:
                for lead in range(5):
                    expected[j,'same_target',lead] = r['supported_ground']
        a = selection(r)
        before = int((x['support'][a]&x['prior_visible'][a]).sum())
        if before:
            expected[j,'before',r['step']] = before
    for arm in ARMS:
        actual = Counter()
        for r in scored:
            if r[8]=='all' and r[9]==arm:
                actual[r[0],r[6],r[7]] += r[10]
        if actual!=expected:
            raise ValueError('Scoring support changed')
    out.mkdir(parents=True)
    report = out/'events.csv.gz'
    stats.write(report,(*PREFIX,*MEASURES),scored)
    files = [Path(__file__),folder/'run.json',root/'dev'/'run.json']
    info = dict(seed=seed,inputs={str(p):stats.digest(p) for p in files},
        outputs={report.name:stats.digest(report)},anchors=len(ids),windows=n,verified_positions=voxels,
        visible_support=digests[0].hexdigest(),full_v169_support=digests[1].hexdigest(),
        observations=len(expected),rows=len(scored),seconds=monotonic()-tic,threads=torch.get_num_threads())
    (out/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('verified',seed,n,voxels,len(scored),round(info['seconds'],1),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v190'))
    parser.add_argument('--workspace',type=Path,default=Path('work_dirs'))
    parser.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=[0,1])
    args = parser.parse_args()
    ground.m.initialize(0)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        evaluate(args.root,args.workspace,seed)
