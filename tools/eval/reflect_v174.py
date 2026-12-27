"""Frozen v174 short on chronologically replayed v150 RGB students.

Only shape evidence from the immediately preceding visual frame is retained.
All four future offsets are scored to diagnose continued extrapolation risk.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import full_v174 as full
from tools.eval import replay_v169 as replay
from tools.eval import sparse_v174 as sparse
from tools.eval import summarize_v169 as stats
from tools.eval import rgb_archive as ar

METHODS = ('still','forward','reverse','unsigned')
IDENTITY = ('scene','anchor','target_frame','step','track','cls','status','static',*stats.REGIONS)
FIELDS = tuple(f'{region}_{method}_{metric}' for region in stats.REGIONS
               for method in METHODS for metric in ('hit','occupied'))


def velocity(current,prior,now,previous,pose,dt):
    if not current.count:
        return np.empty((0,2))
    v = full.shape.match(current,prior,full.shape.profiles(current,np.eye(3)),pose,dt)[0]
    confidence = full.change.score(current,v[:,None,:],now.astype('f'),previous.astype('f'),pose,dt)[:,0]
    return np.where((confidence>0.)[:,None],v,0.)[current.group]


def predict(head,pair,table,selected,k,patches):
    """Use the exact reference implementation, updating only touched input rows."""
    result = defaultdict(list)
    nz = pair[1].shape[2]
    for ix in selected.split(16384):
        x = ar.fp.query(pair,table,ix)
        base = head.decide(x,k)
        result['still'].append(base.numpy())
        col,z = table[ix//nz,0].long(),ix%nz
        for method in METHODS[1:]:
            out = base.clone()
            if method in patches:
                lookup,values,_ = patches[method]
                q = lookup[col]
                live = q>=0
                if live.any():
                    votes = x[live].float()
                    votes[:,0] = values[q[live],z[live]]
                    out[live] = head.decide(votes,k)
            result[method].append(out.numpy())
    return {key:np.concatenate(vals) for key,vals in result.items()}


def reference(path,seed,meta):
    root = path/f'reflect_{seed}'
    manifest = json.loads((root/'run.json').read_text())
    boxes = root/'instances.csv.gz'
    counts = root/'counts.csv.gz'
    if (manifest['sha256']!=meta['sha256'] or manifest['windows']!=meta['windows']
        or manifest['counts_sha256']!=stats.digest(counts)
        or manifest['instances_sha256']!=stats.digest(boxes)):
        raise ValueError('Mismatch with original RGB reference')
    cm = stats.read_cm(counts)['natural']
    track = stats.read_boxes(boxes,cm,True)
    return cm,track,manifest


def observations(strata,scene,i,t,k,valid,pred):
    regions = defaultdict(dict)
    for token,cls,status,kind,ids in strata.subsets(i,t):
        ix = np.searchsorted(valid,ids)
        if not np.array_equal(valid[ix],ids):
            raise ValueError('Outside scoring support')
        regions[token,cls,status][kind] = ix
    for (token,cls,status),parts in sorted(regions.items()):
        static = replay.stationary(strata.box[i].get(token),strata.box[t][token],token in strata.tracks(i))
        row = dict(scene=scene,anchor=i,target_frame=t,step=k,track=token,cls=cls,
                   status=status,static=int(static))
        for kind in stats.REGIONS:
            ix = parts.get(kind,np.empty(0,np.int64))
            row[kind] = len(ix)
            for arm,labels in pred.items():
                x = labels[ix]
                row[f'{kind}_{arm}_hit'] = int((x==cls).sum())
                row[f'{kind}_{arm}_occupied'] = int((x!=17).sum())
        yield row


def verify_instance(r,b):
    if any(r[k]!=b[k] for k in IDENTITY) or any(
        r[k]!=b[k.replace('_still_','_natural_')] for k in FIELDS if '_still_' in k):
        raise ValueError('Trace differs from the frozen v169 count')


def infer(model,row,prior,j,do_future):
    """Keep all target data outside the prediction function.

    Return a causal posterior, current shape state and sparse readout
    changes. The readout at one voxel never depends on other query sites.
    """
    if bool(row['image_valid'][0])!=(prior is not None) or bool(row['gaps'][0]>0)!=(j>=2):
        raise ValueError('Incorrect visual state or odometry reset')
    s2e,K = row['s2e'][-1],row['K'][-1]
    start = monotonic()
    feat = model.encoder(ar.adapter.normalize_views(row['rgb'][None,-1],'cpu'))
    pts = ar.adapter.frustum(s2e[None],K[None],'cpu')
    with sparse.capture(model.spatial) as evidence:
        raw = model.spatial.forward_frame(feat,None,pts)[0][0].float().softmax(-1).half().contiguous()
    if len(evidence)!=1:
        raise ValueError('Expected a single shared semantic head call')
    t1 = monotonic()
    now = full.m.tp.normalized(raw)
    t2 = monotonic()
    part,peak,xy = sparse.prepare(now,*evidence[0],s2e,K)
    t3 = monotonic()
    state = raw,part,peak
    timing = dict(encode_ms=(t1-start)*1000,normalize_ms=(t2-t1)*1000,
           prepare_ms=(t3-t2)*1000,components=part.count,pillars=len(xy),
           extra_bytes=full.active_bytes(part)+part.index.nbytes+peak.nbytes)
    odom = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(),row['gaps'].numpy(),'acceleration')
            if j>=2 else row['prev2cur'][-1].numpy())
    plans = {0:{}}
    if do_future:
        if j<2 or prior is None:
            raise ValueError('Cannot extrapolate a missing stream')
        pose = ar.fp.tr.fc.planar(row['prev2cur'][-1].numpy())
        t = monotonic()
        v = velocity(part,prior[1],peak,prior[2],pose,float(row['gaps'][-1]))
        timing['match_ms'] = (monotonic()-t)*1000
        timing['nonzero'] = int((np.linalg.norm(v,axis=1)>0.).sum())
        for k in range(1,5):
            patch,mass,gap,cost = full.stage(now,xy,v,k)
            timing['mass_'+str(k)] = mass
            timing['spread_'+str(k)] = gap
            timing['forward_ms_'+str(k)] = cost*1000
            plans[k] = patch
    return state,odom,plans,timing


@torch.inference_mode()
def run(root,reference_root,seed):
    from tools.eval.audit_path_motion import Strata
    folder = root/f'seed_{seed}'
    if folder.exists():
        raise FileExistsError(folder)
    start = monotonic()
    pack,groups,ids,files,entries = replay.base.load_split()
    manifest = json.loads(replay.base.MANIFEST.read_text())
    for record in manifest['shards']:
        if record['phase']=='test' and replay.base.digest(ar.ROOT/record['name'])!=record['sha256']:
            raise ValueError('Changed camera input')
    state,meta = replay.checkpoint('reflect',seed)
    cms,boxes,baseline = reference(reference_root,seed,meta)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    strata = Strata(pack,ids,{},{})
    counts,instances,timing = [],[],[]
    coverage = Counter()
    for duo in groups:
        for seq in duo:
            prior = None
            scene = pack['scenes'][seq[0]]
            for j,i in enumerate(seq):
                targets = replay.base.targets(seq,j)
                row = replay.base.window(i,entries,files)
                current,odom,plans,times = infer(model,row,prior,j,len(targets)>1)
                timing.append(dict(scene=scene,anchor=i,**times))
                del row
                pair = (torch.zeros_like(current[0]) if prior is None else prior[0],current[0])
                # All transfer directions and amounts are frozen before
                # choosing where to score. Readout is strictly pointwise.
                annotations = replay.base.load_targets(files,targets,strata.labels,strata.masks)
                for k,(t,gt,visible) in enumerate(annotations):
                    table = ar.fp.indices(odom,k,200,200,'cpu')
                    valid = np.flatnonzero(visible & (gt<18))
                    pred = predict(model.head,pair,table,torch.from_numpy(valid),k,plans[k])
                    idx = (scene,i,t,k)
                    cm = full.m.tp.confusion(gt[valid],np.stack([pred[m] for m in METHODS]))
                    if not np.array_equal(cm[0],cms.pop(idx)):
                        raise ValueError(f'Changed baseline confusion {idx}')
                    for m,h in zip(METHODS,cm):
                        counts.append((*idx,m,*h.ravel()))
                    for r in observations(strata,scene,i,t,k,valid,pred):
                        verify_instance(r,boxes[len(instances)])
                        instances.append(tuple(r[key] for key in (*IDENTITY,*FIELDS)))
                    coverage[k] += 1
                prior = current
                strata.labels.pop(i)
                strata.masks.pop(i)
                del pair,annotations,plans
                if (j+1)%8==0:
                    replay.base.release_memory()
                if (j+1)%10==0:
                    print('short',seed,scene,j+1,round(monotonic()-start,1),
                          round(replay.base.memory_mib(),1),flush=True)
            strata.cache.clear()
    if cms or len(boxes)!=len(instances) or coverage!=stats.COVERAGE:
        raise ValueError('Incomplete replay or failed baseline parity')
    folder.mkdir(exist_ok=False,parents=True)
    stats.write(folder/'counts.csv.gz',(*replay.META,'method',*stats.CM),counts)
    stats.write(folder/'tracks.csv.gz',(*IDENTITY,*FIELDS),instances)
    columns = tuple(max(timing,key=len))
    stats.write(folder/'timing.csv',columns,([r.get(k,'') for k in columns] for r in timing))
    code = [Path(p) for p in (__file__,replay.__file__,stats.__file__,sparse.__file__,
                 full.__file__,full.shape.__file__,full.change.__file__,full.m.tp.__file__,
                 ar.core.__file__,ar.adapter.__file__,ar.fp.__file__,ar.__file__)]
    inputs = [*code,reference_root/f'reflect_{seed}'/'run.json',replay.base.MANIFEST]
    info = dict(seed=seed,checkpoint=meta['sha256'],support=baseline['support_sha256'],
        inputs={str(p):stats.digest(p) for p in inputs},outputs={p.name:stats.digest(p) for p in sorted(folder.iterdir())},
        methods=METHODS,model=meta['model'],matched_instances=len(instances),matched_frames=sum(coverage.values()),
        scenes=sorted({r['scene'] for r in timing}),peak_mib=replay.base.memory_mib(),
        seconds=monotonic()-start,threads=torch.get_num_threads())
    (folder/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('complete',seed,len(instances),round(info['seconds'],1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v174/reflect'))
    cli.add_argument('--reference',type=Path,default=Path('experiment_reports/v169'))
    cli.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=[0,1])
    args = cli.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES')!='-1':
        raise ValueError('CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        run(args.out,args.reference,seed)
