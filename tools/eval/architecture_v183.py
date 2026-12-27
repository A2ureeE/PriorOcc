"""Frozen six-camera diagnostics. True classes, poses and boxes NEVER enter ordinary inference."""
from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import replay_v169 as ref, audit_path_motion as tracks

base = ref.base
SITES = ('samples','centre','retained','pillar','cls_at_site','cls_in_pillar',
         'cls_neighbour','correct','correct_without_ray','correct_without_class_neighbour')
ACCESS = ('samples','final','underlying','routed','routed_class','true_pose','true_routed',
          'box','box_class','new_box','origin_visible','origin_match','origin_gate','in_grid')
REF_ROOT = Path('experiment_reports/v169')


def keys(xyz):
    idx = np.floor((xyz-np.array([-40.,-40.,-1.],np.float32))/.4).astype(np.int64)
    valid = ((idx>=0)&(idx<np.array([200,200,16]))).all(1)
    return (idx[:,0]*200+idx[:,1])*16+idx[:,2],valid


class Lift:
    """Only records already emitted sites. Never modifies a probability."""
    data = None
    def at_sites(self,q,mass,pixels,count,bins,xyz):
        if self.data is not None or count!=4224:
            raise ValueError('Expected a single independent frame')
        idx,valid = keys(xyz.float().numpy())
        if not valid.all():
            raise ValueError('Invalid live points')
        self.data = (idx,q.argmax(1).numpy())
        return q


def site_counts(all_xyz,sites,ids,truth,live):
    from scipy.ndimage import maximum_filter
    idx,valid = keys(all_xyz.reshape(-1,3).numpy())
    covered = np.zeros(640000,bool)
    covered[idx[valid]] = True
    touched,cls = sites
    sparse = np.zeros(640000,np.int32)
    np.bitwise_or.at(sparse,touched,1<<cls)
    if not covered[touched].all() or (truth>=17).any():
        raise ValueError('Inconsistent active sites or target classes')
    pillar = np.bitwise_or.reduce(sparse.reshape(-1,16),axis=1)
    bits = 1<<truth.astype(np.int32)
    same = (pillar[ids//16]&bits)>0
    neighbours = np.zeros(len(ids),bool)
    for c in np.unique(truth):
        mask = truth==c
        around = maximum_filter(((pillar&(1<<int(c)))>0).reshape(200,200),3,mode='constant')
        neighbours[mask] = around.ravel()[ids[mask]//16]
    hit = live==truth
    columns = [np.ones_like(hit),covered[ids],sparse[ids]>0,pillar[ids//16]>0,
               (sparse[ids]&bits)>0,same,neighbours,hit,hit&(sparse[ids]==0),hit&~neighbours]
    return np.stack([np.bincount(truth[v],minlength=17) for v in columns],axis=1)


def interventions(truth,label,active):
    if not (truth.shape==label.shape==active.shape and active.dtype==bool
            and (truth<18).all() and (label<17).all()):
        raise ValueError('Expected occupied-class choice and separate occupancy')
    actual = np.where(active,label,17)
    return {'actual':actual,'fix_class':np.where(active&(truth<17),truth,actual),
            'fix_mask':np.where(truth<17,label,17)}


def choose(fp,head,pair,table,ids,k):
    results = []
    for v in torch.from_numpy(ids).split(16384):
        x = fp.query(pair,table,v)
        sem = head(x,k)[:,:17].argmax(1)
        occupied = head.occupancy(x,k).argmax(1)!=17
        results.append((sem.byte().numpy(),occupied.numpy()))
    return tuple(np.concatenate(z) for z in zip(*results))


def rigid(world,old,new):
    """Transform current rigid body coordinates into the corresponding past box."""
    return ((world-new['translation']) @ tracks.source._quat_to_rot(new['rotation'])
            @ tracks.source._quat_to_rot(old['rotation']).T + old['translation'])


def access(fp,strata,pair,table,oracle,anchor,target,k,ids,actual,labels):
    """Can any existing tap, or a true rigid-body origin, supply the named class?"""
    result = {}
    valid_ids = torch.from_numpy(ids)
    for c in (4,7):
        rows = []
        for token,box in strata.box[target].items():
            old = strata.box[anchor].get(token)
            entry = strata.tracks(target).get(token)
            if old is None or entry is None or box['class_id']!=c or box['status']!='moving':
                continue
            flat,world = entry
            new = tracks.entered(world,old)
            if not new.any():
                continue
            src = tracks.grid_index(rigid(world[new],old,box),strata.pose[anchor])
            rows.append((flat[new],src))
        if not rows:
            continue
        flat,src = [np.concatenate(x) for x in zip(*rows)]
        idx = np.searchsorted(ids,flat)
        if not np.array_equal(ids[idx],flat) or len(set(flat.tolist()))!=len(flat):
            raise ValueError('Unmatched or duplicate entrants')
        source = valid_ids[idx]
        def votes(maps):
            t = fp.query(pair,maps,source)[:,:4]
            valid = t.amax(-1)>0
            return (((t.argmax(-1)==c)&valid).any(1).numpy(),
                    ((t[...,:17].argmax(-1)==c)&valid).any(1).numpy())
        current,candidates = votes(table)
        exact,_ = votes(oracle)
        keep = ((src>=0)&(src<np.array([200,200,16]))).all(1)
        v = tuple(np.where(keep[:,None],src,0).T)
        p = pair[1][v].float().numpy()
        rigid_hit = (p.argmax(1)==c)&keep
        rigid_class = (p[:,:17].argmax(1)==c)&keep
        seen = strata.masks[anchor].numpy()[v]&keep
        matched = (strata.labels[anchor].numpy()[v]==c)&seen
        result[c] = [len(flat),int((actual[idx]==c).sum()),int((labels[idx]==c).sum()),
                     int(current.sum()),int(candidates.sum()),0,int(exact.sum()),
                     int(rigid_hit.sum()),int(rigid_class.sum()),int((rigid_hit&~current).sum()),
                     int(seen.sum()),int(matched.sum()),int((matched&rigid_hit).sum()),int(keep.sum())]
        yield c,result[c],idx


def registered(seed,meta):
    root = REF_ROOT/f'reflect_{seed}'
    info = json.loads((root/'run.json').read_text())
    src = root/'counts.csv.gz'
    if meta['sha256']!=info['sha256'] or base.digest(src)!=info['counts_sha256']:
        raise ValueError('Missing matched ordinary CPU reference')
    out = {}
    with gzip.open(src,'rt',newline='') as f:
        for row in csv.DictReader(f):
            if row['gate']=='natural':
                key = (row['scene'],int(row['anchor']),int(row['target_frame']),int(row['step']))
                out[key] = np.array([int(row[k]) for k in ref.CM])
    if len(out)!=714:
        raise ValueError('Incomplete per-frame history')
    return out


@torch.inference_mode()
def run(seed,out,short=False):
    from tools.eval import rgb_archive as ar
    if out.exists() or torch.cuda.is_available():
        raise ValueError('Use fresh output and the CPU replay environment')
    torch.set_num_threads(1)
    start = time.monotonic()
    pack,groups,ids,files,entries = base.load_split()
    for chunk in json.loads(base.MANIFEST.read_text())['shards']:
        if chunk['phase']=='test' and base.digest(ar.ROOT/chunk['name'])!=chunk['sha256']:
            raise ValueError('Unexpected held scene bytes')
    state,meta = ref.checkpoint('reflect',seed)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    model.eval()
    del state
    strata = tracks.Strata(pack,ids,{},{})
    check = registered(seed,meta)
    records,raylog,flow = [],[],[]
    executed = Counter()
    for group in groups:
        for seq in group:
            scene = pack['scenes'][seq[0]]
            previous = None
            for j,i in enumerate(seq):
                row = base.window(i,entries,files)
                if bool(row['image_valid'][0])!=(previous is not None):
                    raise ValueError('Unexpected cold start')
                feat = model.encoder(ar.adapter.normalize_views(row['rgb'][None,-1],'cpu'))
                pts = ar.adapter.frustum(row['s2e'][None,-1],row['K'][None,-1],'cpu')
                capture = Lift()
                model.spatial.live_transform = capture
                try:
                    now = model.spatial.forward_frame(feat,None,pts)[0][0]
                finally:
                    del model.spatial.live_transform
                now = now.float().softmax(-1).half().contiguous()
                pair = (torch.zeros_like(now) if previous is None else previous,now)
                motion = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(),row['gaps'].numpy(),'acceleration')
                          if j>=2 else row['prev2cur'][-1].numpy())
                del row,feat
                for k,(t,gt,vis) in enumerate(base.load_targets(files,base.targets(seq,j),strata.labels,strata.masks)):
                    valid = np.flatnonzero(vis&(gt<18))
                    truth = gt[valid]
                    key = scene,i,t,k
                    table = ar.fp.indices(motion,k,200,200,'cpu')
                    label,active = choose(ar.fp,model.head,pair,table,valid,k)
                    preds = interventions(truth,label,active)
                    if k==0:
                        kept = truth<17
                        counts = site_counts(pts,capture.data,valid[kept],truth[kept],preds['actual'][kept])
                        raylog.extend([scene,i,c,*r] for c,r in enumerate(counts))
                    else:
                        # True future pose is ONLY used for this separate diagnostic column.
                        poses = np.array(motion.forecast,copy=True)
                        poses[k] = ar.fp.tr.fc.planar(np.linalg.inv(strata.pose[t])@strata.pose[i])
                        oracle = ar.fp.indices(ar.fp.ego_motion.Rollout(motion.delta,poses),k,200,200,'cpu')
                        cls,live = choose(ar.fp,model.head,pair,oracle,valid,k)
                        preds['true_pose'] = np.where(live,cls,17)
                        for c,row_counts,idx in access(ar.fp,strata,pair,table,oracle,i,t,k,valid,
                                                       preds['actual'],label):
                            row_counts[ACCESS.index('true_pose')] = int((preds['true_pose'][idx]==c).sum())
                            flow.append([*key,c,*row_counts])
                    for mode,pred in preds.items():
                        matrix = np.bincount(truth.astype(np.int32)*18+pred,minlength=324)
                        if mode=='actual' and not np.array_equal(check.pop(key),matrix):
                            raise ValueError(('Mismatch with ordinary predictions',key))
                        records.append([*key,mode,*matrix])
                    executed[k] += 1
                previous = now
                strata.labels.pop(i)
                strata.masks.pop(i)
                del pair,pts,capture
                if j%8==7:
                    base.release_memory()
                if j%10==9:
                    print(seed,scene,j+1,'seconds',round(time.monotonic()-start,1),
                          'memory',int(base.memory_mib()),flush=True)
                if short and j==2:
                    print('Smoke',executed,'rows',len(flow),'matched',714-len(check),flush=True)
                    return
            strata.cache.clear()
    if check or [executed[k] for k in range(5)]!=[162,138,138,138,138]:
        raise ValueError('Missing predictions')
    out.mkdir(exist_ok=False,parents=True)
    ref.gz(out/'diagnostics.csv.gz',(*ref.META,'intervention',*ref.CM),records)
    ref.gz(out/'rays.csv.gz',('scene','anchor','class',*SITES),raylog)
    ref.gz(out/'entrants.csv.gz',(*ref.META,'class',*ACCESS),flow)
    info = dict(seed=seed,sha256=meta['sha256'],manifest=meta['windows'],frames=dict(executed),
                matched=714,code={Path(src).name:base.digest(Path(src))
                    for src in (__file__,ref.__file__,base.__file__,tracks.__file__,ar.fp.__file__)},
                files={f.name:base.digest(f) for f in sorted(out.glob('*.csv.gz'))})
    (out/'identity.json').write_text(json.dumps(info,indent=2)+'\n')
    print('Done',seed,executed,len(flow),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v183'))
    cli.add_argument('--seed',type=int,required=True,choices=(0,1))
    cli.add_argument('--short',action='store_true')
    args = cli.parse_args()
    run(args.seed,args.out/f'seed_{args.seed}',args.short)
