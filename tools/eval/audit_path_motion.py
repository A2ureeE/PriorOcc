"""Post-prediction diagnostics of moving vs stationary nuScenes boxes.

Only for evaluation. Camera-visible GT car and pedestrian voxels are
associated to the corresponding oriented instance boxes at the target time.
No annotation, attribute or future pose is supplied to either predictor.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_semantic_transport as tr
from tools.eval import eval_real_nuscenes_mini as source

ORIGIN = np.array([-40.,-40.,-1.])
STEP = .4
ATTR = {'vehicle.moving': (4,'moving'), 'vehicle.stopped': (4,'stopped'),
        'vehicle.parked': (4,'parked'), 'pedestrian.moving': (7,'moving'),
        'pedestrian.standing': (7,'standing')}


def inside(world,box):
    # nuScenes size is width, length, height. Rotation maps box -> world.
    local = (world-box['translation']) @ source._quat_to_rot(box['rotation'])
    return (np.abs(local)<=np.asarray(box['size'])[[1,0,2]]*.5).all(1)


def entered(world,previous):
    if previous is None:
        return np.zeros(len(world),dtype=bool)
    return ~inside(world,previous)


def world_centres(idx,ego):
    return ((idx+.5)*STEP+ORIGIN) @ ego[:3,:3].T + ego[:3,3]


def grid_index(world,ego):
    xyz = (world-ego[:3,3]) @ ego[:3,:3]
    return np.floor((xyz-ORIGIN)/STEP).astype(np.int64)


def vacated(world,ego,labels,visible):
    idx = grid_index(world,ego)
    idx = idx[((idx>=0)&(idx<np.array(labels.shape))).all(1)]
    flat = np.unique(np.ravel_multi_index(idx.T,labels.shape))
    return flat[visible.ravel()[flat] & (labels.ravel()[flat]==17)]


def box_index(root,tokens):
    def read(name):
        return json.loads((root/(name+'.json')).read_text())
    poses = {p['token']:source._se3_mat(p['translation'],p['rotation']).astype(float)
             for p in read('ego_pose')}
    lidar = {r['sample_token']:poses[r['ego_pose_token']] for r in read('sample_data')
             if r['is_key_frame'] and 'LIDAR_TOP' in r['filename'] and r['sample_token'] in tokens}
    if set(lidar)!=tokens:
        raise ValueError('Missing lidar timestamp pose')
    categories = {r['token']:r['name'] for r in read('category')}
    instances = {r['token']:categories[r['category_token']] for r in read('instance')}
    attrs = {r['token']:r['name'] for r in read('attribute')}
    boxes = {t:{} for t in tokens}
    for b in read('sample_annotation'):
        if b['sample_token'] not in tokens:
            continue
        track = b['instance_token']
        cat = instances[track]
        if cat=='vehicle.car':
            cls = 4
        elif cat.startswith('human.pedestrian.'):
            cls = 7
        else:
            continue
        b['class_id'] = cls
        b['status'] = None
        for a in b['attribute_tokens']:
            key = attrs[a]
            if key in ATTR and ATTR[key][0]==cls:
                b['status'] = ATTR[key][1]
        boxes[b['sample_token']][track] = b
    return lidar,boxes


class Strata:
    def __init__(self,pack,ids,labels,masks):
        files = {i:Path(pack['gt_paths'][i]) for i in ids}
        tokens = {i:p.parent.name for i,p in files.items()}
        poses,boxes = box_index(files[ids[0]].parents[3]/'v1.0-mini',set(tokens.values()))
        self.pose = {i:poses[t] for i,t in tokens.items()}
        self.box = {i:boxes[t] for i,t in tokens.items()}
        self.labels,self.masks = labels,masks
        self.cache = {}

    def tracks(self,i):
        if i not in self.cache:
            out = {}
            gt,visible = self.labels[i].numpy(),self.masks[i].numpy()
            for c in (4,7):
                coords = np.argwhere(visible & (gt==c))
                points = world_centres(coords,self.pose[i])
                flat = np.ravel_multi_index(coords.T,gt.shape)
                members = {track:inside(points,b) for track,b in self.box[i].items() if b['class_id']==c}
                if not members:
                    continue
                unique = np.stack(list(members.values())).sum(0)==1
                for track,belong in members.items():
                    keep = unique & belong
                    if keep.any():
                        out[track] = (flat[keep],points[keep])
            self.cache[i] = out
        return self.cache[i]

    def subsets(self,anchor,target):
        now = self.tracks(anchor)
        for track,b in self.box[target].items():
            c,status = b['class_id'],b['status']
            if not status:
                continue
            future = self.tracks(target).get(track)
            if future is not None:
                voxels,world = future
                yield track,c,status,'target',voxels
                if anchor!=target and status=='moving':
                    new = voxels[entered(world,self.box[anchor].get(track))]
                    if len(new):
                        yield track,c,status,'entered',new
            if anchor!=target and status=='moving' and track in now:
                # Anchor-visible occupied cells, now truly free and visible.
                old = now[track][1]
                gone = vacated(old[~inside(old,b)],self.pose[target],
                               self.labels[target].numpy(),self.masks[target].numpy())
                if len(gone):
                    yield track,c,status,'vacated',gone


@torch.no_grad()
def replay(path,args,pack,ids):
    from tools.eval import transport_kernel as old_kernel
    from tools.eval import path_kernel
    from tools.eval.forecast_paths import PathHead, observations, check_inputs, VISIBILITY_METHODS
    from tools.eval.forecast_semantic_risk import Head
    exp = json.loads((args.paths/(path.stem+'.json')).read_text())
    ref = json.loads((args.reference/(path.stem+'.json')).read_text()) if args.reference else None
    check_inputs(exp,pack)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if any(m['sha256']!=digest or m['fold']!=5 or
           set(m['train_scenes']) & set(tr.bench.FULL_VAL_MINI) for m in (ref,exp) if m is not None):
        raise ValueError('Mismatched model or split')
    model = tr.bench.RealV7BenchModel(exp['model'],pack['depth_w'],pack['depth_b'])
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.eval().cuda()
    heads = {name:path_kernel.prepare(PathHead.restore(name,data).eval().cuda())
             for name,data in exp['routes'].items()}
    if ref is None:
        read_rays = bool(set(heads).intersection(VISIBILITY_METHODS))
        for j,obs,delta in observations(model,pack,ids,exp.get('ego','inertia'),read_rays):
            first = not j or pack['scenes'][ids[j]]!=pack['scenes'][ids[j-1]]
            yield j, {m:path_kernel.predict(obs,delta,cfg,first).cpu().numpy()
                      for m,cfg in heads.items()}
        return
    if exp.get('ego','inertia')!='inertia':
        raise ValueError('The optional legacy reference uses constant ego increments')
    params = ref['routes']['calibrated']
    weights = old_kernel.prepare(Head(torch.tensor(params['weights']),False).cuda())
    risks = torch.tensor([params['bias'],params['conflict']],device='cuda')
    length = 0
    for j,frames,poses in tr.stream(model,pack,ids,range(len(ids))):
        i = ids[j]
        length = 1 if j==0 or pack['scenes'][i]!=pack['scenes'][ids[j-1]] else min(3,length+1)
        pred = {m:path_kernel.predict(frames[1:],poses[-1],cfg,length==1)
                for m,cfg in heads.items()}
        pred['calibrated'] = old_kernel.predict(frames,poses,weights,length,risks)
        yield j, {m:p.cpu().numpy() for m,p in pred.items()}


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,_,ids,labels,masks = tr.bench.load_mini(args.cache,5)
    scenes,anchors = tr.fc.chronology(pack,ids)
    strata = Strata(pack,ids,labels,masks)
    args.out.mkdir(parents=True,exist_ok=False)
    totals = defaultdict(lambda:np.zeros(5,dtype=float))
    with gzip.GzipFile(filename=str(args.out/'instances.csv.gz'),mode='xb',mtime=0) as buf, \
            io.TextIOWrapper(buf,newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['seed','method','scene','anchor','target','step','track','class','attribute',
                    'subset','voxels','same_class','nonfree'])
        for path in args.checkpoints:
            tr.bench.verify_fold(path,5)
            seed = int(path.stem.rsplit('_',1)[1])
            cms = defaultdict(lambda:np.zeros((18,18),dtype=np.int64))
            for j,preds in replay(path,args,pack,ids):
                for k in range(5 if j in anchors else 1):
                    a,t = ids[j],ids[j+k]
                    groups = list(strata.subsets(a,t))
                    gt = labels[t].numpy().ravel()
                    keep = masks[t].numpy().ravel() & (gt<18)
                    ref = gt[keep].astype(np.int32)*18
                    for name,p in preds.items():
                        pred = p[k].ravel()
                        cms[name,k] += np.bincount(ref+pred[keep],minlength=324).reshape(18,18)
                        for track,c,status,region,ix in groups:
                            x = pred[ix]
                            hit,occ = (x==c).sum(),(x!=17).sum()
                            w.writerow([seed,name,scenes[j],a,t,k,track,c,status,region,len(x),hit,occ])
                            totals[seed,name,k,c,status,region] += [1,len(x),hit,occ,hit/len(x)]
            for root in (args.reference,args.paths):
                if root is None:
                    continue
                with (root/'metrics.csv').open() as fref:
                    for r in csv.DictReader(fref):
                        m,k = r['method'],int(2*float(r['seconds']))
                        if (int(r['seed'])!=seed or (m,k) not in cms
                                or r['scene']!=('all' if k else 'full_3d')):
                            continue
                        score = tr.fc.metrics(cms[m,k])['miou17']
                        if abs(score-float(r['miou17']))>.001:
                            raise ValueError(f'Replay mismatch for {seed} {m} {k}')
            print('Verified',path.stem,flush=True)
    with (args.out/'motion.csv').open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','method','seconds','class','attribute','subset','boxes','voxels',
                         'same_class_pct','nonfree_pct','box_avg_same_class_pct'])
        for (seed,name,k,c,status,region),(boxes,n,hit,occ,avg) in sorted(totals.items()):
            writer.writerow([seed,name,.5*k,c,status,region,int(boxes),int(n),100*hit/n,100*occ/n,100*avg/boxes])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints',nargs='+',type=Path)
    ap.add_argument('--cache',type=Path,default=tr.bench.CACHE_FILE)
    ap.add_argument('--paths',type=Path,required=True)
    ap.add_argument('--reference',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())
