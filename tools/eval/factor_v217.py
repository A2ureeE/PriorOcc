"""Matched mass and location interventions on the six training scenes' v211 features only."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v217 as run, quick_v217 as quick

low,prior,space,require = run.low,run.prior,run.space,run.require
MODES = ('native','top2','other','all_scale','all_restore','low_scale','low_restore',
         'group_scale','ray_scale','ray_restore','trim_ground','trim_other','trim_near','trim_far',
         'fix_ground','fix_other','wrong_other','row_other','other2')
RANGES = (10.,20.,40.)


def fraction(a,b):
    """Return one only for an empty denominator. Unchanged a=b=0 has no support to scale."""
    return torch.where(b>0,a/b.clamp_min(torch.finfo(b.dtype).tiny),1.)


def near(column):
    x = column%200+.5-100
    y = column//200+.5-100
    return x.square()+y.square()<50**2


class Projection(NamedTuple):
    inside_factor: torch.Tensor
    low_weights: torch.Tensor


class Case:
    """Compare global, group and ray mass effects to sparse support on the same frame."""
    def __init__(self,xyz,p,v,semantic,row):
        self.a = low.Audit(xyz,p,v,semantic,row)
        a = self.a
        depth,rays,columns = a.below[:3]
        self.rays = rays
        self.geometric = p.flatten()[a.inside.depth].sum()
        self.original = p.flatten()[depth]
        self.ground = semantic.flatten()[rays] >= .5
        self.near = near(columns)
        self.row = row.expand_as(semantic).flatten()[rays] >= .5
        self.wrong = semantic.roll(semantic.size(-1)//2,-1).flatten()[rays] >= .5
        top,keep = low.prune(a.plan,'top2')
        normalized,_ = low.prune(a.plan,'two')
        self.adjusted = normalized.flatten()[depth]
        self.top = top.flatten()[depth]
        self.keep = keep.flatten()[depth]
        old,new = self.original.sum(), self.top.sum()
        self.bulk = fraction(self.geometric+new,self.geometric+old)
        self.single = fraction(new,old)
        self.ratio = fraction(low.matrix(top).sum(1),a.plan.total)[rays]
        self.group = torch.where(self.ground,
            fraction((self.top*self.ground).sum(),(self.original*self.ground).sum()),
            fraction((self.top*(~self.ground)).sum(),(self.original*(~self.ground)).sum()))
        self.one = old.new_ones(())

    def policy(self,mode):
        p,t,g,k = self.original,self.top,self.ground,self.one
        if mode=='native':
            return Projection(k,p)
        if mode=='top2':
            return Projection(k,t)
        if mode=='other':
            return Projection(k,p*(~g))
        if mode=='all_scale':
            return Projection(self.bulk,p*self.bulk)
        if mode=='all_restore':
            return Projection(1./self.bulk,t/self.bulk)
        if mode=='low_scale':
            return Projection(k,p*self.single)
        if mode=='low_restore':
            return Projection(k,t/self.single)
        if mode=='group_scale':
            return Projection(k,p*self.group)
        if mode=='ray_scale':
            return Projection(k,p*self.ratio)
        if mode=='ray_restore':
            return Projection(k,t/self.ratio)
        if mode in ('trim_ground','trim_other','trim_near','trim_far'):
            trim = dict(trim_ground=g,trim_other=~g,trim_near=self.near,trim_far=~self.near)[mode]
            return Projection(k,torch.where(trim,t,p))
        if mode in ('fix_ground','fix_other'):
            return Projection(k,torch.where(g if mode=='fix_ground' else ~g,self.adjusted,t))
        if mode=='wrong_other':
            return Projection(k,p*(~self.wrong))
        if mode=='row_other':
            return Projection(k,p*(~self.row))
        if mode=='other2':
            return Projection(k,t*(~g))
        raise ValueError('Unsupported control')

    def bev(self,mode,projection):
        a = self.a
        if mode=='native':
            return a.native
        if mode=='all_scale':
            return a.native*self.bulk
        if mode=='low_scale':
            return a.base+self.single*a.tail
        weight = torch.zeros_like(a.p,memory_format=torch.contiguous_format)
        weight.flatten()[a.below.depth] = projection.low_weights
        return projection.inside_factor*a.base+space.pool(a.below,weight,a.visual)

    def describe(self,projection):
        mass = projection.low_weights
        return torch.stack([self.geometric*projection.inside_factor,mass.sum(),
                            (mass*self.ground).sum(),(mass*(~self.ground)).sum(),
                            (mass*self.near).sum(),(mass*(~self.near)).sum(),
                            (mass>0).sum(),projection.inside_factor])


def checks(records,modes):
    require(np.isfinite(records).all() and (records>=0).all(),'Nonfinite projection mass')
    r = dict(zip(modes,records))
    require(np.allclose(records[:,1],records[:,2]+records[:,3],rtol=2.e-6) and
            np.allclose(records[:,1],records[:,4]+records[:,5],rtol=2.e-6),'Invalid partitions')
    for dest,names in [('native',('all_restore','low_restore','ray_restore')),
                       ('top2',('all_scale','low_scale','group_scale','ray_scale'))]:
        for name in names:
            if name in r:
                require(np.isclose(r[name][:2].sum(),r[dest][:2].sum(),rtol=2.e-6),'Accepted mass changed')
                if not name.startswith('all'):
                    require(np.isclose(r[name][1],r[dest][1],rtol=2.e-6),'Low mass changed')
    for left,right in [('trim_ground','trim_other'),('trim_near','trim_far')]:
        if {left,right} <= set(r):
            require(np.allclose(r[left][:6]+r[right][:6],r['native'][:6]+r['top2'][:6],rtol=2.e-6),
                    'Asymmetric sparse supports')
    return r


@lru_cache(maxsize=2)
def distances(shape):
    x,y,z = shape
    r = np.hypot((np.arange(x)[:,None]-.5*(x-1))*.4,(np.arange(y)[None]-.5*(y-1))*.4)
    return np.repeat(np.searchsorted(RANGES,r,side='right').ravel().astype(np.int32),z)


def ranged(predictions,targets,motion):
    """Bin by destination distance in each frame, holding the masks and rigid motion fixed."""
    n = len(predictions)
    radii = distances(tuple(targets[0][0].shape))
    groups = len(RANGES)+1
    counts = np.zeros((n,5,groups,18,18),np.int32)
    unseen = np.zeros((n,4,18,18),np.int32)
    old = targets[0][1].ravel()
    for h,(gt,mask) in enumerate(targets):
        dest,src = run.source_indices(gt.shape,mask & (gt < 18),motion[h] if h else None)
        joint = gt.ravel()[dest].astype(np.int32)*18
        region = radii[dest]*324
        invalid = src < 0
        missing = ~invalid & ~old[src]
        for i,p in enumerate(predictions):
            guessed = p.ravel()[src]
            guessed[invalid] = 17
            bins = guessed+joint
            counts[i,h] = np.bincount(bins+region,minlength=groups*324).reshape(groups,18,18)
            if h:
                unseen[i,h-1] = np.bincount(bins[missing],minlength=324).reshape(18,18)
    return counts,unseen


@torch.inference_mode()
def main(args):
    require(not args.out.exists() and args.modes[:2]==['native','top2'] and
            len(set(args.modes))==len(args.modes),'Expected native and top2 first and a fresh output')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    ds,table,fpn,identity,model,weights,rows = run.inputs(args)
    order = run.samples(ds,args.per_scene)
    targets = lru_cache(maxsize=5)(ds._target)
    counts,unknown,details = [],[],[]
    regional = defaultdict(lambda:np.zeros((len(args.modes),5,len(RANGES)+1,18,18),np.int64))
    maximum = defaultdict(float)
    started = time.perf_counter()
    for pos,j in enumerate(order):
        t,scene = ds.indices[j],ds.scenes[j]
        xyz,p,x,g,row = run.observation(table,fpn,identity,model,weights,rows,ds,t,args.clock)
        case = Case(xyz,p,x,g,row)
        predictions, stats = [],[]
        for mode in args.modes:
            policy = case.policy(mode)
            bev = case.bev(mode,policy)
            if mode in quick.MODES and pos==0:
                direct = quick.project(xyz,p,x,mode,g)
                diff = (bev-direct).abs().max()/bev.abs().max().clamp_min(1.)
                require(diff<.001,'Different fast path')
                maximum[mode] = float(diff)
                del direct
            logits = model.spatial(bev)[0]
            output = torch.where(torch.isfinite(logits).all(-1),logits.argmax(-1).byte(),255)
            predictions.append(output)
            stats.append(case.describe(policy))
            del logits,bev,policy
        arr = torch.stack(stats).cpu().numpy()
        for name,value in checks(arr,args.modes).items():
            keys = ('physical','low','ground','other','near','far','positive','scale')
            details.append(dict(scene=scene,frame=t,mode=name,**dict(zip(keys,map(float,value)))))
        current = torch.stack(predictions).cpu().numpy()
        require(current.max()<18 and len(set(table['scenes'][t-2:t+5]))==1,'Invalid logits or window')
        path = run.ego_motion.predict(table['prev2cur'][t],table['gaps'][t],'acceleration')
        expected = [targets(t+h) for h in range(5)]
        partial,hidden = ranged(current,expected,path)
        regional[scene] += partial
        counts.append(partial.sum(2,dtype=np.int32))
        unknown.append(hidden)
        del case,stats,predictions
        if pos==0 or (pos+1)%20==0:
            print(pos+1,len(order),scene,round(time.perf_counter()-started,2),flush=True)
    args.out.mkdir(parents=True)
    counts,unknown = np.stack(counts),np.stack(unknown)
    scenes = [ds.scenes[j] for j in order]
    scores = run.summarize(counts,scenes,args.modes,'all')+run.summarize(unknown,scenes,args.modes,'unseen_now')
    run.save(args.out/'scores.csv',scores)
    run.save(args.out/'features.csv',details)
    np.savez_compressed(args.out/'counts.npz',counts=counts,unseen=unknown,
                        scenes=np.asarray(scenes),tokens=np.array(ds.tokens)[order],modes=np.array(args.modes),
                        region=np.stack([regional[k] for k in sorted(regional)]),
                        region_scenes=np.asarray(sorted(regional)),ranges=RANGES)
    report = dict(identity=identity,indices=order,frames=len(order),modes=args.modes,clock=args.clock,
                  device=args.device,torch=str(torch.__version__),features_only=False,maximum=maximum,
                  counts=run.reg.digest(args.out/'counts.npz'),scores=run.reg.digest(args.out/'scores.csv'))
    files = [Path(__file__),args.prior/'summary.json',args.out/'features.csv',Path(run.stream.JOINT)]
    files.extend(Path(m.__file__) for m in (run,low,quick,space,prior,prior.cache,run.ref,
                                            run.ego_motion,run.forecast))
    report.update(sha256={f.name:run.reg.digest(f) for f in files})
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print([(v['mode'],round(v['mIoU_now'],3),round(v['mIoU_avg'],3),round(v['ped_now'],3))
           for v in scores if v['subset']=='all' and v['split']=='total'])


if __name__=='__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--prior',type=Path,default=prior.OUTPUT)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--clock',choices=('lidar','public'),default='lidar')
    parser.add_argument('--per-scene',type=int,default=0)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=list(MODES))
    main(parser.parse_args())
