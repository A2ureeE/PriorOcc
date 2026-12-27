"""Training-only source and destination audit of the two highest retained low masses."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import evaluate_v217 as run, quick_v217 as quick

low,space,geom,require = run.low,run.space,run.prior.geom,run.require


def first_two(z):
    """A geometry-only control on actual outward rays, with the first retained pair untouched."""
    if z.ndim!=4 or z.size(1)<2:
        raise ValueError('Expected a height per sample')
    below = z < -1.
    return torch.cat([below[:,:2],below[:,2:] & ~below[:,:-2]],1)


def front_project(xyz,p,v):
    """Optional counterexample with no data-dependent sorting or prior classifier."""
    z = xyz[...,2]
    keep = (z>=-1.) | first_two(z)
    return space.pool(space.locations(xyz,keep=keep),p,v)


def views(xyz,p,v):
    active = low.lower(xyz)
    _,mask = low.prune(low.layout(p,v,active),'top2')
    direct = quick.choose(active,active,p,'top2',None)
    front = first_two(xyz[...,2]) & active
    # Cameras are inside the x-y box, and above the floor. Check the implied support on every ray.
    require(torch.equal(front,active & (active.cumsum(1)<=2)) and
            torch.equal(mask.sum(1),front.sum(1)), 'The geometric pair missed a valid early bin')
    require(torch.equal(direct.sum(1),mask.sum(1)) and
            torch.allclose((direct*p).sum(1),(mask*p).sum(1),rtol=1.e-6,atol=1.e-8),'Direct rank mismatch')
    return active,mask,direct,front


def mass_table(xyz,p,x,g,row):
    active,top,direct,front = views(xyz,p,x)
    flat = low.matrix(active)
    r,d = torch.nonzero(flat,as_tuple=True)
    first = torch.where(flat,torch.arange(p.size(1))[None],p.size(1)).amin(1)
    offset = (d-first[r]).numpy()
    xy = ((low.matrix(xyz[...,0])[r,d]+40.)/.4).long()*200
    xy += ((low.matrix(xyz[...,1])[r,d]+40.)/.4).long()
    z = low.matrix(xyz[...,2])[r,d].numpy()
    rid = r.numpy()
    def select(a):
        return low.matrix(a)[r,d].numpy()
    m = select(p).astype(np.float64)
    chosen = select(top)
    first = select(front)
    tied = select(top^direct)
    prior = g.flatten()[r].numpy()>=.5
    row_only = row.expand_as(g).flatten()[r].numpy()>=.5
    terms = dict(n=np.ones(len(m)),mass=m,top_slots=chosen,top_mass=m*chosen,
                 front_slots=first,front_mass=m*first,common_slots=first&chosen,common_mass=m*first*chosen,
                 tied=tied,tie_mass=m*tied,near_surface=m*(z>=-1.4),top_near=m*(z>=-1.4)*chosen,
                 readout_ground=m*prior,row_ground=m*row_only,top_ground=m*chosen*prior)
    return terms,rid,xy.numpy(),offset


def record(table,key,index,labels,fields):
    require(index.min()>=0 and index.max()<len(labels),'Invalid group id')
    for name,weights in fields.items():
        grouped = np.bincount(index,weights=weights,minlength=len(labels))
        for label,v in zip(labels,grouped):
            table[key,label][name] += v


def annotate(table,fields,rays,xy,offset,labels,gt,mask):
    record(table,'surface',labels[rays].astype(np.int64)+2,['masked','absent',*geom.CATEGORIES],fields)
    surf = geom.groups(labels)
    for name in ('visible','ground','dynamic','all'):
        chosen = surf[name][rays]
        for k,value in fields.items():
            table['surface',name][k] += float(value[chosen].sum())
    destination = geom.destinations(gt,mask)
    names = [k for k in destination if k!='all']
    flags = np.stack([destination[k] for k in names])
    require((flags.sum(0)==1).all(),'Non-exclusive target columns')
    record(table,'column',flags.argmax(0)[xy],names,fields)
    for k,code in (('pedestrian',7),('car',4)):
        inside = ((gt==code)&mask).reshape(-1,16).any(1)[xy]
        for name,value in fields.items():
            table['column',k][name] += float(value[inside].sum())
    # Relative to the first accepted low location on this ray, in 0.5 metre camera Z bins.
    record(table,'offset',np.searchsorted([1,2,4,8,16],offset,side='right'),
           ('0','1','2-3','4-7','8-15','16+'),fields)


def rows(tables):
    for split,values in sorted(tables.items()):
        total = values['surface','all']
        for (group,name),r in sorted(values.items()):
            def share(a,b):
                return 100.*a/b if b else None
            yield dict(split=split,group=group,name=name,**r,
                       native_pct=share(r['mass'],total['mass']),
                       top_pct=share(r['top_mass'],total['top_mass']),
                       rejected_pct=share(r['mass']-r['top_mass'],total['mass']-total['top_mass']),
                       top_recall=share(r['top_mass'],r['mass']),
                       top_from_front=share(r['common_mass'],r['top_mass']),
                       front_recall=share(r['front_mass'],r['mass']))


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Expected a new output directory')
    torch.set_num_threads(1)
    ds,table,fpn,info,model,weights,rows_prior = run.inputs(args)
    totals = defaultdict(lambda:defaultdict(Counter))
    for j,t in enumerate(ds.indices):
        xyz,p,x,g,row = run.observation(table,fpn,info,model,weights,rows_prior,ds,t,'lidar')
        source = mass_table(xyz,p,x,g,row)
        # Training labels only annotate the completed decisions. They never enter the projector.
        gt,mask = ds.targets(j)
        pose = torch.from_numpy(table['lidar'][t])
        geometry = geom.Geometry('lidar',xyz,pose,1.,True)
        visible = geom.first(geometry,geom.flatten(xyz),gt,mask)
        annotate(totals[ds.scenes[j]],*source,visible.cls,gt,mask)
        if (j+1)%32==0:
            print(j+1,len(ds.indices),flush=True)
    for name in ds.ordered_scenes:
        for group,value in totals[name].items():
            totals['total'][group].update(value)
    result = list(rows(totals))
    args.out.mkdir(parents=True)
    file = args.out/'landing.csv'
    run.save(file,result)
    sources = [Path(__file__),file,args.prior/'summary.json']
    sources.extend(Path(m.__file__) for m in (run,run.prior,low,space,geom,quick))
    report = dict(identity=info,frames=len(ds.indices),clock='lidar',device='cpu',
                  sha256={f.name:run.reg.digest(f) for f in sources})
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
    print(totals['total']['surface','all'])


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--prior',type=Path,default=run.prior.OUTPUT)
    parser.add_argument('--out',type=Path,required=True)
    parser.set_defaults(device='cpu')
    main(parser.parse_args())
