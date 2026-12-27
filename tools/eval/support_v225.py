"""Separate label visibility, depth alignment and imbalance in train-only v221 role targets."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import targets_v221 as target, prior_v217 as prior

require,digest = prior.require,prior.reg.digest
MOVING = np.zeros(256,bool)
MOVING[list(target.o.MOVABLE)] = True


def save(path,records):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(records[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def inputs(root):
    torch.set_num_threads(1)
    ds,table,images,identity = prior.load_training(root)
    (p,y,valid),report = target.load(SimpleNamespace(name='train',geometry=table))
    require(report['training_only'] and report['camera_clock']=='lidar' and
            report['source']==identity['origin'] and len(ds.infos)==len(y)==242 and
            len(set(identity['fold'].values()))==4,'v211 and v221 do not share the training split')
    identity.update(rays=digest(target.REPORT),labels=report['sha'])
    return SimpleNamespace(ds=ds,table=table,images=images,identity=identity,target=report,
                           p=p.numpy(),y=y.numpy(),valid=valid.numpy())


def frame(data,t):
    k,pose = (torch.from_numpy(data.table[name][t:t+1]) for name in ('K','lidar'))
    xyz = target.space.frustum(k,pose)
    valid,p,y = data.valid[t],data.p[t],data.y[t]
    require(np.isfinite(p).all() and (p>=0.).all() and
            np.allclose(p.sum(1),1.,rtol=1.e-5,atol=1.e-6),'Invalid depth distribution')
    index,check = target.cell_indices(xyz)
    require(np.array_equal(target.o.flatten(check).numpy(),valid),'Different physical support')
    return xyz,target.o.flatten(index).numpy(),p,y,valid


def truth(ds,t,index,valid,y):
    gt,mask = ds._target(t)
    labels = np.where(valid,gt.ravel()[index],255)
    seen = valid & mask.ravel()[index]
    require(np.array_equal(np.where(seen & (labels<17),labels,255),y),'Changed occupied labels')
    return labels,seen


def role(y):
    positive = MOVING[y]
    negative = (y<17)&~positive
    return positive,negative,positive.any(1)&negative.any(1)


def masses(p,m,s):
    return (p*m).sum(1,dtype=np.float64),(p*s).sum(1,dtype=np.float64)


def distances(m):
    """Unsigned depth-bin distance to the closest labelled depth, without circular wrap."""
    h = m.shape[1]
    d = np.arange(h,dtype=np.int32)[None]
    prev = np.maximum.accumulate(np.where(m,d,-h),axis=1)
    nxt = np.minimum.accumulate(np.where(m,d,2*h)[:,::-1],axis=1)[:,::-1]
    return np.minimum(d-prev,nxt-d)


def tolerant(p,valid,dm,ds,k):
    """Diagnostic dilation. Two equally close, different labels divide a location equally."""
    use = valid & (np.minimum(dm,ds)<=k)
    a = (dm<ds).astype(np.float32)+.5*(dm==ds)
    am,bm = masses(p*use,a,1.-a)
    return np.minimum(am,bm),am+bm


def shift(x,offset):
    """Inspect mass at an offset from a labelled depth. No boundary wraparound."""
    y = np.zeros_like(x)
    if offset>0:
        y[:,:-offset] = x[:,offset:]
    elif offset<0:
        y[:,-offset:] = x[:,:offset]
    else:
        y[:] = x
    return y


def observations(p,y,valid,labels,seen):
    m,s,mix = role(y)
    u,v,allmix = role(labels)
    mm,ss = masses(p,m,s)
    um,us = masses(p,u,v)
    def weight(mask):
        return (p*mask).sum(1,dtype=np.float64)
    physical = weight(valid)
    valid_count = valid.sum(1)
    mc,sc = m.sum(1),s.sum(1)
    occ = mm+ss
    root_m,root_s = masses(np.sqrt(p),m,s)
    share = root_m/np.maximum(1.e-30,root_m+root_s)
    raw = dict(rays=np.ones(len(p),np.int64),mixed=mix,all_mixed=allmix,
               balanced=(share>.1)&(share<.9),visible=(m|s).any(1),sites=mc+sc,
               physical=physical,observed=occ,minor=np.minimum(mm,ss),mobile=mm,other=ss,
               raw_occ=um+us,raw_minor=np.minimum(um,us),
               hidden_occupied=weight(valid&~seen&(labels<17)),
               hidden_empty=weight(valid&~seen&(labels==17)),
               visible_empty=weight(seen&(labels==17)),invalid_label=weight(valid&(labels>17)),
               flat_physical=physical*np.minimum(mc,sc)/np.maximum(1,valid_count),
               flat_occupied=occ*np.minimum(mc,sc)/np.maximum(1,mc+sc),
               recoverable_half=np.where(mix,occ*.5,0.))
    require(np.allclose(raw['physical'],occ+raw['hidden_occupied']+raw['visible_empty']+
                        raw['hidden_empty']+raw['invalid_label'],atol=1.e-6),'Missing physical mass')
    selected = np.flatnonzero(mix)
    fields = {k:a[selected] for k,a in raw.items()}
    p,valid,m,s = (a[selected] for a in (p,valid,m,s))
    mm,ss = mm[selected],ss[selected]
    dm,ds = distances(m),distances(s)
    peak = np.where(valid,p,-1.).argmax(1)
    rows = np.arange(len(peak))
    minor = np.where((mm<ss)[:,None],m,s)
    delta = np.where(minor,np.abs(np.arange(p.shape[1])[None]-peak[:,None]),p.shape[1])
    pos = delta.argmin(1)
    rel = peak-pos
    mv,sv = m.argmax(1),s.argmax(1)
    im = np.where(m,p,-1).argmax(1)
    ib = np.where(s,p,-1).argmax(1)
    fields.update(mobile_nearest=mv<sv,mobile_strongest=im<ib,minor_mobile=mm<ss,
                  max_invalid=~valid[rows,p.argmax(1)],max_mover=m[rows,peak],max_static=s[rows,peak],
                  max_unseen=~seen[selected][rows,peak],
                  max_free=seen[selected][rows,peak]&(labels[selected][rows,peak]==17),
                  peak_at_minor=rel==0,peak_short=rel<0,peak_long=rel>0,
                  peak_near_minor=np.abs(rel)<=1,peak_hits_any=np.minimum(dm,ds)[rows,peak]<=1,
                  both_near_peak=np.maximum(dm,ds)[rows,peak]<=1)
    ranked = np.argpartition(np.where(valid,-p,1.),1,axis=1)[:,:2]
    fields['both_top2'] = m[rows[:,None],ranked].any(1)&s[rows[:,None],ranked].any(1)
    for k in (1,2,4):
        fields['tol_minor'+str(k)],fields['tol_mass'+str(k)] = tolerant(p,valid,dm,ds,k)
    for k in (-2,-1,1,2):
        tag = ('long' if k>0 else 'short')+str(abs(k))
        a,b = masses(shift(p*valid,k),m,s)
        fields[tag+'_minor'] = np.minimum(a,b)
        fields[tag+'_mass'] = a+b
    # Interleaving can make any single, ray-wise near/far orientation incorrect.
    pure_near = (m.shape[1]-1-m[:,::-1].argmax(1))<sv
    pure_far = (s.shape[1]-1-s[:,::-1].argmax(1))<mv
    bands = dict(mixed=np.ones(len(selected),bool),near=pure_near,far=pure_far,
                 interleaved=~pure_near&~pure_far,balanced=fields['balanced'],
                 car_ground=(y[selected]==4).any(1)&((y[selected]>=11)&(y[selected]<=14)).any(1),
                 pedestrian=(y[selected]==7).any(1))
    return raw,fields,bands


def compress(fields,keep=None):
    return Counter({k:float((x if keep is None else x[keep]).sum(dtype=np.float64))
                    for k,x in fields.items()})


def compare(source,values):
    for key,name in [('rays','rays'),('mixed','mobile_static'),('sites','occupied_sites'),
                     ('visible','visible'),('balanced','balanced_roles'),('physical','total_mass'),
                     ('observed','observed_mass'),('minor','minority_observed_mass')]:
        require(np.isclose(values[key],source[name],atol=.001,rtol=2.e-6),
                'Training role counts differ for '+key)


@torch.inference_mode()
def main(root,out):
    require(not out.exists(),'Use a fresh output')
    data = inputs(root)
    tables = defaultdict(Counter)
    for t,scene in enumerate(data.table['scenes']):
        xyz,index,p,y,valid = frame(data,t)
        raw,fields,bands = observations(p,y,valid,*truth(data.ds,t,index,valid,y))
        compact = {'all':compress(raw),**{name:compress(fields,keep) for name,keep in bands.items()}}
        fold = data.identity['fold'][scene]
        for split in ('total','log'+str(fold),str(scene)):
            for name,value in compact.items():
                tables[split,name].update(value)
        if (t+1)%40==0:
            print(t+1,tables['total','mixed']['rays'],flush=True)
    compare(data.target['totals'],tables['total','all'])
    require(np.isclose(data.target['totals']['mixed_ray_mass'],tables['total','mixed']['physical'],
                       rtol=2.e-6),'Changed mixed-ray support')
    out.mkdir(parents=True)
    for name in ('all','mixed'):
        records = [dict(split=split,group=group,**stats) for (split,group),stats in sorted(tables.items())
                   if (group=='all')==(name=='all')]
        save(out/(name+'.csv'),records)
    files = [Path(__file__),Path(target.__file__),Path(prior.__file__),*out.glob('*.csv')]
    meta = dict(identity=data.identity,scenes=sorted(data.identity['fold']),frames=len(data.y),
                sha256={f.name:digest(f) for f in files})
    (out/'summary.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
    print(dict(tables['total','mixed']))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    cli = parser.parse_args()
    main(cli.root,cli.out)
