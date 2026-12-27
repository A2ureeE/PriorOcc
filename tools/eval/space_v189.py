"""What class and distance information does the existing camera projection discard?

Only six mini training scenes. No fitting or tuning on the usual four development
scenes. The three night scenes share a driving log and must leave together.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import rgb_archive as ar

GROUPS = (('0061',),('0655',),('0757',),('1077','1094','1100'))
SCENES = ['scene-'+s for g in GROUPS for s in g]
MODES = dict(context=(0,64),depth=(64,152),used=(0,152),unused=(152,256),
             image=(0,256),image_row=(0,512))


def basis(weights):
    """Nested predictor spaces with no differences from rescaling filter rows."""
    if weights.shape!=(152,256,1,1):
        raise ValueError('Expected FlashOcc 88 + 64 projection')
    rows = torch.cat([weights[88:],weights[:88]]).double().reshape(152,256)
    u,r = torch.linalg.qr(rows.T,mode='complete')
    if r.diagonal().abs().min()<1.e-6:
        raise ValueError('Singular projection')
    torch.testing.assert_close(rows@u[:,152:],torch.zeros(152,104,dtype=u.dtype),atol=1.e-10,rtol=0)
    return u.float()


def labels(c,d):
    """Per-cell conditional class totals and centred signed depth-class moment."""
    if c.shape!=d.shape or c.shape[0]!=4 or (c<-1).any() or (c>=17).any():
        raise ValueError('Expected four quadrant hits, -1 for no supervision')
    valid = c>=0
    count = valid.sum(0).clamp_min(1)
    w = valid.float()/count
    distance = d.float()/87
    centred = distance-(distance*w).sum(0,keepdim=True)
    def hist(v):
        return v.new_zeros(17,v.shape[1]).scatter_add_(0,c.clamp_min(0),w*v).T
    target = hist(torch.ones_like(w))
    association = hist(centred)
    association[(target>0).sum(1)<2] = 0
    return torch.cat([target,association],1),valid.any(0)


def sample(pack,i,table,rotation):
    t = table.rows[i]
    fp = pack['feats'][i].float().movedim(1,-1)
    feat = fp@rotation
    row = (feat.sum(2,keepdim=True)-feat)/(feat.size(2)-1)
    pts = ar.adapter.frustum(t['s2e'][None,-1],t['K'][None,-1],'cpu')
    q,_,(d,c) = ar.b.surface.surface_targets(pts,t['gt'][0],t['mask'][0].bool(),ar.b.GRID_CFG,return_hits=True)
    y,ok = labels(c,d)
    torch.testing.assert_close(q.movedim(1,-1).reshape(-1,17),y[:,:17])
    x = torch.cat([feat,row],-1).reshape(-1,512)
    return x[ok],y[ok]


def regressor(cross,n,layout,reg):
    """Uniform shrinkage per orthonormal camera coordinate, centred with training means."""
    lo,hi = layout
    idx = torch.arange(lo,hi)
    x = cross[idx,-1]/n
    y = cross[-35:-1,-1]/n
    xtx = cross[lo:hi,lo:hi]/n-x[:,None]*x
    xty = cross[lo:hi,-35:-1]/n-x[:,None]*y
    beta = torch.linalg.solve(xtx+torch.eye(len(x))*reg,xty)
    return beta.float(),(y-x@beta).float()


def simplex(v):
    """Euclidean projection for probability scoring of an unconstrained linear fit."""
    a = v.sort(-1,descending=True).values
    b = (a.cumsum(-1)-1)/torch.arange(1,v.size(1)+1,device=v.device)
    return (v-b.amax(1,keepdim=True)).clamp_min(0.)


def score(y,estimate):
    q,truth = y.split(17,1)
    pred,moment = estimate.split(17,1)
    p = simplex(pred)
    mixed = (q>0).sum(1)>1
    groups = dict(all=torch.ones(len(q),dtype=torch.bool),mixed=mixed,pure=~mixed,
                  pedestrian=q[:,7]>0,car=q[:,4]>0,bicycle=q[:,2]>0,truck=q[:,10]>0,
                  cone=q[:,8]>0,dynamic=q[:,[2,3,4,5,6,7,9,10]].sum(1)>0)
    e = (q-p).square().sum(1).double()
    err = (q-pred).square().sum(1).double()
    hit = q.gather(1,p.argmax(1,keepdim=True)).flatten().double()
    a = (truth-moment).square().sum(1).double()
    base = truth.square().sum(1).double()
    return {g:dict(n=int(mask.sum()),brier_sum=float(e[mask].sum()),raw_sum=float(err[mask].sum()),
                   correct_mass=float(hit[mask].sum()),association_error=float(a[mask].sum()),
                   association_zero=float(base[mask].sum())) for g,mask in groups.items()}


def main(opts):
    if torch.cuda.is_available() or opts.out.exists():
        raise ValueError('Require a CPU run and a new destination')
    torch.set_num_threads(1)
    pack = ar.b.input_cache(ar.BASE,mmap=True)
    data = ar.Windows(pack,'train')
    if set(pack['scenes'][i] for i in data.ids)!=set(SCENES) or len(data.ids)!=206:
        raise ValueError('Changed supervised training support')
    with np.load(ar.BACKBONE,allow_pickle=False) as state:
        torch.testing.assert_close(pack['depth_w'],torch.from_numpy(state['depth_w']),atol=0,rtol=0)
    rot = basis(pack['depth_w'])
    moments,records,sizes = {},[],{}
    opts.work.mkdir(parents=True,exist_ok=False)
    for scene in SCENES:
        ids = [i for i in data.ids if pack['scenes'][i]==scene]
        x,y = [torch.cat(v) for v in zip(*(sample(pack,i,data,rot) for i in ids))]
        if not x.isfinite().all() or not y.isfinite().all():
            raise ValueError('Invalid samples')
        z = torch.cat([x,y,torch.ones(len(x),1)],1).double()
        moments[scene] = z.T@z
        sizes[scene] = len(x)
        torch.save((x,y),opts.work/f'{scene}.pt')
        print(scene,len(ids),len(x),flush=True)
        del z,x,y
    for group in GROUPS:
        held = ['scene-'+k for k in group]
        fit = [s for s in SCENES if s not in held]
        cross = sum(moments[s] for s in fit)
        n = sum(sizes[s] for s in fit)
        mean = cross[:256,-1]/n
        scale = (cross[:256,:256].trace()/n-mean.square().sum())/256
        for scene in held:
            x,y = torch.load(opts.work/f'{scene}.pt',map_location='cpu',mmap=True,weights_only=True)
            for block in (.001,.01,.1):
                for arm,(lo,hi) in MODES.items():
                    beta,bias = regressor(cross,n,(lo,hi),float(block*scale))
                    pred = x[:,lo:hi]@beta+bias
                    for subset,v in score(y,pred).items():
                        records.append(dict(scene=scene,held='|'.join(held),fit='|'.join(fit),arm=arm,
                                            relative_penalty=block,subset=subset,**v))
            print('Evaluated',scene,flush=True)
    opts.out.mkdir(parents=True,exist_ok=False)
    with (opts.out/'scores.csv').open('x',newline='') as f:
        w = csv.DictWriter(f,list(records[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(records)
    meta = dict(training_only=True,sizes=sizes,features=ar.digest(ar.BASE),backbone=ar.digest(ar.BACKBONE),
                windows=ar.digest(ar.MANIFEST),source=ar.digest(Path(__file__)),layout=MODES)
    (opts.out/'sources.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--work',type=Path,default=Path('work_dirs/v189_space'))
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v189'))
    main(cli.parse_args())
