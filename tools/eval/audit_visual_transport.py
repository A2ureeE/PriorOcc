"""Check how much ordered evidence can be recovered from the RGB channels.

Only evaluates the classifier on features before BEV aggregation. Neither
occupancy scores nor an estimate of unseen-scene behavior.
"""
from pathlib import Path
import argparse
import csv
from collections import defaultdict
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b

vt = b.visual_transport


def row(mode,ctx,live,pixel,y,weight,bias,plan,subset):
    feat = ctx[pixel]
    delta = torch.zeros_like(feat) if plan is None else vt.query(plan,live,pixel)
    logit = (feat+delta)@weight.T+bias
    loss = torch.nn.functional.cross_entropy(logit,y,reduction='none')
    for group,mask in subset.items():
        if mask.any():
            yield group,torch.tensor([int(mask.sum()),(logit.argmax(-1)[mask]==y[mask]).sum(),
                                     loss[mask].sum(),delta[mask].square().sum(),feat[mask].square().sum()],
                                     dtype=torch.double)


def frame(net,pack,i,y,m,totals):
    xyz = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
    raw = net.depth_conv(pack['feats'][i].float())
    d,ctx = raw[:,:b.D_BINS],raw[:,b.D_BINS:]
    n,nb,h,w = d.shape
    hw = h*w
    lifter = net.lifter
    p,sv,_,u,v = lifter.forward_marginal(d,ctx,None)
    q,pairs,(depth,label) = b.surface.surface_targets(xyz,y,m,b.GRID_CFG,return_hits=True)
    choose = p>(1./nb)
    choose.scatter_(1,p.argmax(1,keepdim=True),True)
    for j,key in enumerate('xyz'):
        low,high,_ = b.GRID_CFG[key]
        choose &= (xyz[...,j]>=low) & (xyz[...,j]<high)
    def index(pixel,depth):
        return (pixel//hw)*nb*hw+depth*hw+pixel%hw
    quadrant,pixel = (label>=0).nonzero(as_tuple=True)
    live = index(pixel,depth[quadrant,pixel])
    keep = choose.flatten()[live]
    target = label[quadrant,pixel][keep]
    pixel,live = pixel[keep],live[keep]
    mixed = (q>0).sum(1).flatten()[pixel]>1
    groups = {'retained':target>=0,'mixed':mixed,'car':target==4,'pedestrian':target==7}
    feat = ctx.permute(0,2,3,1).reshape(-1,ctx.size(1))
    weight,bias = lifter.s_vis.weight.flatten(1),lifter.s_vis.bias
    pi,da,db,ca,cb = pairs.unbind(1)
    a,c = index(pi,da),index(pi,db)
    valid = choose.flatten()[a]&choose.flatten()[c]
    for mode in ('plain',*vt.MODES):
        plan = None if mode=='plain' else vt.factors(mode,p,u,v,lifter.j_scale,weight)
        for group,values in row(mode,feat,live,pixel,target,weight,bias,plan,groups):
            totals[mode,group][:5] += values
        ratio = torch.zeros_like(pi,dtype=torch.float)
        if plan is not None:
            diff = vt.query(plan,a,pi)-vt.query(plan,c,pi)
            ratio = (diff*(weight[ca]-weight[cb])).sum(-1)
        valid_scores = ratio[valid]
        totals[mode,'mixed'][5:] += torch.tensor([int(valid.sum()),(valid_scores>0).sum(),
               (valid_scores==0).sum(),valid_scores.sum()],dtype=torch.double)


@torch.no_grad()
def run(cache,out):
    if out.exists():
        raise FileExistsError(out)
    pack,train,_,labels,masks = b.load_mini(cache,5)
    rows = []
    for seed in (0,1):
        folder = Path('work_dirs/v96_geometry')
        path = folder/f'Real_v96_both_{seed}.pth'
        b.verify_fold(path,5)
        net = b.RealV7BenchModel('Real_v96_both',pack['depth_w'],pack['depth_b']).eval()
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        data = defaultdict(lambda:defaultdict(lambda:torch.zeros(9,dtype=torch.double)))
        for i in train:
            frame(net,pack,i,labels[i],masks[i],data[pack['scenes'][i]])
        for scene,totals in data.items():
            for (mode,group),values in totals.items():
                count,hit,nll,energy,base,pairs,won,tied,margin = values.tolist()
                rows.append(dict(seed=seed,scene=scene,mode=mode,group=group,count=int(count),
                                 correct=int(hit),sum_nll=nll,sum_delta2=energy,sum_ctx2=base,
                                 pairs=int(pairs),positive=int(won),tied=int(tied),sum_margin=margin))
        print('checked seed',seed,flush=True)
    with out.open('x',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v128_evidence.csv'))
    a = p.parse_args()
    run(a.cache,a.out)
