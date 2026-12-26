"""Check whether neighbouring RGB predictions identify left/right quadrant hits."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import importlib
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b
beam = importlib.import_module('_v7_real.priorocc_beam')


@torch.no_grad()
def frame(net,pack,i,labels,masks,acc):
    xyz = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
    raw = net.depth_conv(pack['feats'][i].float())
    p,sv,*_ = net.lifter.forward_marginal(raw[:,:b.D_BINS],raw[:,b.D_BINS:],None)
    n,d,h,w = p.shape
    hw = h*w
    valid = p>(1./d)
    valid.scatter_(1,p.argmax(1,keepdim=True),True)
    for j,key in enumerate('xyz'):
        low,high,_ = b.GRID_CFG[key]
        valid &= (xyz[...,j]>=low)&(xyz[...,j]<high)
    live = torch.nonzero(valid.flatten(),as_tuple=True)[0]
    pixel = live//(d*hw)*hw+live%hw
    point = xyz.reshape(-1,3)[live]
    x,y = ((point[:,:2]+40.)/.4).floor().long().T
    left,right,both = beam.destinations(xyz,live,y*200+x,pixel,b.GRID_CFG)
    counter = acc['all','footprint']
    counter[:2] += torch.tensor([len(live),len(both)])
    # Horizontal half centres use the two left and the two right quadrants.
    depths,classes = b.surface.quadrant_hits(xyz,labels[i],masks[i],b.GRID_CFG)
    quadrant,pix = torch.nonzero(classes>=0,as_tuple=True)
    hits = pix//hw*(d*hw)+depths[quadrant,pix]*hw+pix%hw
    active = torch.zeros_like(valid.flatten())
    active[live[both]] = True
    mask = active[hits]
    k,pix,hits = quadrant[mask],pix[mask],hits[mask]
    label = classes[k,pix]
    side = k>=2
    opposite = torch.where(side, k-2, k+2)
    partner = classes[opposite,pix]
    groups = {'all':label>=0,'mixed':(partner>=0)&(partner!=label),'car':label==4,'ped':label==7}
    for mode in beam.MODES:
        pr = beam.side_probability(mode,p,sv,hits,pix)
        prob = pr[:,0] if pr.size(1)==1 else pr.gather(1,label[:,None]).flatten()
        score = torch.where(side,prob,1-prob)
        for group,subset in groups.items():
            a = score[subset]
            acc[group,mode] += torch.tensor([len(a),(a>.5).sum(),(a==.5).sum(),-a.log().sum(),a.sum()],
                                             dtype=torch.float64)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    pack,train,_,labels,masks = b.load_mini('work_dirs/v86_rgb.pt',5)
    rows = []
    for seed in (0,1):
        file = Path('work_dirs/v96_geometry')/f'Real_v96_both_{seed}.pth'
        b.verify_fold(file,5)
        net = b.RealV7BenchModel('Real_v96_both',pack['depth_w'],pack['depth_b']).eval()
        net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True),strict=True)
        groups = defaultdict(lambda:defaultdict(lambda:torch.zeros(5,dtype=torch.float64)))
        for i in train:
            frame(net,pack,i,labels,masks,groups[pack['scenes'][i]])
        for scene,acc in groups.items():
            for (group,mode),v in acc.items():
                rows.append([seed,scene,group,mode,*v.tolist()])
        print('checked seed',seed,flush=True)
    with out.open('x',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','scene','group','mode','n','correct_or_split','tie','nll','assigned'])
        writer.writerows(rows)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v135_direction.csv'))
    run(ap.parse_args().out)
