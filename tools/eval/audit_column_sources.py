"""Train-only test of whether mixed columns offer an identifiable vertical label pair.

One pair per column: the lowest and highest visible non-free voxel must have
different classes. No assumption that empty or unobserved space is occupied.
Each BEV embedding input is recorded after the forward pass, with no GT input.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench


def pairs(labels,mask):
    if labels.ndim!=3 or mask.shape!=labels.shape:
        raise ValueError('Expected aligned XYZ grid')
    keep = mask.astype(bool)&(labels<17)&(labels>=0)
    xy = np.where(keep.any(-1))
    hits = keep[xy]
    bottom = hits.argmax(-1)
    top = hits.shape[1]-1-hits[:,::-1].argmax(-1)
    low = labels[(*xy,bottom)]
    high = labels[(*xy,top)]
    ok = low!=high
    mixed = np.where(keep,labels,0).max(-1)>np.where(keep,labels,255).min(-1)
    summary = {}
    for c in (-1,2,4,6,7,8,10,11,15):
        visible = keep.any(-1) if c<0 else (keep&(labels==c)).any(-1)
        ends = ok if c<0 else ok&((low==c)|(high==c))
        summary[c] = (int(visible.sum()),int((visible&mixed).sum()),int(ends.sum()))
    return np.stack([a[ok] for a in (*xy,bottom,top,low,high)],1).astype(np.int64),summary


def evidence(channels,targets):
    """B=1 compact input has CYX order; labels are XYZ. No row scale affects sign."""
    if channels.ndim!=3 or channels.shape[0]!=51:
        raise ValueError('Expected two means and one peak for each of 17 classes')
    x,y,_,_,a,b = targets.T
    g,h,p = channels[:,y,x].T.reshape(-1,3,17).unbind(1)
    idx = torch.arange(len(x),device=x.device)
    # True order vs swapped class identities at the same two heights.
    def margin(u,v):
        return u[idx,a]*v[idx,b]-u[idx,b]*v[idx,a]
    paired = margin(g,h)
    peak = margin(g,p)
    covered = (g.sum(-1)>0)&(h.sum(-1)>0)
    peak_covered = (g.sum(-1)>0)&(p.sum(-1)>0)
    return torch.stack([covered,paired>0,paired<0,peak_covered,peak>0,peak<0,
                        covered&(g.argmax(-1)==a)&(h.argmax(-1)==b),
                        peak_covered&(g.argmax(-1)==a)&(p.argmax(-1)==b)],1)


def write(path,rows):
    with path.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = torch.load(args.cache,mmap=True,map_location='cpu',weights_only=True)
    train,valid = bench.scene_split(pack['scenes'],5)
    if 'segs' in pack or set(train)&set(valid) or len(train)!=242:
        raise ValueError('Expected RGB training partition')
    args.out.mkdir(parents=True,exist_ok=False)
    totals = defaultdict(lambda:np.zeros(3,np.int64))
    samples = {}
    for i in train:
        with np.load(pack['gt_paths'][i],allow_pickle=False) as data:
            samples[i],row = pairs(data['semantics'],data['mask_camera'])
        for c,stats in row.items():
            for scene in ('all',pack['scenes'][i]):
                totals[scene,c] += stats
    write(args.out/'support.csv',[dict(scene=k[0],category=k[1],visible=v[0],mixed=v[1],
                                        different_ends=v[2]) for k,v in sorted(totals.items())])
    rows = []
    for path in args.checkpoints:
        name,seed = path.stem.rsplit('_',1)
        bench.verify_fold(path,5)
        if name not in ('Real_v86_surface','Real_v90_early','Real_v93_detach'):
            raise ValueError('Expected the same two height means and peak')
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.cuda().eval()
        captured = []
        handle = model.net.sem_embed.register_forward_pre_hook(lambda m,x:captured.append(x[0]))
        results = defaultdict(lambda:np.zeros(9,np.int64))
        for i in train:
            pts = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
            model(pack['feats'][i].cuda(),pts)
            if len(captured)!=1:
                raise ValueError('Expected one semantic embedding')
            obs = evidence(captured.pop()[0],torch.from_numpy(samples[i]).cuda()).cpu().numpy()
            for c in (-1,2,4,6,7,8,10,11,15):
                arr = obs if c<0 else obs[(samples[i][:,4:]==c).any(-1)]
                stats = np.r_[len(arr),arr.sum(0)]
                for scene in ('all',pack['scenes'][i]):
                    results[scene,c] += stats
        handle.remove()
        for (scene,c),v in sorted(results.items()):
            if v[0]!=totals[scene,c][2]:
                raise ValueError('Pair support changed')
            rows.append(dict(model=name,seed=int(seed),scene=scene,category=c,pairs=v[0],
                             row_support=v[1],row_correct=v[2],row_wrong=v[3],
                             peak_support=v[4],peak_correct=v[5],peak_wrong=v[6],
                             row_both_top1=v[7],peak_both_top1=v[8]))
        del model
    if rows:
        write(args.out/'matching.csv',rows)
    protocol = dict(cache=str(args.cache),frames=len(train),partition='training only, fold 5',
                    checkpoints={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.checkpoints})
    (args.out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Columns',totals['all',-1],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoints',nargs='*',type=Path)
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args())
