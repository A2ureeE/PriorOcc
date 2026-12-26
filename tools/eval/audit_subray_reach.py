"""Train-only screen for a proposed two-depth/two-class history correction.

Only a proposal that contains both observed surfaces and both observed labels
can directly fix that particular assignment. This is coverage, not accuracy.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.diagnose_priorocc_v8 import bench, both_live, surface_pairs


def choose(depth, semantic, points, grid):
    """Top two spatially valid live depth peaks and top two image classes."""
    d = depth.shape[1]
    scores = depth.movedim(1,-1)
    left = torch.nn.functional.pad(scores[...,:-1], (1,0), value=-1)
    right = torch.nn.functional.pad(scores[...,1:], (0,1), value=-1)
    valid = (scores>left) & (scores>=right) & (scores>1./d)
    for j,k in enumerate('xyz'):
        lo,hi,_ = grid[k]
        xyz = points[...,j].movedim(1,-1)
        valid &= (xyz >= lo) & (xyz < hi)
    peak = scores.masked_fill(~valid,-1.).reshape(-1,d)
    first = peak.argmax(1)
    other = (torch.arange(d,device=peak.device)[None,:]-first[:,None]).abs() >= 2
    second = peak.masked_fill(~other,-1.).argmax(1)
    index = torch.stack([first,second],1)
    ok = (peak.gather(1,index)>0).all(1) & ((first-second).abs()>=2)
    cats = semantic.movedim(1,-1).reshape(-1,semantic.size(1)).topk(2,dim=1).indices
    return index,cats,ok


def matched(values,a,b,tolerance=0):
    # One candidate cannot explain both observations, even at tolerance one.
    x,y = values.T
    return (((x-a).abs()<=tolerance)&((y-b).abs()<=tolerance) |
            ((x-b).abs()<=tolerance)&((y-a).abs()<=tolerance))


def classify(peaks, classes, ok, pairs, live):
    ray,da,db,ca,cb = pairs.T
    depth = ok[ray] & matched(peaks[ray],da,db)
    nearby = ok[ray] & matched(peaks[ray],da,db,1)
    labels = matched(classes[ray],ca,cb)
    return dict(live=live, peaks_available=ok[ray], exact_depth=depth, near_depth=nearby,
                correct_classes=labels, reachable=depth&labels, near_reachable=nearby&labels)


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,train,_,labels,masks = bench.load_mini(args.cache,5)
    rows = []
    for path in args.checkpoints:
        name,seed = path.stem.rsplit('_',1)
        bench.verify_fold(path,5)
        meta = json.loads((path.parent/'run.json').read_text())
        if (name not in bench.STUDENT_VARIANTS or meta['train']!=train or
                Path(meta['args']['cache']).resolve()!=args.cache.resolve()):
            raise ValueError('Use matched students on fold 5 training scenes')
        net = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        net.eval().cuda()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for i in train:
            pts = bench.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cuda')
            raw = net.depth_conv(pack['feats'][i].float().cuda())
            dp,sv,_,_,_ = net.lifter.forward_marginal(raw[:,:bench.D_BINS],raw[:,bench.D_BINS:])
            proposal = choose(dp,sv,pts,bench.GRID_CFG)
            pairs = surface_pairs(pts,labels[i].cuda(),masks[i].cuda(),bench.GRID_CFG)
            live = both_live(dp,pts,pairs,bench.GRID_CFG)
            metrics = classify(*proposal,pairs,live)
            for group,class_id in [('all',None),('car',4),('ped',7)]:
                keep = torch.ones_like(live) if class_id is None else (pairs[:,3:]==class_id).any(1)
                hits = dict(zip(metrics,torch.stack([(v & keep).sum() for v in metrics.values()]).tolist()))
                rows.append(dict(seed=int(seed),checkpoint=digest,scene=pack['scenes'][i],frame=i,
                                 group=group,pairs=int(keep.sum()),**hits))
    with args.out.open('x',newline='') as f:
        writer = csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for group in ('all','car','ped'):
        subset = [r for r in rows if r['group']==group]
        n = sum(r['pairs'] for r in subset)
        print(group,n,{k:round(100*sum(r[k] for r in subset)/max(n,1),3) for k in metrics})


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints',nargs='+',type=Path)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())
