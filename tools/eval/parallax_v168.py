"""Does the previous frame disambiguate current semantic-depth pairings?

No fitting or deployment changes. Predict from cached RGB encoder outputs on
the six original training scenes only. Every historical state is computed
independently from its own cameras. Ground truth is restricted to scoring.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

METHODS = ('now','past_2d','past_ray','past_hit','past_voxel','local_ray','local_voxel','shifted_ray')
# One bounded, class-sensitive log multiplier. A uniform 17-way distribution
# increases all class scores equally. Zero or missing evidence is an identity.
def evidence(q):
    return (17*q.float()).log1p()


def previous_points(xyz,prev2cur):
    """Row vectors, in metres. Restore the previous vehicle's coordinate system."""
    if xyz.shape[-1]!=3 or prev2cur.shape!=(4,4):
        raise ValueError('Expected a rigid transform and XYZ points')
    return (xyz-prev2cur[:3,3]) @ prev2cur[:3,:3]


def project(xyz,cam,s2e,intrinsics,*,height=16,width=44,bins=88):
    """Nearest previous *same camera* cell and depth. Never wrap camera edges."""
    if len(intrinsics)!=len(s2e) or xyz.shape!=(cam.numel(),3) or cam.ndim!=1:
        raise ValueError('Expected matching cameras and point indices')
    r = intrinsics.float() @ s2e[:,:3,:3].float().transpose(1,2)
    pix = torch.bmm(r[cam],(xyz.float()-s2e[cam,:3,3]).unsqueeze(-1)).squeeze(-1)
    u,v,z = pix.unbind(1)
    x,y = [((a/z.clamp_min(.01)+.5)/16.).floor().long() for a in (u,v)]
    d = ((z-1.)/.5).floor().long()
    valid = (x>=0)&(x<width)&(y>=0)&(y<height)&(d>=0)&(d<bins)
    pixel = (cam*height+y.clamp(0,height-1))*width+x.clamp(0,width-1)
    return pixel,d.clamp(0,bins-1),valid


def voxel_score(volume,xyz):
    """Gather only occupied-class probabilities. Invalid positions give zero."""
    if volume.ndim!=4 or volume.shape[-1]!=18:
        raise ValueError('Expected the 18-class XYZ volume')
    index = ((xyz-xyz.new_tensor([-40.,-40.,-1.]))/.4).floor().long()
    valid = ((index>=0)&(index<index.new_tensor(volume.shape[:3]))).all(1)
    x,y,z = (index*valid[:,None]).unbind(1)
    return volume[x,y,z,:17].float()*valid[:,None]


def pair_quality(scores,labels):
    """First half and second half refer to the two ends of the same pair."""
    n = labels.numel()//2
    if labels.shape!=(n*2,) or scores.shape!=(2*n,17):
        raise ValueError('Paired rows required')
    ids = torch.arange(2*n,device=scores.device)
    alternate = labels.roll(n,0)
    own = scores[ids,labels]
    delta = own-scores[ids,alternate]
    margin = delta[:n]+delta[n:]
    right = (margin>1.e-6).double()+.5*(margin.abs()<=1.e-6).double()
    log_p = own-scores.logsumexp(1)
    correct = (scores.argmax(1)==labels).double()
    return torch.stack((right,torch.nn.functional.softplus(-margin),
        .5*(correct[:n]+correct[n:]),-.5*(log_p[:n]+log_p[n:])),1)


class Image:
    """The two-dimensional prior before selecting lift locations."""
    def __init__(self,model,feat):
        self.lifter = model.lifter
        raw = model.depth_conv(feat.float())
        dp,sv,_,u,v = self.lifter.forward_marginal(raw[:,:88],raw[:,88:])
        self.dp = dp.permute(0,2,3,1).reshape(-1,88)
        self.sv = sv.permute(0,2,3,1).reshape(-1,17)
        self.u,self.v = u,v
        self.hw = dp.size(-1)*dp.size(-2)

    def logits(self,pix,d):
        idx = (pix//self.hw*88+d)*self.hw+pix%self.hw
        corr = torch.bmm(self.u[idx].unsqueeze(1),self.v[pix]).squeeze(1)
        return self.sv[pix]+self.lifter.j_scale.float()*corr

    def lookup(self,xyz,cam,s2e,k,*,shift=False):
        p,d,valid = project(xyz,cam,s2e,k)
        if shift:
            p = p//44*44+(p+22)%44
        two = self.sv[p].softmax(-1)
        ray = self.logits(p,d).softmax(-1)
        mass = self.dp[p,d]
        for j in (-1,1):
            index = d+j
            mass = mass+self.dp[p,index.clamp(0,87)]*((index>=0)&(index<88))
        return (two*valid[:,None],ray*valid[:,None],ray*(mass*valid)[:,None],valid)


def candidates(frame,pts,pairs):
    """Both GT depths must survive the actual current centre-ray selection."""
    p,a,b,c,d = pairs.unbind(1)
    labels = torch.cat((c,d))
    depths = torch.cat((a,b))
    pixels = p.repeat(2)
    hw = frame.hw
    cam = pixels//hw
    xyz = pts[cam,depths,pixels%hw//44,pixels%44]
    grid = ((xyz>=xyz.new_tensor([-40,-40,-1]))&(xyz<xyz.new_tensor([40,40,5.4]))).all(1)
    keep = grid&((frame.dp[pixels,depths] > 1./88)|(frame.dp.argmax(1)[pixels]==depths))
    return pixels,depths,labels,cam,xyz,keep[:len(p)]&keep[len(p):]

def audit(current,prev,volume,points,pairs,motion,s2e,k):
    p,d,c,cam,xyz,kept = candidates(current,points,pairs)
    old = previous_points(xyz,motion)
    prior,ray,hit,overlap = prev.lookup(old,cam,s2e,k)
    local = prev.lookup(xyz,cam,s2e,k)[1]
    mismatch = prev.lookup(old,cam,s2e,k,shift=True)[1]
    scores = current.logits(p,d)
    fields = {'past_2d':prior,'past_ray':ray,'past_hit':hit,
              'past_voxel':voxel_score(volume,old),'local_ray':local,
              'local_voxel':voxel_score(volume,xyz),'shifted_ray':mismatch}
    stats = [pair_quality(scores,c)]
    for key in METHODS[1:]:
        stats.append(pair_quality(scores+evidence(fields[key]),c))
    stats = torch.stack(stats,1)
    n = len(pairs)
    both = overlap[:n]&overlap[n:]
    tag = {'all':torch.ones_like(kept),'kept':kept,'kept_overlap':kept&both}
    for cls,name in ((7,'ped'),(4,'car'),(10,'truck'),(11,'road')):
        tag[name] = kept&((c[:n]==cls)|(c[n:]==cls))
    tag['wide'] = kept&((d[:n]-d[n:]).abs()>=8)
    return {g:torch.cat((take.sum().double().reshape(1),stats[take].sum(0).flatten())) for g,take in tag.items()}


def summary(totals):
    rows = []
    for (seed,scene,group),arr in sorted(totals.items()):
        n = int(arr[0])
        if n==0:
            continue
        for policy,stats in zip(METHODS,arr[1:].reshape(-1,4)/n):
            accuracy,loss,top,ce = stats.tolist()
            rows.append(dict(seed=seed,scene=scene,group=group,pairs=n,policy=policy,
                         assigned=100*accuracy,swap_nll=loss,class_acc=100*top,class_nll=ce))
    return rows


@torch.inference_mode()
def run(args):
    import numpy as np
    from tools.eval import train_camera_mini as train, check_student_windows as align
    from tools.eval.export_rgb_windows import digest
    torch.set_num_threads(1)
    b = train.b
    pack = b.input_cache(train.ar.BASE,mmap=True)
    fit,test = b.scene_split(pack['scenes'],5)
    if len(fit)!=242 or len(test)!=162 or set(fit)&set(test) or 'segs' in pack:
        raise ValueError('Expected six original RGB training scenes')
    motion = align.reference_motion(pack)
    anchors = {i for i in fit if all(j in fit and pack['scenes'][j]==pack['scenes'][i]
                                    for j in range(i-2,i+5))}
    if len(anchors)!=206:
        raise ValueError('Expected 206 complete windows')
    args.out.mkdir(parents=True,exist_ok=False)
    totals = defaultdict(lambda:torch.zeros(1+4*len(METHODS),dtype=torch.double))
    meta = dict(code=digest(Path(__file__)),models={},frames={},control='one-step causal, no feedback')
    for seed in (0,1):
        source,_,_ = train.origin(seed,pack,fit)
        meta['models'][seed] = digest(source)
        model = b.RealV7BenchModel(train.BASE_MODEL,pack['depth_w'],pack['depth_b']).eval()
        model.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
        previous,volume,last = None,None,None
        seen = []
        for i in fit:
            if i not in anchors and i+1 not in anchors:
                continue
            feat = b.frame_features(pack,i,'cpu',train.BASE_MODEL)
            frame = Image(model,feat)
            points = b.make_frustum_ego(pack['s2e'][i], pack['K'][i],'cpu')
            scene = pack['scenes'][i]
            if i in anchors:
                if last!=i-1 or not pack['has_prev'][i] or pack['scenes'][last]!=scene:
                    raise ValueError('Unmatched causal history')
                with np.load(pack['gt_paths'][i],allow_pickle=False) as data:
                    gt = torch.from_numpy(data['semantics'])
                    mask = torch.from_numpy(data['mask_camera'].astype(bool))
                pairs = b.surface.surface_pairs(points,gt,mask,b.GRID_CFG)
                results = audit(frame,previous,volume,points,pairs,motion[i],pack['s2e'][last],pack['K'][last])
                for g,count in results.items():
                    for s in (scene,'pooled'):
                        totals[seed,s,g] += count
                seen.append(i)
                if len(seen)==1 or len(seen)%40==0:
                    print(seed,len(seen),scene,flush=True)
                if args.limit and len(seen)>=args.limit:
                    break
            if i+1 in anchors:
                volume = model.forward_frame(feat,None,points)[0][0].softmax(-1)
                previous,last = frame,i
        if not args.limit and set(seen)!=anchors:
            raise ValueError('Missing training windows')
        meta['frames'][seed] = seen
    rows = summary(totals)
    with (args.out/'evidence.csv').open('x',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    for row in rows:
        if row['scene']=='pooled' and row['group']=='kept':
            print(row['seed'],row['policy'],round(row['assigned'],3),round(row['swap_nll'],4),
                  round(row['class_acc'],3),round(row['class_nll'],4))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
