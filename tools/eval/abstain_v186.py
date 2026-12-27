"""Does a spatial decoder benefit from declining class evidence at known-free sites?

Training scenes only. Uses labelled free-space as an intervention, never as
an input to any actual model. Compare with the same per-ray per-class budget.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch
from scipy.ndimage import maximum_filter

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train, report_v183 as report
from tools.eval.export_rgb_windows import digest

MODES = ('base','clear','equal','far','equal_far')


def totals(x,pixel,n):
    return x.new_zeros(n,x.size(-1)).index_add_(0,pixel,x)


def withhold(q,mass,pixel,n,free):
    if (q.shape!=(len(mass),17) or free.dtype!=torch.bool or
            mass.shape!=pixel.shape or free.shape!=mass.shape):
        raise ValueError('Unpaired ray data')
    dropped = q.masked_fill(free[:,None],0.)
    remaining = totals(mass[:,None]*dropped,pixel,n)
    scores = totals(mass[:,None]*q,pixel,n)
    factor = (remaining/scores.clamp_min(1.e-20)).clamp(0.,1.)
    uniform = q*factor[pixel]
    error = (totals(mass[:,None]*uniform,pixel,n)-remaining).abs().max()
    return dropped,uniform,float(error)


class Intervention:
    def __init__(self,gt,mask):
        self.gt = gt
        self.mask = mask
        self.near = torch.from_numpy(maximum_filter((gt<17).numpy(),size=3,mode='constant'))
        self.mode = 'base'
        self.data = None

    def at_sites(self,q,mass,pixels,count,bins,xyz):
        x,y = ((xyz[:,:2]+40.)/.4).floor().long().unbind(1)
        z = ((xyz[:,2]+1.)/.4).floor().long().clamp(0,15)
        if self.mode=='base':
            if self.data is not None:
                raise ValueError('Unexpected extra ordinary pass')
            self.data = q,mass,pixels,bins,xyz
            known = self.mask[x,y,z]
            label = self.gt[x,y,z]
            free = known&(label==17)
            far = free&~self.near[x,y,z]
            clear,equal,a = withhold(q,mass,pixels,count,free)
            clear_far,uniform_far,b = withhold(q,mass,pixels,count,far)
            if max(a,b)>1.e-6 or not (torch.isfinite(clear).all() and torch.isfinite(equal).all()):
                raise ValueError('Companion changes ray budgets')
            self.variants = dict(clear=clear,equal=equal,far=clear_far,equal_far=uniform_far)
            hit = (label==q.argmax(1))&known
            def measure(test):
                return float(mass[test].double().sum())
            self.info = dict(n=len(q),mass=float(mass.double().sum()),visible=measure(known),
                             free=measure(free),far=measure(far),correct=measure(hit),
                             occupied=measure((label<17)&known),error=max(a,b))
            return q
        if self.data is None or not all(torch.equal(a,b) for a,b in zip(
                self.data,(q,mass,pixels,bins,xyz))):
            raise ValueError('Unmatched live evidence')
        return self.variants[self.mode]


def pick(scenes,ids,n):
    chosen = []
    for scene in sorted({scenes[i] for i in ids}):
        group = [i for i in ids if scenes[i]==scene]
        if len(group)<n or n<1:
            raise ValueError('Pick positive, unique, evenly spaced samples')
        chosen += [group[(2*k+1)*len(group)//(2*n)] for k in range(n)]
    return chosen


@torch.inference_mode()
def run(args):
    if torch.cuda.is_available() or args.out.exists():
        raise ValueError('Fresh CPU analysis only')
    torch.set_num_threads(1)
    b = train.b
    pack = b.input_cache(train.ar.BASE,mmap=True)
    fit,test = b.scene_split(pack['scenes'],5)
    ids = pick(pack['scenes'],fit,args.per_scene)
    if len(fit)!=242 or len(ids)!=6*args.per_scene or set(test)&set(ids) or 'segs' in pack:
        raise ValueError('Expected only the original six training scenes')
    rows,stats,mats,table = [],[],{},[]
    meta = dict(code=digest(Path(__file__)),ids=ids,models={})
    for seed in (0,1):
        source,_,_ = train.origin(seed,pack,fit)
        meta['models'][seed] = digest(source)
        model = b.RealV7BenchModel(train.BASE_MODEL,pack['depth_w'],pack['depth_b']).eval()
        model.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
        for pos,i in enumerate(ids):
            feat = b.frame_features(pack,i,'cpu',train.BASE_MODEL)
            pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
            with np.load(pack['gt_paths'][i],allow_pickle=False) as f:
                gt = torch.from_numpy(f['semantics'])
                mask = torch.from_numpy(f['mask_camera'].astype(bool))
            scene = pack['scenes'][i]
            hook = Intervention(gt,mask)
            model.live_transform = hook
            try:
                for mode in MODES:
                    hook.mode = mode
                    y = model.forward_frame(feat,None,pts)[0][0][mask].float()
                    if not y.isfinite().all():
                        raise ValueError('Invalid readout')
                    cm = np.bincount((gt[mask].long()*18+y.argmax(1)).numpy(),minlength=324).reshape(18,18)
                    mats[seed,i,mode] = cm
                    rows.append([seed,scene,i,mode,*cm.ravel()])
            finally:
                del model.live_transform
            stats.append(dict(seed=seed,scene=scene,frame=i,**hook.info))
            if pos%6==5:
                print('frame',seed,pos+1,flush=True)
        for scene in ['all',*sorted({pack['scenes'][i] for i in ids})]:
            for mode in MODES:
                total = sum(mats[seed,i,mode] for i in ids if scene in ('all',pack['scenes'][i]))
                record = dict(seed=seed,scene=scene,mode=mode,**report.score(total))
                if scene=='all':
                    print(seed,mode,round(record['mIoU'],4),round(record['geo'],4),flush=True)
                table.append(record)
    args.out.mkdir(parents=True)
    report.save(args.out/'scores.csv',table)
    report.save(args.out/'sites.csv',stats)
    report.lab.ref.gz(args.out/'counts.csv.gz',('seed','scene','frame','mode',*report.CM),rows)
    (args.out/'identity.json').write_text(json.dumps(meta,indent=2)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v186'))
    cli.add_argument('--per-scene',type=int,default=4)
    run(cli.parse_args())
