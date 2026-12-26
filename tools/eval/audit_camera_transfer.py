"""Do the RGB-only maps recover visible categories missing from the teacher?

A projected visible first surface is a proxy, not human 2D segmentation.
Score both teachers and students against the same support. The teacher is
read only after predicting every model's maps. No lifting or temporal score.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as b


def scores(p, s, teacher, subset):
    c = p.argmax(1,keepdim=True)
    supported = (s.gather(1,c)>0).squeeze(1)
    teacher_id = teacher.argmax(1,keepdim=True)
    teacher_bad = (s.gather(1,teacher_id)==0).squeeze(1)
    disagree = subset & teacher_bad
    good = subset & ~teacher_bad
    return torch.stack([subset.sum(), (subset & supported).sum(),
                        (subset & (c==teacher_id).squeeze(1)).sum(),
                        disagree.sum(), (disagree & supported).sum(),
                        good.sum(), (good & ~supported).sum(),
                        (s[:,7]*subset).sum(), (s[:,7]*subset*(c.squeeze(1)==7)).sum(),
                        (s[:,4]*subset).sum(), (s[:,4]*subset*(c.squeeze(1)==4)).sum(),
                        (s.gather(1,c).squeeze(1)*subset).sum()]).double()


def row(values):
    n,hits,matches,bad,correct,good,broken,ped,pedhit,car,carhit,share = values.tolist()
    pct = lambda a,b: 100.*a/b if b else None
    return dict(cells=int(n),any_visible_pct=pct(hits,n),teacher_match_pct=pct(matches,n),
                teacher_unsupported=int(bad),recover_pct=pct(correct,bad),teacher_supported=int(good),
                lost_pct=pct(broken,good),ped_mass=ped,ped_recall_pct=pct(pedhit,ped),
                car_mass=car,car_recall_pct=pct(carhit,car),visible_share_pct=pct(share,n))


def maps(model, features):
    if hasattr(model,'subcell'):
        features,fine,coarse = features
    ctx = model.depth_conv(features)[:,b.D_BINS:]
    s = model.lifter.s_vis(ctx)
    if hasattr(model,'subcell'):
        q = model.subcell(fine,coarse)[0].softmax(2).mean(1)
    elif hasattr(model,'camera_head'):
        q = model.camera_head(features).softmax(1)
    else:
        return dict(context=s.softmax(1))
    return dict(context=s.softmax(1),camera=q,
                anchor=b.pv7.prior_anchor(s,q,learned=True).softmax(1))


@torch.no_grad()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    reference = b.input_cache(args.cache,mmap=True)
    pack = b.input_cache(args.features,mmap=True) if args.features else reference
    train,ids = b.scene_split(pack['scenes'],5)
    if (len(ids)!=162 or 'segs' not in reference or 'subcell_labels' in pack or
            reference['gt_paths']!=pack['gt_paths']):
        raise ValueError('Need paired development set and aligned post-prediction reference')
    models = {}
    for ckpt in args.checkpoints:
        name,seed = ckpt.stem.rsplit('_',1)
        allowed = (b.CAMERA_STUDENTS + b.SCALE_STUDENTS + b.V9_TEACHER + b.FIRST_STUDENTS + b.CITY_STUDENTS + b.TRANSFER_STUDENTS
                   + ('Real_v90_early','Real_v96_both'))
        if name not in allowed or ckpt.stem in models:
            raise ValueError('Expected distinct RGB-only students')
        b.verify_fold(ckpt,5)
        model = b.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
        models[ckpt.stem] = model.eval()
    if {int(key.rsplit('_',1)[1]) for key in models}!={0,1} or any(
            key.rsplit('_',1)[0]+'_'+str(s) not in models for key in models for s in (0,1)):
        raise ValueError('Need two matched seeds for every variant')
    totals = {}
    for i in ids:
        predictions = {}
        for key,m in models.items():
            x = b.frame_features(pack,i,'cpu',m.variant)
            x = (x[0].float(),x[1],x[2]) if isinstance(x,tuple) else x.float()
            predictions.update({(key,kind):p for kind,p in maps(m,x).items()})
        teacher = b.pv7.mapped_cityscapes(reference['segs'][i])
        predictions['teacher','png'] = teacher
        with np.load(pack['gt_paths'][i]) as gt:
            pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
            s,_ = b.surface.surface_targets(pts,torch.from_numpy(gt['semantics']),
                                           torch.from_numpy(gt['mask_camera'].astype(bool)),b.GRID_CFG)
        live = (s.sum(1)>0) & (teacher.sum(1)>0)
        mixed = (s>0).sum(1)>1
        for group,subset in [('all',live),('single',live & ~mixed),('mixed',live & mixed)]:
            for (key,kind),p in predictions.items():
                v = scores(p,s,teacher,subset)
                for scene in ['all',pack['scenes'][i]]:
                    k = (key,kind,scene,group)
                    totals[k] = totals.get(k,0)+v
    rows = [dict(checkpoint=key,source=kind,scene=scene,group=group,**row(v))
            for (key,kind,scene,group),v in sorted(totals.items())]
    with args.out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows),'rows',len(ids),'frames',len(train),'excluded training frames')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('checkpoints',type=Path,nargs='+')
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/mini_aligned.pt'))
    cli.add_argument('--features',type=Path,help='Separate RGB-only multiscale deployment cache')
    cli.add_argument('--out',type=Path,required=True)
    run(cli.parse_args())
