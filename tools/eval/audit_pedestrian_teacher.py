"""Train-only conflict audit for the v10.6 coarse movable/background loss.

One trial = a camera-visible first-hit quadrant of the stated class. Pure
means all supported quadrants have that class. Pure4 requires four supported
quadrants. One_in_four is a mixed cell with exactly one hit of this class.
Near, middle and far are target voxel XY radius <20, [20,40), >=40 metres.

Binary and prob use the original 19-way hard counts and soft posterior,
respectively. Coarse and fine foreground percentages normalize movable mass
by movable + static mass. Sky/train abstain. Ties at .5 are separate.
Signed steps are negative derivatives at the frozen plain classifier logits,
times 1e6, including actual training weights and per-frame denominators.
They are not updates of model parameters. The final trained heads are
observational comparisons on these same training frames, not mIoU or proof
of causality. A movable category does not imply observed motion.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_predicted_landing as landing, city_supervision as city

b = landing.b
CLASSES = {7:'pedestrian',4:'car',11:'road'}
MODES = ('binary','prob')


def geometry(points, gt, visible):
    s, _, (depth, labels) = b.surface.surface_targets(
        points,gt,visible,b.GRID_CFG,return_hits=True)
    q, p = (labels >= 0).nonzero(as_tuple=True)
    c = labels[q,p]
    keep = (c==7)|(c==4)|(c==11)
    q, p, c = q[keep], p[keep], c[keep]
    h, w = points.shape[2:4]
    v, d = p//(h*w), depth[q,p]
    center = points[v,d,0,0]
    dx = (points[v,d,0,1]-center)*.25
    dy = (points[v,d,1,0]-center)*.25
    delta = torch.where((q>=2)[:,None],dx,-dx) + torch.where((q%2==1)[:,None],dy,-dy)
    xyz = points[v,d,p//w%h,p%w]+delta
    exact = landing.voxel(xyz,b.GRID_CFG,gt.shape)
    if not ((exact>=0) & (gt.flatten()[exact]==c) & visible.flatten()[exact]).all():
        raise ValueError('First-hit geometry mismatch')
    radius = .4*torch.hypot(exact//(200*16)+.5-100,exact//16%200+.5-100)
    n = (labels[:,p]>=0).sum(0)
    same = (labels[:,p]==c).sum(0)
    # Disjoint elementary bins. Aggregate into the overlapping report groups later.
    kind = torch.where(n==same, (n<4).long(), 2+((n==4)&(same==1)).long())
    span = (radius>=20).long()+(radius>=40).long()
    idx = (torch.where(c==7,0,torch.where(c==4,1,2))*4+kind)*3+span
    return s, (q,p,c), idx


def targets(raw):
    """Actual 16px target and the underlying 8px signal before pooling."""
    x = raw.float()
    fine = x/x.sum(1,keepdim=True).clamp_min(1.e-8)
    coarse = city.distribution(raw)
    def split(q):
        return torch.stack([q[:,group].sum(1) for group in (city.CITY_MOVABLE,city.CITY_STATIC)],1)
    a = split(coarse).permute(0,2,3,1).reshape(-1,2)
    z = b.subcell.quadrants(split(fine)).permute(1,0,3,4,2).reshape(4,-1,2)
    return a,z


def gradients(net, logits, surface, raw, mode):
    """Evaluate the real loss functions at a common detached logit leaf."""
    z = logits.detach().requires_grad_(True)
    orig = net.lifter.vis_2d_ce_loss(z,surface,weight=.25)
    extra = .25*city.loss(z,raw,mode)
    ds = -torch.autograd.grad(orig,z)[0]
    dt = -torch.autograd.grad(extra,z)[0]
    if not torch.equal(dt[:,7],dt[:,4]):
        raise AssertionError('Binary loss unexpectedly changes pedestrian-vs-car log odds')
    return ds,dt


def flat(x):
    return x.permute(0,2,3,1).reshape(-1,x.size(1))


def measures(surface, at, teacher, steps, base, trained):
    q, p, c = at
    s = flat(surface)
    gt_fg = s[:,city.DYNAMIC].sum(1)[p]
    coarse, fine = teacher
    a,h = coarse[p].unbind(1)
    u,v = fine[q,p].unbind(1)
    valid, local = a+h>0, u+v>0
    f = a/(a+h).clamp_min(1.e-8)
    f8 = u/(u+v).clamp_min(1.e-8)
    ds,dt = (flat(x)*1.e6 for x in steps)
    orig, extra = ds[p,c],dt[p,c]
    pb, pt = (flat(x.softmax(1)) for x in (base,trained))
    bfg,tfg = (x[:,city.DYNAMIC].sum(1)[p] for x in (pb,pt))
    gb = torch.where(c==11,1-bfg,bfg)
    gt = torch.where(c==11,1-tfg,tfg)
    return dict(
        hits=torch.ones_like(c), geom_fg=gt_fg, geom_class=s[p,c],
        coarse_valid=valid, fine_valid=local, active_mass=a+h, coarse=f, fine=f8,
        bias=(f-gt_fg)*valid, abs_bias=(f-gt_fg).abs()*valid,
        coarse_bg=a<h, coarse_tie=(a==h)&valid, coarse_fg=a>h,
        fine_bg=u<v, fine_fg=u>v, fine_fg_coarse_bg=(u>v)&(a<h),
        fg_student=bfg, surface_up=orig>0, extra_down=extra<0, extra_up=extra>0,
        opposing=(orig>0)&(extra<0), reversed_up=(orig>0)&(orig+extra<0),
        surface=orig, extra=extra, extra_positive=extra.clamp_min(0),
        extra_negative=extra.clamp_max(0), surface_abs=orig.abs(),
        prob_step=pb[p,c]*(extra-(dt*pb).sum(1)[p]),
        plain_prob=pb[p,c],trained_prob=pt[p,c],
        class_change=pt[p,c]-pb[p,c], fg_change=tfg-bfg,
        within_group_change=pt[p,c]/gt.clamp_min(1.e-8)-pb[p,c]/gb.clamp_min(1.e-8),
        plain_top=pb.argmax(1)[p]==c, trained_top=pt.argmax(1)[p]==c)


def aggregate(values, idx):
    a = torch.stack([v.double() for v in values.values()],1)
    return a.new_zeros(36,a.size(1)).index_add_(0,idx,a).view(3,4,3,-1).numpy()


def report(record):
    n = record['hits']
    def pct(key, denom='hits'):
        return 100*record[key]/record[denom] if record[denom] else None
    result = dict(hits=int(n), teacher_valid=int(record['coarse_valid']),
                  coarse_pct=pct('coarse','coarse_valid'), fine_pct=pct('fine','fine_valid'),
                  bias_pp=pct('bias','coarse_valid'), abs_bias_pp=pct('abs_bias','coarse_valid'))
    for key in ('coarse_bg','coarse_tie','coarse_fg','fine_bg','fine_fg'):
        result[key+'_pct'] = pct(key,'coarse_valid' if key.startswith('coarse') else 'fine_valid')
    for key in ('geom_fg','geom_class','active_mass','fine_fg_coarse_bg','fg_student',
                'surface_up','extra_down','extra_up','opposing','reversed_up','plain_prob',
                'trained_prob','plain_top','trained_top'):
        result[key+'_pct'] = pct(key)
    result['down_given_surface_up_pct'] = pct('opposing','surface_up')
    result['reversal_given_surface_up_pct'] = pct('reversed_up','surface_up')
    for key in ('surface','extra','extra_positive','extra_negative','prob_step'):
        result[key+'_micro'] = record[key]/n
    result['teacher_over_surface_abs_pct'] = (
        100*(record['extra_positive']-record['extra_negative'])/record['surface_abs']
        if record['surface_abs'] else None)
    for key in ('class_change','fg_change','within_group_change'):
        result[key+'_pp'] = pct(key)
    return result


def rows(totals, names):
    for (scene,seed,mode), array in sorted(totals.items()):
        for ci, category in enumerate(CLASSES.values()):
            for cell, group in [('all',slice(None)),('pure',slice(2)),('pure4',slice(1)),
                                ('mixed',slice(2,None)),('one_in_four',slice(3,None))]:
                for radius, span in [('all',slice(None)),('near',slice(1)),
                                     ('middle',slice(1,2)),('far',slice(2,None))]:
                    record = dict(zip(names,array[ci,group,span].sum((0,1))))
                    if record['hits']:
                        yield dict(scene=scene,seed=seed,teacher=mode,category=category,
                                   cell=cell,radius=radius,**report(record))


def load(seed, mode, pack):
    name = 'Real_v106_'+mode
    path = Path('work_dirs/v106_geometry') / f'{name}_{seed}.pth'
    b.verify_fold(path,5)
    net = b.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train, _ = b.scene_split(pack['scenes'],5)
    targets_by_frame, _ = city.load(Path('work_dirs/v106_teacher.pt'),train,pack['gt_paths'])
    models = {(seed,m):load(seed,m,pack) for seed in (0,1) for m in ('plain',*MODES)}
    totals = defaultdict(int)
    for j,i in enumerate(train):
        scene = pack['scenes'][i]
        if j%40==0:
            print(j,scene,flush=True)
        feat = b.frame_features(pack,i,'cpu','Real_v106_plain').float()
        logits = {k:net.lifter.s_vis(net.depth_conv(feat)[:,b.D_BINS:]) for k,net in models.items()}
        pts = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
            s, at, idx = geometry(pts,torch.from_numpy(gt['semantics']),
                                  torch.from_numpy(gt['mask_camera'].astype(bool)))
        raw = targets_by_frame[i]
        for mode, signal in zip(MODES,raw):
            teacher = targets(signal)
            for seed in (0,1):
                base = logits[seed,'plain']
                steps = gradients(models[seed,'plain'],base,s,raw,mode)
                values = measures(s,at,teacher,steps,base,logits[seed,mode])
                stats = aggregate(values,idx)
                for scope in ('all',scene):
                    totals[scope,seed,mode] += stats
    data = list(rows(totals,values.keys()))
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
    print('Wrote',out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v106_pedestrian_teacher.csv'))
    run(parser.parse_args().out)
