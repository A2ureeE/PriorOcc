"""Training-only audit of the v106_edge TV term at the plain student logits.

actual uses every interface and the actual weighted training gradients.
aligned/minus16/plus16 are matched diagnostics on interfaces with one
neighbor on both sides along the tested axis. No wrapping, same original
loss denominators. The trained edge head is compared without refitting.

Unit cell counts each eligible output once, summing all incident TV gradients.
Unit interface measures the isolated edge derivative on its two endpoints
against their CE derivatives. CE endpoints repeat there. Each semantic or
depth edge requires two visible centre hits plus four visible facing
quadrants, and at least one facing pair with unequal labels or depth gap
>=4 bins respectively. Interior has neither. Cell boundary groups collect
incident cells. A cell with a boundary is excluded from interior.

Cosine is the angle statistic of concatenated gradient vectors. Opposed
and reversed rates use nonzero CE and TV vectors only. A reversal means
the sum of both has a negative dot product with CE. Other training losses
and parameter updates are not measured. Summed loss contributions per
frame equal the actual objectives only for actual/all, cell CE and
interface TV. None of these metrics is a downstream accuracy measurement.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_edge_localization as loc
from tools.eval.audit_pedestrian_teacher import load, flat

b, city = loc.b, loc.city
SHIFTS = ('actual','aligned','minus16','plus16')


def topology(surface, centre, quadrants):
    n,_,h,w = surface.shape
    grid = torch.arange(n*h*w).reshape(n,h,w)
    d,y = quadrants
    views = []
    for dim in (2,3):
        line = grid.movedim(dim-1,-1)
        a = line[...,:-1].flatten()
        z = line[...,1:].flatten()
        i,j = ([2,3],[0,1]) if dim==3 else ([1,3],[0,2])
        valid, flags = loc.event(y[i][:,a],y[j][:,z],d[i][:,a],d[j][:,z])
        valid &= (centre[1][a]>=0) & (centre[1][z]>=0)
        core = torch.ones_like(line[...,:-1],dtype=torch.bool)
        core[...,[0,-1]] = False
        views.append((a,z,valid,flags & valid[:,None],core.flatten(),
                      torch.full_like(a,.125/len(a),dtype=torch.float32)))
    a,z,valid,flags,core,weight = [torch.cat(pair) for pair in zip(*views)]
    semantic,depth,ped,car = flags.unbind(1)
    groups = dict(all=torch.ones_like(core), valid=valid, semantic=semantic, depth=depth,
                  semantic_only=semantic & ~depth, depth_only=depth & ~semantic,
                  both=semantic & depth, interior=valid & ~semantic & ~depth,
                  pedestrian_static=ped, car_static=car)
    return a,z,core,weight,groups


def tv(q):
    return torch.cat([loc.edge_tv(q,dim).movedim(dim-1,-1).flatten() for dim in (2,3)])


def contributions(prob, reference, topo, shift):
    """Explicit derivative per edge. Reassemble it to check against autograd."""
    a,z,core,w,_ = topo
    if shift not in SHIFTS:
        raise ValueError('Unknown control')
    use = torch.ones_like(core) if shift=='actual' else core
    # The TV tensor is flattened with its measurement axis contiguous.
    # Only core positions may access a shifted neighbor, even at camera ends.
    target = reference.clone()
    offset = {'minus16':-1,'plus16':1}.get(shift,0)
    if offset:
        target[core] = reference[torch.where(core)[0]+offset]
    residual = (tv(prob)-target)*use
    x = flat(prob)
    left,right = x[a],x[z]
    sign = (left-right).sign()
    def endpoint(p,direction):
        deriv = p*(direction-(p*direction).sum(1,keepdim=True))
        return deriv*(w*residual)[:,None]
    first,second = endpoint(left,sign),endpoint(right,-sign)
    combined = torch.zeros_like(x).index_add_(0,a,first).index_add_(0,z,second)
    lengths = x.new_zeros(len(x)).index_add_(0,a,first.norm(dim=1)).index_add_(0,z,second.norm(dim=1))
    return use,target,torch.cat((first,second),1),combined,lengths


def gradient_stats(ce,edge):
    aa,zz = ce.square().sum(1),edge.square().sum(1)
    dot = (ce*edge).sum(1)
    both = (aa>0)&(zz>0)
    return dict(n=torch.ones_like(dot),ss=aa,tt=zz,st=dot,
                s=aa.sqrt(),t=zz.sqrt(),active=both,opposed=dot<0,
                reversed=(dot+aa)<0, stronger=(zz>aa)&both,
                cosine=torch.where(both,dot/(aa.sqrt()*zz.sqrt()).clamp_min(1.e-30),0.))


def grouped(groups, measures):
    x = torch.stack(list(measures.values()),1).double()
    mask = torch.stack(list(groups.values())).double()
    for key, row in zip(groups,(mask@x).numpy()):
        if row[0]:
            yield key, dict(zip(measures,row))


def masks_for_cells(surface,topo,use):
    a,z,_,_,groups = topo
    s = flat(surface)
    def incident(mask):
        m = torch.zeros(len(s),dtype=torch.bool)
        m[a[mask & use]] = True
        m[z[mask & use]] = True
        return m
    masks = {k:incident(mask) for k,mask in groups.items()}
    masks['interior'] &= ~(masks['semantic']|masks['depth'])
    masks.update(supervised=masks['all'] & (s.sum(1)>.01),
                 unsupported=masks['all'] & (s.sum(1)<=.01),
                 pedestrian=masks['all'] & (s[:,7]>0), car=masks['all'] & (s[:,4]>0))
    return masks


def analyze(net, plain, trained, surface, raw, topo):
    z = plain.detach().requires_grad_(True)
    ce_loss = net.lifter.vis_2d_ce_loss(z,surface,weight=.25)
    edge_loss = .25*city.loss(z,raw,'edge')
    ce = flat(torch.autograd.grad(ce_loss,z)[0])
    actual = flat(torch.autograd.grad(edge_loss,z)[0])
    ce_by_cell = -.25*flat(surface*plain.log_softmax(1)).sum(1)/(surface.sum(1)>.01).sum()
    torch.testing.assert_close(ce_by_cell.sum(),ce_loss,rtol=1.e-5,atol=1.e-7)
    a,right,_,w,groups = topo
    ce_pair = torch.cat((ce[a],ce[right]),1)
    prob = plain.softmax(1)
    baseline,final,reference = tv(prob),tv(trained.softmax(1)),tv(city.distribution(raw[1]))
    for shift in SHIFTS:
        use,target,pair,combined,lengths = contributions(prob,reference,topo,shift)
        loss = w*(baseline-target).square()
        if shift=='actual':
            torch.testing.assert_close(combined,actual,rtol=1.e-4,atol=1.e-10)
            torch.testing.assert_close(loss.sum(),edge_loss,rtol=1.e-5,atol=1.e-7)
            combined = actual
        site = gradient_stats(ce,combined)
        site.update(incident=lengths,ce_loss=ce_by_cell)
        for key,values in grouped(masks_for_cells(surface,topo,use),site):
            yield shift,'cell',key,values
        edge = gradient_stats(ce_pair,pair)
        edge.update(edge_loss=loss,trained_loss=w*(final-target).square(),
                    ref_tv=target,plain_tv=baseline,trained_tv=final,
                    plain_sq=(baseline-target).square(),trained_sq=(final-target).square(),
                    plain_abs=(baseline-target).abs(),trained_abs=(final-target).abs())
        for key,values in grouped({k:v&use for k,v in groups.items()},edge):
            yield shift,'interface',key,values


def summary(x, frames):
    def ratio(a,b,scale=1.):
        return scale*a/b if b>0 else None
    n = x['n']
    return dict(samples=int(n),frames=frames,active=int(x['active']),
                ce_mean_norm_micro=1.e6*x['s']/n,edge_mean_norm_micro=1.e6*x['t']/n,
                l2_ratio_pct=ratio(np.sqrt(x['tt']),np.sqrt(x['ss']),100),
                projection_pct=ratio(x['st'],x['ss'],100),
                cosine=ratio(x['st'],np.sqrt(x['ss']*x['tt'])),
                mean_local_cosine=ratio(x['cosine'],x['active']),
                opposed_pct=ratio(x['opposed'],x['active'],100),
                reversed_pct=ratio(x['reversed'],x['active'],100),
                stronger_pct=ratio(x['stronger'],x['active'],100),
                incident_retained_pct=ratio(x['t'],x.get('incident',0),100),
                **{k:(x[k]/frames if k in x else None) for k in ('ce_loss','edge_loss','trained_loss')},
                **{k:(x[k]/n if k in x else None) for k in ('ref_tv','plain_tv','trained_tv',
                    'plain_sq','trained_sq','plain_abs','trained_abs')})


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    train,_ = b.scene_split(pack['scenes'],5)
    teacher,_ = city.load(Path('work_dirs/v106_teacher.pt'),train,pack['gt_paths'])
    models = {(s,m):load(s,m,pack) for s in (0,1) for m in ('plain','edge')}
    totals = defaultdict(lambda:defaultdict(float))
    frames = defaultdict(int)
    for j,i in enumerate(train):
        scene = pack['scenes'][i]
        if j%40==0:
            print(j,scene,flush=True)
        for scope in ('all',scene):
            frames[scope]+=1
        feat = pack['feats'][i].float()
        logits = {k:net.lifter.s_vis(net.depth_conv(feat)[:,b.D_BINS:]) for k,net in models.items()}
        points = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
        with np.load(pack['gt_paths'][i],allow_pickle=False) as gt:
            labels = torch.from_numpy(gt['semantics'])
            valid = torch.from_numpy(gt['mask_camera'].astype(bool))
        center = b.surface.first_hit(points,labels,valid,b.GRID_CFG)
        surface,_,hits = b.surface.surface_targets(points,labels,valid,b.GRID_CFG,return_hits=True)
        topo = topology(surface,center,hits)
        for seed in (0,1):
            data = analyze(models[seed,'plain'],logits[seed,'plain'],logits[seed,'edge'],
                           surface,teacher[i],topo)
            for shift,unit,group,values in data:
                for scope in ('all',scene):
                    result = totals[scope,seed,shift,unit,group]
                    for key,value in values.items():
                        result[key] += value
    rows = [dict(scene=scene,seed=seed,shift=shift,unit=unit,group=group,**summary(v,frames[scene]))
            for (scene,seed,shift,unit,group),v in sorted(totals.items())]
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print('Wrote',out,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v110_edge_gradients.csv'))
    run(parser.parse_args().out)
