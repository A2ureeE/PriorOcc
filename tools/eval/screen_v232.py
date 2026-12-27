"""Training-only screen for compressed camera projection, before tuning any readout."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import quadrature_v232 as rule, screen_v231 as earlier
from tools.eval import compare_v223 as c, mass_v229 as mass

t,require,digest,base,o = c.t,c.require,c.digest,earlier.base,rule.o
MODES = ('dense','peaks8','plain4','spread4','peaks16','plain8','balanced8',
         'spread8','inverse8','independent8','reverse8','plain16','spread16')


def effective(xyz,selected):
    # FP32 subtraction can round a point just inside +40 m to address
    # 200. Such an atom was never pooled and cannot donate its weight.
    active = base.physical(xyz)
    accepted = torch.zeros_like(active.flatten()).scatter_(0,selected.depth,True)
    return active & accepted.view_as(active)


def prepare(model,prior,x,k,poses):
    xyz = t.space.frustum(k,poses)
    p,v = t.space.distributions(model,x)
    z,a = prior(x,xyz)
    native = t.space.locations(xyz)
    selected = c.quick.sites(xyz,p,'top2')
    active = effective(xyz,selected)
    def total(sites):
        return p.new_zeros(sites.batches).index_add_(0,sites.column//40000,p.flatten()[sites.depth])
    factor = total(native)/total(selected).clamp_min(1.e-20)
    # Original geometry has a one-sided horizontal underflow band. Preserve
    # those unlabelled context samples, like every retained subfloor peak.
    saved = torch.zeros_like(p.flatten()).scatter_(0,selected.depth,p.flatten()[selected.depth])
    residual = saved.reshape_as(p).masked_fill(active,0.)
    return xyz,p,v,z,a,active,selected,factor,residual


def variant(data,name):
    require(name in MODES,'Unregistered budget')
    xyz,p,v,z,a,active,chosen,factor,residual = data
    if name=='dense':
        return t.space.pool(chosen,p,v)*factor[:,None,None,None],len(chosen.depth),None
    mode = name.rstrip('0123456789')
    k = int(name[len(mode):])
    response = mode if mode in ('independent','reverse') else 'paired'
    plan = o.factorize(p,active,a,z,response)
    style = mode if response=='paired' else 'spread'
    grid = rule.coarsen(plan,k,style)
    weights = o.images(grid.mass,p.shape)+residual
    sites = t.space.locations(xyz,keep=weights>0)
    bev = t.space.pool(sites,weights,v)*factor[:,None,None,None]
    return bev,len(sites.depth),(grid,plan,k,style)


def verify(data,bev,reference,result):
    if result is None:
        return [0.]*6
    rule1,plan,k,mode = result
    original = rule.moments(plan.mass)
    error = (rule.moments(rule1.mass)-original).abs()
    change = float((bev-reference).square().sum().sqrt()/reference.square().sum().sqrt())
    support = int((rule1.mass>0).sum(1).max())
    semantic = (rule.moments(rule1.mobile)-rule.moments(plan.mobile)).abs().amax(0)
    maximum = error.amax(0)
    require((rule1.mass[plan.mass==0]==0).all() and support<=2*k and maximum[0]<2.e-6
            and torch.isfinite(bev).all(),'Budget, support or mass changed')
    require(mode=='peaks' or maximum[1]<1.e-4,'Depth first moment changed')
    require(mode in ('peaks','plain') or (semantic[0]<2.e-6 and semantic[1]<1.e-4),
            'Role moments changed')
    # Verify the camera-feature integral despite overlapping rays.
    shift = (bev-reference).sum((2,3)).abs().max()/reference.abs().sum((2,3)).max()
    require(shift<3.e-6,f'Projection channel sum changed in {mode} k={k}: {float(shift)}')
    return [float(maximum[0]),float(maximum[1]),float(semantic[0]),float(semantic[1]),float(shift),change]


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'Use fresh output')
    torch.set_num_threads(2)
    model,heads = c.models(args.source)
    del heads
    temporal,signature = earlier.heads()
    temporal = [h.cuda() for h in temporal]
    train,pack = earlier.f.labels.open_train()
    positions = earlier.select(train,args.per_scene)
    labels,masks = t.train.score_targets(pack,[train.ids[j] for j in positions])
    prior = earlier.f.load(0).cuda().eval()
    all_counts,costs = [],[]
    for j in positions:
        i = train.ids[j]
        inp = c.frame(train,j)
        data = prepare(model,prior,*inp)
        keep = masks[i] & (labels[i]<18)
        gt = labels[i][keep].long().cuda()
        where = keep.cuda()
        scores,facts = [],[]
        for name in MODES:
            bev,n,result = variant(data,name)
            if name=='dense':
                reference = bev
                if not all_counts:
                    baseline = mass.pool(data[0],data[1],data[2],'all_restore',None)
                    torch.testing.assert_close(bev,baseline,rtol=1.e-4,atol=.001)
            facts.append([n,*verify(data,bev,reference,result)])
            raw = model.spatial(bev)[0][where].float()
            probability = raw.softmax(-1).half()
            decisions = [raw.argmax(1)]+[earlier.study_v213.calibrated(probability,h).long() for h in temporal]
            scores.append(torch.stack([torch.bincount(gt*18+x,minlength=324).reshape(18,18) for x in decisions]))
        all_counts.append(torch.stack(scores).int().cpu().numpy())
        costs.append(facts)
        if len(all_counts)%40==1:
            print('Scored',len(all_counts),flush=True)
    cm,observed = np.array(all_counts),np.asarray(costs)
    args.out.mkdir(parents=True)
    path = args.out/'train.npz'
    np.savez_compressed(path,counts=cm,facts=observed,positions=positions,
                        scenes=np.asarray(train.scenes)[positions],modes=MODES,decisions=earlier.DECISIONS)
    rows = []
    for scene in ('all',*sorted(set(train.scenes))):
        idx = np.asarray([scene=='all' or train.scenes[i]==scene for i in positions])
        score = earlier.score(cm[idx].sum(0))
        for j,arm in enumerate(MODES):
            audit = observed[idx,j]
            rate = float(audit[:,0].sum()/observed[idx,0,0].sum())
            rows.append(dict(scene=scene,mode=arm,current=score[j,0],calibrated=score[j,1:].mean(),
                             ratio=rate,addresses=audit[:,0].mean(),mass=audit[:,1].max(),moment=audit[:,2].max(),
                             semantic=audit[:,3].max(),semantic_moment=audit[:,4].max(),
                             sum_drift=audit[:,5].max(),relative_change=audit[:,6].mean()))
    earlier.audit_v211.write(args.out/'scores.csv',rows)
    files = [path,Path(__file__),Path(rule.__file__),Path(o.__file__),Path(base.__file__),
             Path(earlier.__file__),earlier.f.REPORT]
    meta = dict(frames=len(positions),per_scene=args.per_scene,training_only=True,temporal=signature,
                prior='all six training scenes',files={p.name:digest(p) for p in files})
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print([(r['mode'],round(r['calibrated'],3),round(r['ratio'],3)) for r in rows if r['scene']=='all'])


if __name__=='__main__':
    ap = ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--per-scene',type=int,default=0)
    main(ap.parse_args())
