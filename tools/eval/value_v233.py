"""Training-only marginal value of putting a ray vote at a BEV address.

All feature samples are frozen observations. A voxel label can enter only
the loss. No lookups at later cameras, poses or teacher maps are performed.
Each gradient concerns the contribution of the current six images with
the history and the entire spatial/temporal model held fixed.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import lift_v226 as lift, mass_v229 as mass, screen_v231 as ref
from tools.eval import fit_prior_decisions as decision, compare_v223 as c

t,s,o = c.t,c.t.space,lift.o
digest,require = c.digest,c.require
ARCHIVE = Path('work_dirs/v233_teacher')
REPORT = Path('experiment_reports/v233_target.json')


def distribution(head,votes,step):
    paths = torch.cat([votes,votes[:,:2]],1)
    return decision.decision_distribution(head.occupancy(paths,step),head(paths,step))


def risk(head,now,last,maps,k,y,mask):
    """Use every scored site of this frame. Supervise the same MAP split."""
    selected = (mask.flatten()&(y.flatten()<18)).nonzero().flatten()
    label = y.flatten()[selected].long().to(now.device)
    lookup = selected.to(now.device)[None,None]
    pair = t.w.selected_votes(now,last,maps[None,None],lookup)[0]
    return t.fp.tr.objective(distribution(head,pair,k),label)


def source_values(grad,sites,visual,shape,multiplier):
    """Gradient inner product in each addressed column. No 3D teacher tensor."""
    v = o.flatten(visual)
    a = v.index_select(0,sites.ray)
    g = o.flatten(grad).index_select(0,sites.column)
    raw = (a*g).sum(1)*multiplier
    buf = raw.new_zeros(shape)
    buf.flatten().scatter_(0,sites.depth,raw)
    return o.flatten(buf)


def project(model,x,k,e):
    xyz = s.frustum(k,e)
    p,v = s.distributions(model,x)
    physical = lift.physical(xyz)
    inside = s.locations(xyz,keep=physical)
    native = s.locations(xyz)
    chosen = c.quick.sites(xyz,p,'top2')
    total = p.flatten().index_select(0,native.depth).sum()
    accepted = p.flatten().index_select(0,chosen.depth).sum()
    ratio = total/accepted
    return s.pool(chosen,p,v)*ratio,p,v,inside,ratio,physical


def risks(head,now,last,odom,i,gt):
    parts = []
    for k in range(5):
        table = t.fp.indices(odom,k,200,200,now.device).T.long()
        y,mask = (records[i+k] for records in gt)
        parts.append(risk(head,now,last,table,k,y,mask))
    return torch.stack(parts)


def values(model,head,inputs,previous,pose,index,gt,verify=False):
    bev,p,v,inside,ratio,physical = project(model,*inputs)
    bev = bev.detach().requires_grad_(True)
    now = model.spatial(bev)
    losses = risks(head,now,previous,pose,index,gt)
    current,future = losses[0],losses[1:].mean()
    first, = torch.autograd.grad(current,bev,retain_graph=True)
    later, = torch.autograd.grad(future,bev)
    a = source_values(first,inside,v,p.shape,ratio)
    b = source_values(later,inside,v,p.shape,ratio)
    fields = torch.stack([a,b])
    require(torch.isfinite(fields).all() and (fields.abs().sum((1,2))>0).all(),'Invalid task gradient')
    if verify:
        # Compare against independent autograd through a fresh scatter. It
        # need not agree on masked-out context, which never changes here.
        probe = p.detach().clone().requires_grad_()
        x = s.pool(inside,probe,v)*ratio
        direct, = torch.autograd.grad(x,probe,(first+later)*.5)
        torch.testing.assert_close(fields.mean(0),o.flatten(direct),atol=1.e-7,rtol=1.e-4)
        with torch.no_grad():
            raw = mass.pool(s.frustum(inputs[1],inputs[2]),p,v,'all_restore',None)
            torch.testing.assert_close(bev,raw,rtol=2.e-4,atol=.001)
    weight = o.flatten(p*physical)
    avg = (fields*weight).sum(-1,keepdim=True)/weight.sum(-1,keepdim=True).clamp_min(1.e-16)
    projected = (fields-avg)*weight.sqrt()
    angle = torch.nn.functional.cosine_similarity(projected[0].flatten(),projected[1].flatten(),dim=0)
    return (now.detach(),fields.detach().cpu().numpy(),
            dict(current=current.item(),future=future.item(),cosine=float(angle),
                 scale=ratio.item(),norm=projected.square().sum((1,2)).sqrt().tolist()))


def main(args):
    require(not args.out.exists() and not args.report.exists(),'Use a fresh archive')
    torch.set_num_threads(2)
    cuda = args.device=='cuda'
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model = t.cache.ref.Reference(args.source).to(args.device).eval().requires_grad_(False)
    heads,sig = ref.heads()
    head = heads[0].to(args.device).eval().requires_grad_(False)
    train,pack = lift.f.labels.open_train()
    gt = t.train.score_targets(pack,train.ids)
    order = sorted(train.anchors)[:(2 if args.smoke else 206)]
    args.out.mkdir(parents=True)
    path = args.out/'values.npy'
    bank = np.lib.format.open_memmap(path,'w+',dtype=np.float32,shape=(len(order),2,4224,88))
    history,rows = None,[]
    for j,i in enumerate(train.ids):
        x = c.frame(train,j,args.device)
        if train.geometry['gaps'][j,1]==0:
            history = None
        if j in order:
            require(history is not None and train.geometry['gaps'][j].min()>0,'Bad history')
            t.mini_scores.validate_step(train.ids,train.scenes,j,4,train.anchors)
            history,table,info = values(model,head,x,history,t.get_pose(train.geometry,j),i,gt,
                                         verify=len(rows)==0 or args.smoke)
            bank[len(rows)] = table
            rows.append(dict(j=j,scene=str(train.scenes[j]),**info))
            if len(rows)%30==1:
                print(len(rows),rows[-1],flush=True)
            if len(rows)==len(order):
                break
        else:
            with torch.no_grad():
                history = model.spatial(project(model,*x)[0]).detach()
    require(len(rows)==len(order),'Incomplete anchors')
    bank.flush()
    sources = [Path(p) for p in (__file__,lift.__file__,decision.__file__,t.__file__,
                                  t.w.__file__,t.fp.__file__,mass.__file__,t.space.__file__)]
    meta = dict(smoke=args.smoke,device=args.device,train_only=True,source=model.signature['checkpoint'],
                support='all_restore',head_seed=0,temporal=sig,sha=digest(path),archive=digest(t.cache.REPORT),
                programs={p.name:digest(p) for p in sources},rows=rows,
                peak_mib=torch.cuda.max_memory_allocated()/2**20 if cuda else None)
    args.report.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(len(rows),np.mean([r['cosine'] for r in rows]),meta['peak_mib'])


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    a.add_argument('--smoke',action='store_true')
    a.add_argument('--out',type=Path,default=ARCHIVE)
    a.add_argument('--report',type=Path,default=REPORT)
    main(a.parse_args())
