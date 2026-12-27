"""Check whether the 2D semantic classifier is needed to select scale."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v237 as base, mixing_v242 as blend

t,c,f,o,q = base.t,base.c,base.f,base.o,base.q
require,digest = q.require,q.digest


@torch.no_grad()
def estimate(model,prior,data,smoke):
    require(data.name=='train','No validation schedules')
    rows = []
    for j in sorted(data.anchors)[:(3 if smoke else 206)]:
        x,k,e = c.frame(data,j)
        xyz = t.space.frustum(k,e)
        p,_ = t.space.distributions(model,x)
        keep = q.effective(xyz,c.quick.sites(xyz,p,'top2'))
        z,a = prior(x,xyz)
        n,w = blend.profile(o.flatten(p),o.flatten(keep),o.flatten(a),o.flatten(z))
        rows.append(torch.cat([n.float().T,w.T],0))
    return torch.stack(rows).mean(0)


def project(model,prior,x,k,e,mode,moments,verify=False):
    xyz = t.space.frustum(k,e)
    p,v = t.space.distributions(model,x)
    selected = c.quick.sites(xyz,p,'top2')
    require(selected.batches==1,'One frame required')
    active = q.effective(xyz,selected)
    native = t.space.locations(xyz)
    ratio = p.flatten()[native.depth].sum()/p.flatten()[selected.depth].sum().clamp_min(1.e-20)
    prob,keep = o.flatten(p),o.flatten(active)
    if mode in ('fixed','pixel','row'):
        n,alpha = blend.from_moments(moments,mode)
    else:
        a,z = None,None
        if mode!='uncertainty':
            z,a = prior(x,xyz)
            a,z = o.flatten(a),o.flatten(z)
        n,alpha = blend.predicted(prob,keep,a,z,mode)
    mass = prob*keep
    weights = blend.mix(mass,n,alpha)
    grid = torch.where(active,o.images(weights,p.shape),p)
    use = grid.flatten()[selected.depth]>0
    sites = t.space.Sites(selected.depth[use],selected.ray[use],selected.column[use],
                          selected.batches,selected.rays)
    if verify:
        err = (q.rule.moments(weights)-q.rule.moments(mass)).abs().amax(0)
        require(err[0]<2.e-6 and err[1]<1.e-4 and (weights[~keep]==0).all()
                and weights.min()>=0. and (weights>0).sum(1).max()<=16,'Support or moment error')
    return t.space.pool(sites,grid,v)*ratio


class Front:
    def __init__(self,model,prior,mode,moments):
        self.model,self.prior,self.mode,self.moments = model,prior,mode,moments

    def __call__(self,x,k,e):
        return self.model.spatial(project(self.model,self.prior,x,k,e,self.mode,self.moments))[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes)
            and set(args.modes)<=set(blend.MODES),'Invalid experiment')
    model,heads = c.models(args.source)
    prior = f.load(0).cuda().requires_grad_(False)
    data,gt = c.observations()
    files = [Path(__file__),Path(blend.__file__),Path(q.__file__),Path(q.rule.__file__),
             Path(o.__file__),f.REPORT,Path(c.__file__)]
    moments = estimate(model,prior,data['train'],args.smoke)
    with torch.no_grad():
        for j in (2,17):
            capture = c.frame(data['train'],j)
            grid = project(model,prior,*capture,'control',moments,True)
            target = base.project(model,prior,*capture,'matched_flat',True)
            require((grid-target).norm()/target.norm()<1.e-4,'Not the same two-scale measure')
            for mode in args.modes:
                project(model,prior,*capture,mode,moments,True)
    args.out.mkdir(parents=True)
    path = args.out/'schedule.json'
    path.write_text(json.dumps(dict(anchors=3 if args.smoke else 206,mean=moments.cpu().tolist()))+'\n')
    for name in args.modes:
        source = dict(arm=name,source=model.signature['checkpoint'],geometry='lidar',schedule=digest(path),
                      programs={p.name:digest(p) for p in files})
        c.run(args.out/name,Front(model,prior,name,moments),data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=blend.MODES)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
