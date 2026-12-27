"""Decode one spatial posterior, revise first-hit events and re-use time paths."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v247 as crossed, train_v249 as learned

v,ray,f,o,t,c = crossed.v,learned.ray,learned.f,learned.o,learned.t,learned.c
require,digest = c.require,c.digest


def update(raw,loc,use,q,p,mode,verify=False):
    """Use the same geometry and hidden background for all class targets."""
    base = raw.float().reshape(-1,18).softmax(1)
    group = torch.nn.functional.one_hot(torch.tensor(v.tr.GROUP[:17],device=raw.device),3).float()
    observations = base[loc]
    initial = ray.render(observations,use)
    target = ray.change(initial,q,mode,p,group)
    post = ray.proposal(observations,use,target)
    new,count = ray.deposit(post,loc,use,base)
    if verify:
        a = (target.mass.sum((1,2))+target.miss[:,0]-1.).abs().max()
        b = (new.sum(1)-1.).abs().max()
        d = ray.proposal(observations,use,initial)
        e = (observations-d).abs().max()
        require(torch.isfinite(new).all() and new.min()>=0 and max(a,b,e)<1.e-5,
                'Invalid probabilities or failed round trip')
        require(torch.equal(new[count[:,0]==0],base[count[:,0]==0]),'Unobserved world changed')
        stats = [float(a),float(b),float(e),int((count>0).sum()),
                 float(.5*(new-base).abs().sum()),float(.5*(target.mass-initial.mass).abs().sum())]
    else:
        stats = None
    # Preserve original logits exactly where no camera reaches this location.
    out = torch.where(count>0,new.clamp_min(1.e-30).log(),raw.reshape(-1,18).float())
    return out.reshape_as(raw),stats


class Front:
    def __init__(self,model,origin,mode,seed=0):
        self.model = model
        self.source,self.rule = mode.split('-')
        require(self.source in ('ray','first','roll','neutral') and self.rule in ray.MODES,'Unknown hypothesis')
        self.visual = v.source.build(model,origin)
        self.prior = (f.load(seed).cuda().eval().requires_grad_(False) if self.source=='ray'
                      else learned.load(seed))

    def project(self,x,k,e,verify=False):
        xyz = t.space.frustum(k,e)
        p = o.flatten(t.space.distributions(self.model,x)[0])
        loc,valid = f.labels.cell_indices(xyz)
        loc,valid = o.flatten(loc),o.flatten(valid)
        use = ray.unique(loc,valid)
        z,_ = self.prior(x,xyz)
        if self.source=='roll':
            z = z.roll(22,3)
        q = o.flatten(z).softmax(1)
        if self.source=='neutral':
            q = torch.ones_like(q)/17.
        raw = self.visual(x,k,e)
        return update(raw,loc,use,q,p,self.rule,verify)

    def __call__(self,x,k,e):
        return self.project(x,k,e)[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Need new results')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    folder = Path('experiment_reports')/v.source.ORIGINS[args.origin]
    for name in args.modes:
        front = Front(model,args.origin,name,args.seed)
        files = [Path(x.__file__) for x in (c,t,ray,learned,v.source)]+[Path(__file__),f.REPORT,
                 learned.ROOT/'first.json',folder/'results.json']
        with torch.inference_mode():
            stats = [front.project(*c.frame(data['train'],j),verify=True)[1] for j in (2,17,212)]
        rec = dict(arm=name,source=model.signature['checkpoint'],seed=args.seed,origin=args.origin,probes=stats,
                   geometry='lidar',inputs={str(p):digest(p) for p in files})
        c.run(args.out/name,front,data,gt,heads,args.smoke,rec)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',required=True)
    p.add_argument('--origin',choices=list(v.source.ORIGINS),default='pixel')
    p.add_argument('--seed',type=int,choices=(0,1),default=0)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
