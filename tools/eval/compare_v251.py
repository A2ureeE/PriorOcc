"""First-visible categories updated only by evidence beyond the usual location."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v249 as parent, ratio_v251 as ratio

v,ray,o,c,t,f = parent.v,parent.ray,parent.o,parent.c,parent.t,parent.f
require,digest = c.require,c.digest


def adjusted(raw,loc,use,q,baseline,mode,verify=False):
    """Preserve hit versus miss, class-conditional depths and hidden marginals."""
    p = raw.float().reshape(-1,18).softmax(1)
    along = p[loc]
    initial = ray.render(along,use)
    amount = initial.mass.sum(1)
    spatial = amount/amount.sum(1,keepdim=True).clamp_min(1.e-20)
    desired = ratio.tilt(spatial,q,baseline,mode)
    target = ray.change(initial,desired,'conditional')
    out,weight = ray.deposit(ray.proposal(along,use,target),loc,use,p)
    stats = None
    if verify:
        total = (target.mass.sum((1,2))+target.miss[:,0]-1.).abs().max()
        volume = (out.sum(1)-1.).abs().max()
        require(torch.isfinite(out).all() and out.min()>=0 and max(total,volume)<1.e-5,
                'Invalid posterior')
        require(torch.equal(out[weight[:,0]==0],p[weight[:,0]==0]),'Unseen volume changed')
        stats = [float(total),float(volume),float(.5*(out-p).abs().sum()),
                 float(.5*(desired-spatial).abs().sum())]
    updated = torch.where(weight>0,out.clamp_min(1.e-30).log(),raw.reshape(-1,18).float())
    return updated.reshape_as(raw),stats


class Front:
    def __init__(self,model,origin,mode,seed):
        self.model,self.mode = model,mode
        self.visual = v.source.build(model,origin)
        self.prior = parent.learned.load(seed)
        self.mean = ratio.average(ratio.load(seed),mode)
        if mode=='roll':
            self.mean = self.roll(self.mean)

    @staticmethod
    def roll(x):
        return x.reshape(6,16,44,17).roll(22,2).reshape(-1,17)

    def project(self,x,k,e,verify=False):
        xyz = t.space.frustum(k,e)
        loc,valid = map(o.flatten,f.labels.cell_indices(xyz))
        use = ray.unique(loc,valid)
        z,_ = self.prior(x,xyz)
        q = o.flatten(z).softmax(1)
        if self.mode=='roll':
            q = self.roll(q)
        raw = self.visual(x,k,e)
        return adjusted(raw,loc,use,q,self.mean,self.mode,verify)

    def __call__(self,x,k,e):
        return self.project(x,k,e)[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Fresh audit only')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    folder = Path('experiment_reports')/v.source.ORIGINS[args.origin]
    for name in args.modes:
        front = Front(model,args.origin,name,args.seed)
        files = [Path(x.__file__) for x in (c,t,ray,parent,parent.learned,v.source,ratio)]
        files += [Path(__file__),ratio.OUT/'summary.json',parent.learned.ROOT/'first.json',folder/'results.json']
        with torch.inference_mode():
            checks = [front.project(*c.frame(data['train'],j),verify=True)[1] for j in (2,17,212)]
        rec = dict(arm=name,source=model.signature['checkpoint'],seed=args.seed,origin=args.origin,
                   geometry='lidar',probes=checks,inputs={str(p):digest(p) for p in files})
        c.run(args.out/name,front,data,gt,heads,args.smoke,rec)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=ratio.MODES,required=True)
    p.add_argument('--origin',choices=list(v.source.ORIGINS),default='pixel')
    p.add_argument('--seed',type=int,choices=(0,1),default=0)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
