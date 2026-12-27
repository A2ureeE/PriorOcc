"""Compare conservative integration, peak selection and semantic budgets."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import screen_v232 as q

t,c,f,o = q.t,q.c,q.earlier.f,q.o


def project(model,prior,x,k,e,name):
    xyz = t.space.frustum(k,e)
    p,v = t.space.distributions(model,x)
    selected = c.quick.sites(xyz,p,'top2')
    active = q.effective(xyz,selected)
    native = t.space.locations(xyz)
    # All versions use the same scale. The six-camera B1 sum is reduced
    # in blocks instead of atomically accumulating into a single scalar.
    if selected.batches!=1:
        raise ValueError('Single capture required')
    ratio = p.flatten()[native.depth].sum()/p.flatten()[selected.depth].sum().clamp_min(1.e-20)
    if name=='dense':
        return t.space.pool(selected,p,v)*ratio
    mode = name.rstrip('0123456789')
    slots = int(name[len(mode):])
    if mode in ('plain','peaks'):
        mass = o.flatten(p*active)
        if mode=='plain':
            allocation = torch.full((len(mass),1),slots,dtype=torch.long,device=mass.device)
            weights = q.rule.integrate(mass,allocation,slots)
        else:
            a,b = mass.topk(slots,1)
            weights = torch.zeros_like(mass).scatter(1,b,a)
            weights *= mass.sum(1,keepdim=True)/a.sum(1,keepdim=True).clamp_min(1.e-20)
    else:
        z,a = prior(x,xyz)
        response = mode if mode in ('independent','reverse') else 'paired'
        plan = o.factorize(p,active,a,z,response)
        style = mode if response=='paired' else 'spread'
        weights = q.rule.coarsen(plan,slots,style).mass
    # Retain subfloor and horizontal context from the original address list.
    grid = torch.where(active,o.images(weights,p.shape),p)
    use = grid.flatten()[selected.depth]>0
    sites = t.space.Sites(selected.depth[use],selected.ray[use],selected.column[use],
                          selected.batches,selected.rays)
    return t.space.pool(sites,grid,v)*ratio


class Front:
    def __init__(self,model,prior,name):
        if name not in q.MODES:
            raise ValueError('Unknown integration method')
        self.name,self.model,self.prior = name,model,prior

    def __call__(self,x,k,e):
        return self.model.spatial(project(self.model,self.prior,x,k,e,self.name))[0]


@torch.no_grad()
def main(args):
    q.require(not args.out.exists() and len(set(args.modes))==len(args.modes),'New experiment required')
    model,heads = c.models(args.source)
    prior = f.load(0).cuda()
    data,gt = c.observations()
    test = c.frame(data['train'],2)
    ref = q.prepare(model,prior,*test)
    files = [Path(__file__),Path(q.__file__),Path(q.rule.__file__),f.REPORT,Path(c.__file__)]
    for name in args.modes:
        a = project(model,prior,*test,name)
        b = q.variant(ref,name)[0]
        q.require((a-b).norm()/b.norm()<5.e-4,'Deployment path diverged from training screen')
        source = dict(arm=name,source=model.signature['checkpoint'],geometry='lidar',
                      programs={p.name:q.digest(p) for p in files})
        with torch.enable_grad():
            c.run(args.out/name,Front(model,prior,name),data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=['inverse8','plain4','spread8','independent8','peaks8'])
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
