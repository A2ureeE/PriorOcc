"""Fixed calibration protocol, separating distribution and capacity controls."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v236 as previous, inverse_v237 as allocate

t,c,f,o,q = previous.t,previous.c,previous.f,previous.o,previous.q


def project(model,prior,x,k,e,name,verify=False):
    xyz = t.space.frustum(k,e)
    p,v = t.space.distributions(model,x)
    selected = c.quick.sites(xyz,p,'top2')
    active = q.effective(xyz,selected)
    native = t.space.locations(xyz)
    if selected.batches!=1:
        raise ValueError('Single capture required')
    ratio = p.flatten()[native.depth].sum()/p.flatten()[selected.depth].sum().clamp_min(1.e-20)
    if name.startswith('plain'):
        a,z = None,None
    else:
        z,a = prior(x,xyz)
        z,a = o.flatten(z),o.flatten(a)
    prob,keep = o.flatten(p),o.flatten(active)
    weights,slots = allocate.coarsen(prob,a,z,keep,name)
    grid = torch.where(active,o.images(weights,p.shape),p)
    use = grid.flatten()[selected.depth]>0
    sites = t.space.Sites(selected.depth[use],selected.ray[use],selected.column[use],
                          selected.batches,selected.rays)
    if verify:
        err = (q.rule.moments(weights)-q.rule.moments(prob*keep)).abs().amax(0)
        q.require(err[0]<2.e-6 and err[1]<1.e-4 and (weights[~keep]==0).all()
                  and weights.min()>=0.,'Support or moment error')
    return t.space.pool(sites,grid,v)*ratio


class Front:
    def __init__(self,model,prior,name):
        self.model,self.prior,self.name = model,prior,name

    def __call__(self,x,k,e):
        return self.model.spatial(project(self.model,self.prior,x,k,e,self.name))[0]


def main(args):
    q.require(not args.out.exists() and len(set(args.modes))==len(args.modes)
              and set(args.modes)<=set(allocate.CONTROLS),'Bad controls')
    model,heads = c.models(args.source)
    prior = f.load(0).cuda().requires_grad_(False)
    data,gt = c.observations()
    files = [Path(__file__),Path(allocate.__file__),Path(q.__file__),Path(q.rule.__file__),
             Path(o.__file__),f.REPORT,Path(c.__file__)]
    with torch.no_grad():
        for j in (2,17):
            capture = c.frame(data['train'],j)
            a = project(model,prior,*capture,'matched_full',True)
            b = previous.project(model,prior,*capture,'inverse8')
            torch.testing.assert_close(a,b,atol=1.e-5,rtol=1.e-5)
            for mode in args.modes:
                project(model,prior,*capture,mode,True)
    for name in args.modes:
        source = dict(arm=name,source=model.signature['checkpoint'],geometry='lidar',
                      programs={p.name:q.digest(p) for p in files})
        c.run(args.out/name,Front(model,prior,name),data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=['plain1','plain2','independent','matched_flat','matched_reverse',
                       'matched_near','matched_shift','matched_mirror','fixed','balanced8','plain8'])
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
