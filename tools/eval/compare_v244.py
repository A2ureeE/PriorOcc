"""Can context below the physical volume be separated from on-ray evidence?

All variants score the full test set and refit the same two temporal heads.
No site above the lower boundary is selected by a ground or object label.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v240 as fit, compare_v242 as blend

c,t,q,o = fit.c,fit.t,fit.q,fit.o
require,digest = c.require,c.digest
MODES = ('full_top2','full_other','full_soft','full_trim','full_row','full_drop','full_raw',
         'full_role','full_mirror','paired_other','pixel_other','dense_other','dense_soft','pixel_soft')


def context(p,xyz,ground,mode):
    """Choose low addresses. Soft foreground support changes only low mass."""
    if mode not in ('other','raw','role','row','top2','drop','mirror','trim','soft'):
        raise ValueError('Unknown low context')
    if mode=='soft':
        return c.quick.sites(xyz,p,'native'),torch.where(xyz[...,2]<-1.,1.-ground[:,None],1.)
    rule = {'raw':'other','role':'other','row':'other','mirror':'other','trim':'other2'}.get(mode,mode)
    if mode=='mirror':
        ground = ground.roll(22,2)
    return c.quick.sites(xyz,p,rule,ground),None


class Front:
    def __init__(self,model,name):
        self.name,self.model = name,model
        self.main,self.context = name.split('_')
        self.prior = fit.f.load(0).cuda().eval().requires_grad_(False)
        self.policy,self.id = fit.load('full_agree_0') if self.main=='full' else (None,None)
        self.weight = c.train_weight().cuda()
        self.ref = None
        if self.context=='row':
            meta = json.loads((c.quick.prior.OUTPUT/'summary.json').read_text())['identity']
            rows = c.quick.prior.read(meta)[1]
            self.ref = rows.mean(0).reshape(6,16,1).expand(-1,-1,44).cuda()
        if self.main=='pixel':
            meta = json.loads(Path('experiment_reports/v242/schedule.json').read_text())
            require(meta['anchors']==206,'Partial schedule')
            self.schedule = blend.blend.from_moments(torch.tensor(meta['mean'],device='cuda'),'pixel')

    def project(self,x,k,e,verify=False):
        xyz = t.space.frustum(k,e)
        p,v = t.space.distributions(self.model,x)
        native = t.space.locations(xyz)
        require(native.batches==1,'Scale one sample at a time')
        ground = None
        if self.context=='row':
            ground = self.ref
        elif self.context=='role':
            ground = self.prior(x,xyz)[0].softmax(1)[:,11:15].sum(1)
        elif self.context not in ('drop','top2'):
            ground = c.quick.prior.predict(x,self.weight)
        sites,scale = context(p,xyz,ground,self.context)
        active = q.effective(xyz,sites)
        mass = o.flatten(p*active)
        if self.main=='full':
            w,_ = fit.allocation(x,xyz,p,active,self.prior,self.policy)
        elif self.main=='paired':
            z,a = self.prior(x,xyz)
            w = q.rule.coarsen(o.factorize(p,active,a,z),8,'inverse').mass
        elif self.main=='pixel':
            w = blend.blend.mix(mass,*self.schedule)
        elif self.main=='dense':
            w = mass
        else:
            raise ValueError('Unknown physical projection')
        retained = p if scale is None else p*scale
        a,b = p.flatten()[native.depth].sum(),retained.flatten()[sites.depth].sum()
        ratio = a/b.clamp_min(1.e-20) if self.context!='raw' else torch.ones_like(a)
        grid = torch.where(active,o.images(w,p.shape),retained)
        used = grid.flatten()[sites.depth]>0
        loc = t.space.Sites(sites.depth[used],sites.ray[used],sites.column[used],1,sites.rays)
        if verify:
            err = (q.rule.moments(w)-q.rule.moments(mass)).abs().amax(0)
            require(err[0]<2.e-6 and err[1]<1.e-4 and w.min()>=0 and (w[~o.flatten(active)]==0).all(),
                    'Nonphysical redistribution')
            torch.testing.assert_close(grid.flatten()[loc.depth].sum(),b,rtol=2.e-6,atol=1.e-6)
            require(torch.equal(active,q.effective(xyz,native)),'Unexpected physical selection')
        return t.space.pool(loc,grid,v)*ratio,(len(loc.depth),ratio)

    def __call__(self,x,k,e):
        return self.model.spatial(self.project(x,k,e)[0])[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Fresh trials only')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    for name in args.modes:
        front = Front(model,name)
        files = [Path(x.__file__) for x in (fit,blend,c,c.quick)]+[Path(__file__),fit.REPORT,
                 c.quick.prior.OUTPUT/'summary.json',fit.f.REPORT,Path('experiment_reports/v242/schedule.json')]
        probes = []
        with torch.inference_mode():
            for j in [2,17,212]:
                _,(n,ratio) = front.project(*c.frame(data['train'],j),verify=True)
                probes.append([n,float(ratio)])
        source = dict(arm=name,source=model.signature['checkpoint'],geometry='lidar',probes=probes,
                      policy=front.id,inputs={str(p):digest(p) for p in files})
        c.run(args.out/name,front,data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
