"""Which part of the pre-lift prior contributes beyond image position?"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v248 as fit, compare_v247 as crossed

v,tr,c,t,f = crossed.v,crossed.tr,crossed.c,crossed.t,crossed.f
o,require,digest = v.o,c.require,c.digest
MODES = ('paired','seed1','independent','reverse','uniform','within','roll','camera','position',
         'depth','direction','unweighted','uniform_image')


def equalize(z):
    """Erase class identity inside three groups without changing group totals."""
    role = torch.tensor(tr.GROUP[:17],device=z.device)
    mask = torch.nn.functional.one_hot(role,3).float()
    totals = z.softmax(-1)@mask
    return (totals/mask.sum(0)).index_select(1,role).clamp_min(1.e-30).log()


def intervene(z,a,mode):
    if mode=='uniform':
        return torch.zeros_like(z),torch.zeros_like(a)
    if mode=='uniform_image':
        return torch.zeros_like(z),a
    if mode=='within':
        return equalize(z),a
    if mode in ('roll','camera'):
        dim,d = (2,22) if mode=='roll' else (0,3)
        def shift(x):
            return x.view(6,16,44,-1).roll(d,dim).reshape_as(x)
        return shift(z),shift(a)
    if mode in MODES:
        return z,a
    raise ValueError('Unrecognized intervention')


class Observe(crossed.Observe):
    def __init__(self,model,origin,mode,factor):
        super().__init__(model,origin,'only_prior',factor)
        self.kind = mode
        if mode in ('position','depth','direction'):
            self.alt = fit.load(mode)
        if mode=='seed1':
            self.prior = f.load(1).cuda().eval().requires_grad_(False)

    def image_cues(self,x,xyz,p):
        d = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
        if self.kind=='position':
            q,a = self.alt
            return q.clamp_min(1.e-30).log(),a
        feature = o.flatten(x)
        if self.kind in ('depth','direction'):
            z,a = self.alt.rows(fit.control.instead(feature,p,self.kind),d)
        else:
            z,a = self.prior.rows(feature,d)
        return intervene(z,a.sigmoid(),self.kind)

    def __call__(self,x,k,e):
        xyz = t.space.frustum(k,e)
        p = o.flatten(t.space.distributions(self.model,x)[0])
        loc,keep = f.labels.cell_indices(xyz)
        z,a = self.image_cues(x,xyz,p)
        scheme = self.kind if self.kind in ('independent','reverse') else 'paired'
        if self.kind=='unweighted':
            active = o.flatten(keep)
            p = active.float()*(p*active).sum(1,keepdim=True)/active.sum(1,keepdim=True).clamp_min(1)
        field = tr.reduce(p,o.flatten(keep),o.flatten(loc),z,a,scheme,self.factor).half()
        return self.front(x,k,e),field


def assess(obs,origin,data,gt,frozen,out,smoke):
    start = time.monotonic()
    bank = v.sample(obs,data['train'],gt['train'],smoke)
    heads,training = {},{}
    for s in t.SEEDS:
        heads[s],training[s] = v.fit(bank.pop(s),s,'only_prior',smoke)
    seconds = time.monotonic()-start
    metrics,checks = v.evaluate(out,obs,data['test'],gt['test'],heads,frozen,smoke)
    folder = Path('experiment_reports')/crossed.ORIGINS[origin]
    rec = json.loads((folder/'results.json').read_text())
    require(rec['counts']==digest(folder/'counts.npz') and rec['provenance']['source']==obs.model.signature['checkpoint'],
            'Wrong camera or counts')
    with np.load(folder/'counts.npz',allow_pickle=False) as prev, np.load(out/'counts.npz',allow_pickle=False) as new:
        reference = prev['cm'][list(prev['modes']).index('static'),new['positions']]
        delta = np.abs(new['cm'][0]-reference).sum()/(2*reference.sum())
        require(delta<1.e-4,'Different visual projection')
        checks['static'] = float(delta)
    files = [Path(x.__file__) for x in (v,tr,c,v.source,t,o,f,fit,crossed)]+[f.REPORT,fit.OUT,Path(__file__),
                 folder/'results.json']
    meta = dict(origin=origin,arm=obs.kind,factor=obs.factor,geometry='lidar',
                source=obs.model.signature['checkpoint'],sources={str(p):digest(p) for p in files})
    res = dict(provenance=meta,training=training,smoke=smoke,camera=digest(t.cache.REPORT),
               metrics=metrics,checks=checks,counts=digest(out/'counts.npz'),fit_seconds=seconds,
               seconds=time.monotonic()-start)
    (out/'results.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(out.name,round(res['seconds'],1),*[round(np.mean([metrics['fitted'+str(s)][k] for s in t.SEEDS]),4)
          for k in ('now','future_mean','two_seconds')],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    p.add_argument('--origin',choices=list(crossed.ORIGINS),default='pixel')
    p.add_argument('--factor',type=int,default=2,choices=(1,2,4,8))
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'Fresh runs required')
    model,frozen = c.models(args.source)
    data,gt = c.observations()
    for mode in args.modes:
        obs = Observe(model,args.origin,mode,args.factor)
        assess(obs,args.origin,data,gt,frozen,args.out/mode,args.smoke)
        gc.collect()
