"""One-pass, label-free projection from a learned priority or matched control."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v234 as train, screen_v232 as q

f,v,s = train.f,train.v,train.student
t,c = v.t,v.c
digest,require = v.digest,v.require
REPORT = Path('experiment_reports/v234_train/student.json')


def trained(name,device='cuda',path=REPORT,work=train.WORK):
    info = json.loads(path.read_text())
    item = info['models'][name]
    require(not info['smoke'] and info['training_only'] and info['mode']=='full'
            and info['epochs']==6 and len(item)==1 and item[0]['train']==206
            and item[0]['held']==0 and len(item[0]['loss'])==6,'Not a full training report')
    for module in (s,s.o,s.d,f,train):
        p = Path(module.__file__)
        require(info['sources'][p.name]==digest(p),'Student program changed')
    require(info['sources'][f.REPORT.name]==digest(f.REPORT),'Prior mismatch')
    checkpoint = work/(name+'.pt')
    require(item[0]['checkpoint']==digest(checkpoint),'Student signature mismatch')
    model = s.Priority()
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
    return model.to(device).eval().requires_grad_(False),item[0]['checkpoint']


def grid(model,prior,priority,kind,inverse,x,k,e,check=False):
    xyz = t.space.frustum(k,e)
    p,visual = t.space.distributions(model,x)
    sites = c.quick.sites(xyz,p,'top2')
    if sites.batches!=1:
        raise ValueError('One observation required')
    active = q.effective(xyz,sites)
    native = t.space.locations(xyz)
    scale = p.flatten()[native.depth].sum()/p.flatten()[sites.depth].sum().clamp_min(1.e-20)
    delta = s.changes(priority,prior,x,xyz,p,active,kind,inverse)
    adjusted = p+delta
    out = t.space.pool(sites,adjusted,visual)*scale
    if check:
        require(adjusted.min()>=-1.e-7 and not delta[~active].any()
                and delta.sum(1).abs().max()<2.e-6 and torch.isfinite(out).all(),
                'A bad priority modified the projection')
        original = t.space.pool(sites,p,visual)*scale
        direct = original+t.space.pool(t.space.locations(xyz,keep=active),delta,visual)*scale
        torch.testing.assert_close(out,direct,rtol=1.e-4,atol=5.e-4)
        require((out-original).sum((2,3)).abs().max()/original.abs().sum((2,3)).max()<3.e-6,
                'Changed visual channel totals')
    return out


class Front:
    def __init__(self,model,name,device='cuda',path=REPORT,work=train.WORK):
        self.inverse = name.startswith('invert_')
        self.arm = name.removeprefix('invert_')
        self.kind = self.arm.split('_')[0]
        self.model = model
        self.priority,self.checkpoint = trained(self.arm,device,path,work)
        self.prior = f.load(0).to(device) if self.kind in ('semantic','flat') else None

    def project(self,x,k,e,check=False):
        return grid(self.model,self.prior,self.priority,self.kind,self.inverse,x,k,e,check)

    def __call__(self,x,k,e):
        return self.model.spatial(self.project(x,k,e))[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'New experiment required')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    files = [Path(p.__file__) for p in (s,s.d,s.o,t.space,c.quick,c,q)]
    files.extend([Path(__file__),REPORT])
    for name in args.modes:
        front = Front(model,name)
        with torch.no_grad():
            for j in (2,17,212):
                front.project(*c.frame(data['train'],j),check=True)
        info = dict(arm=name,source=model.signature['checkpoint'],checkpoint=front.checkpoint,
                    geometry='lidar',marginals=front.kind,opposite=front.inverse,
                    programs={p.name:digest(p) for p in files})
        c.run(args.out/name,front,data,gt,heads,args.smoke,info)


if __name__=='__main__':
    ap = ArgumentParser()
    ap.add_argument('--source',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--modes',nargs='+',default=['semantic_common_0','visual_common_0','semantic_mean_0',
                       'flat_common_0','semantic_now_0','position_common_0','invert_semantic_common_0'])
    ap.add_argument('--smoke',action='store_true')
    main(ap.parse_args())
