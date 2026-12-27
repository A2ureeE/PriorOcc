"""Reload a slot policy without training data and evaluate actual mIoU."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v240 as train, compare_v236 as base

s,cost = train.student,train.cost
f,c,t,q,o = train.f,base.c,base.t,base.q,base.o
require,digest = train.require,train.digest
REPORT = train.OUT/'policy.json'


def load(name,device='cuda',work=train.WORK,report=REPORT):
    info = json.loads(report.read_text())
    files = [f.REPORT,Path(s.__file__),Path(train.__file__),Path(cost.__file__)]
    require(not info['smoke'] and info['training_only'] and
            all(digest(p)==info['sources'][p.name] for p in files),'Not the original trained parameters')
    record = info['models'][name][-1]
    path = work/(name+'.pt')
    require(record['fold'] is None and record['n']==206 and len(record['loss'])==6
            and digest(path)==record['checkpoint'],'Partial training or changed weight')
    policy = s.Allocate(name.split('_')[0])
    policy.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return policy.to(device).eval().requires_grad_(False),record['checkpoint']


def allocation(features,xyz,prob,valid,prior,policy,flip=False):
    x = o.flatten(features)
    d = ((xyz[:,-1]-xyz[:,0])/43.5).reshape(-1,3)
    h = xyz[:,0,:,:,2].reshape(-1,1)-d[:,2:]
    z,a = prior.rows(x,d)
    p = o.flatten(prob)
    m,b = cost.roles(p,o.flatten(valid),z,a.sigmoid())
    if policy is None:
        slots = torch.full((len(m),1),7,dtype=torch.long,device=p.device)
    else:
        desc = s.describe(x,d,h,p,z.softmax(1),m,b)
        slots = policy.choose(desc,m,b)
    if flip:
        slots = torch.where((slots>0)&(slots<8),8-slots,slots)
    return cost.budget(m,b,slots),slots


class Front:
    def __init__(self,model,name,device='cuda'):
        self.model,self.name = model,name
        self.prior = f.load(0).to(device).requires_grad_(False)
        self.flip = name.startswith('flip_')
        core = name.removeprefix('flip_')
        self.policy,self.signature = (None,None) if core=='fixed7' else load(core,device)

    def project(self,x,k,e,verify=False):
        xyz = t.space.frustum(k,e)
        p,visual = t.space.distributions(self.model,x)
        selected = c.quick.sites(xyz,p,'top2')
        require(selected.batches==1,'Single observation required')
        valid = q.effective(xyz,selected)
        native = t.space.locations(xyz)
        ratio = p.flatten()[native.depth].sum()/p.flatten()[selected.depth].sum().clamp_min(1.e-20)
        w,a = allocation(x,xyz,p,valid,self.prior,self.policy,self.flip)
        if verify:
            err = (q.rule.moments(w)-q.rule.moments(o.flatten(p*valid))).abs().amax(0)
            require(err[0]<2.e-6 and err[1]<1.e-4 and (w[~o.flatten(valid)]==0).all()
                    and (w>=0.).all() and (w>0).sum(1).max()<=16,'Nonconservative assignment')
        final = torch.where(valid,o.images(w,p.shape),p)
        keep = final.flatten()[selected.depth]>0
        sites = t.space.Sites(selected.depth[keep],selected.ray[keep],selected.column[keep],
                              selected.batches,selected.rays)
        return t.space.pool(sites,final,visual)*ratio,a

    def __call__(self,x,k,e):
        return self.model.spatial(self.project(x,k,e)[0])[0]


def main(args):
    require(not args.out.exists() and len(set(args.modes))==len(args.modes),'New experiments only')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    for name in args.modes:
        front = Front(model,name)
        files = [Path(__file__),Path(cost.__file__),Path(q.rule.__file__),Path(c.__file__),f.REPORT]
        if front.policy is not None:
            files += [REPORT,Path(s.__file__)]
        probes = []
        with torch.no_grad():
            for j in (2,17,212):
                _,slots = front.project(*c.frame(data['train'],j),verify=True)
                probes.append(torch.bincount(slots.flatten(),minlength=9).cpu().tolist())
        source = dict(arm=name,source=model.signature['checkpoint'],geometry='lidar',probe=probes,
                      policy=front.signature,programs={p.name:digest(p) for p in files})
        c.run(args.out/name,front,data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--modes',nargs='+',default=['fixed7','prior_agree_0','geometry_agree_0','full_agree_0',
                   'appearance_agree_0','prior_mean_0','prior_now_0','flip_prior_agree_0'])
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
