"""Leave one training recording out of every local fitting step.

No temporal configurations, priors or context averages learned on all
training logs may enter a held-out prediction. The external pretrained
R50/BEV checkpoint is the same across folds. Its pretraining split is
not redefined by this diagnostic.
"""
from argparse import ArgumentParser
from pathlib import Path
import gc
import time
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import folds_v255 as outer, compare_v245 as v, compare_v242 as dyn
from tools.eval import compare_v236 as joint, mass_v229 as geo

c,t,f,o,tr = v.c,v.t,v.f,v.o,v.tr
require,digest = c.require,c.digest
ARMS = ('geometry','inverse','adaptive','average')
BOTH = ('base','only_prior')


def backbone(source):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return t.cache.ref.Reference(source).cuda().eval().requires_grad_(False)


@torch.no_grad()
def estimate(model,prior,data,train):
    """Historical comparison only, re-estimate each table without held logs."""
    rows = []
    for j in sorted(set(train)&data.anchors):
        x,k,e = c.frame(data,j)
        xyz = t.space.frustum(k,e)
        p,_ = t.space.distributions(model,x)
        keep = dyn.q.effective(xyz,c.quick.sites(xyz,p,'top2'))
        z,a = prior(x,xyz)
        slots,alpha = dyn.blend.profile(o.flatten(p),o.flatten(keep),o.flatten(a),o.flatten(z))
        rows.append(torch.cat([slots.float().T,alpha.T],0))
    return torch.stack(rows).mean(0)


class View:
    def __init__(self,model,prior,arm,moments=None):
        self.model,self.prior,self.arm = model,prior,arm
        require(arm in ARMS and ((moments is not None)==(arm=='average')),'Unexpected position dependence')
        if arm=='geometry':
            self.spatial = geo.Front(model,'all_restore',None)
        elif arm=='inverse':
            self.spatial = joint.Front(model,prior,'inverse8')
        else:
            self.spatial = dyn.Front(model,prior,'pixel' if arm=='average' else 'control',moments)

    def __call__(self,x,k,e):
        xyz = t.space.frustum(k,e)
        p = t.space.distributions(self.model,x)[0]
        loc,keep = f.labels.cell_indices(xyz)
        z,a = self.prior(x,xyz)
        trace = tr.reduce(o.flatten(p),o.flatten(keep),o.flatten(loc),o.flatten(z),o.flatten(a),'paired',2)
        return self.spatial(x,k,e),trace.half()


def begin(data,j,prev):
    cold = not bool(data.geometry['gaps'][j,1])
    require(cold==(j==0 or data.scenes[j]!=data.scenes[j-1]) and (cold or prev==j-1),
            'A recording boundary was crossed')
    return cold


@torch.no_grad()
def samples(obs,data,gt,train,seeds):
    labels,masks = gt
    require(len(train)>0 and set(labels)==set(masks)=={data.ids[j] for j in train},
            'Label dictionary crosses fold')
    n = len(set(train)&data.anchors)
    shape = (n,5,t.train.SAMPLES)
    bank = {s:(torch.empty(*shape,4,38,dtype=torch.float16),torch.empty(*shape,dtype=torch.long)) for s in seeds}
    at,prev = 0,None
    for j in train:
        cold = begin(data,j,prev)
        raw,field = obs(*c.frame(data,j))
        if j in data.anchors:
            t.mini_scores.validate_step(data.ids,data.scenes,j,4,data.anchors)
            require(not cold and j>=2 and data.geometry['gaps'][j].min()>0,'No history')
            i = data.ids[j]
            pose = t.get_pose(data.geometry,j)
            maps = torch.stack([t.fp.indices(pose,k,200,200,'cuda').T for k in range(5)]).long()
            for s in seeds:
                ids,y = t.draws([labels[i+k] for k in range(5)],[masks[i+k] for k in range(5)],j,s)
                ids = ids.cuda()
                votes = t.w.selected_votes(raw[None],last[None],maps[None],ids[None])
                trace = tr.gather(field,old,maps,ids,2)
                bank[s][0][at].copy_(torch.cat([votes.half(),trace],-1))
                bank[s][1][at].copy_(y)
            at += 1
        prev,last,old = j,raw,field
    require(at==n and n>0,'Missing training starts')
    return bank


def fit(obs,data,targets,train,seeds,modes=BOTH):
    bank = samples(obs,data,targets,train,seeds)
    heads,meta = {},{}
    for s in seeds:
        xy = bank.pop(s)
        for name in modes:
            key = name+str(s)
            heads[key],meta[key] = v.fit(xy,s,name,False)
        del xy
    return heads,meta


@torch.inference_mode()
def score(obs,data,gt,hold,heads):
    labels,masks = gt
    require(len(hold)>0 and set(labels)==set(masks)=={data.ids[j] for j in hold},
            'Scoring labels do not match fold')
    options = ('history','single','erase')
    names = [name+'-'+view for name in heads for view in options]
    tally = np.zeros((len(names),len(hold),5,18,18),dtype=np.int32)
    states = {}
    configs = {key:t.kernel.prepare(head) for key,(head,_) in heads.items()}
    prev = None
    for slot,j in enumerate(hold):
        cold = begin(data,j,prev)
        raw,trace = obs(*c.frame(data,j))
        pose = t.get_pose(data.geometry,j)
        plain = raw.softmax(-1).half().contiguous()
        simple = (plain if cold else states['raw'],plain)
        answers = []
        for key,(_,mod) in heads.items():
            now = plain if mod.mode=='base' else mod.volume(raw,trace,2)
            pair = (now if cold else states[key],now)
            config = configs[key]
            cur = t.kernel.predict(pair,pose,config,first=cold)
            first = t.kernel.predict((now,now),pose,config,first=True)
            erased = t.kernel.predict(simple,pose,config,first=cold)
            if cold:
                require(torch.equal(cur,first),'First-frame history leak')
            if mod.mode=='base':
                require(torch.equal(cur,erased),'Base sees extra evidence')
            answers.extend([value.cpu().numpy() for value in (cur,first,erased)])
            states[key] = now
        states['raw'],prev = plain,j
        for k in range(5 if j in data.anchors else 1):
            t.mini_scores.validate_step(data.ids,data.scenes,j,k,data.anchors)
            i = data.ids[j+k]
            for n,arr in enumerate(answers):
                tally[n,slot,k] = t.mini_scores.confusion(labels[i].numpy(),masks[i].numpy(),arr[k])
    require(np.array_equal(tally.sum(-1),np.broadcast_to(tally[0].sum(-1),tally.shape[:-1])),'Mask depends on method')
    return names,tally


def subset(data,gt,positions):
    return tuple({data.ids[j]:values[data.ids[j]] for j in positions} for values in gt)


def save(out,data,fold,train,hold,names,counts,heads,meta):
    out.mkdir(parents=True)
    filename = out/'counts.npz'
    np.savez_compressed(filename,cm=counts,modes=np.asarray(names),positions=np.asarray(hold),
                        indices=np.array(data.ids)[hold],scenes=np.array(data.scenes)[hold],
                        tokens=np.array(data.geometry['tokens'])[hold],
                        anchor=np.asarray([j in data.anchors for j in hold]),
                        first=np.asarray([not data.geometry['gaps'][j,1] for j in hold]))
    meta.update(fold=fold,train=train,hold=hold,counts=digest(filename),
                fit_anchors=len(set(train)&data.anchors),hold_anchors=len(set(hold)&data.anchors),training=heads)
    (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'New comparison only')
    model = backbone(args.source)
    data,pack = f.labels.open_train()
    labels = t.train.score_targets(pack,data.ids)
    folds = outer.grouping(data)
    files = [Path(x.__file__) for x in (outer,v,c,t,f,tr,dyn,joint,geo)]+[Path(__file__),outer.REPORT]
    programs = {str(path):digest(path) for path in files}
    for fold in args.folds:
        train,hold = outer.split(data,folds,fold)
        prior = outer.load(fold,data,train,hold)
        for arm in args.arms:
            start = time.monotonic()
            moments = estimate(model,prior,data,train) if arm=='average' else None
            obs = View(model,prior,arm,moments)
            heads,training = fit(obs,data,subset(data,labels,train),train,args.seeds)
            names,counts = score(obs,data,subset(data,labels,hold),hold,heads)
            rec = dict(arm=arm,source=model.signature['checkpoint'],seeds=args.seeds,inputs=programs,
                       average_positions=arm=='average',elapsed=time.monotonic()-start)
            save(args.out/arm/str(fold),data,fold,train,hold,names,counts,training,rec)
            print(fold,arm,len(train),len(hold),round(rec['elapsed'],1),flush=True)
            gc.collect()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1],choices=(0,1))
    p.add_argument('--folds',nargs='+',type=int,default=list(range(4)),choices=range(4))
    main(p.parse_args())
