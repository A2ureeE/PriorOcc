"""Compare first-surface and ray-wide classes with a rendered spatial posterior.

Training only. The four held-out recording groups apply to the local image
heads, not the external spatial weights. Exclude an invisible first occupied
sample rather than looking through it for a more convenient class.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import first_v249 as ray, prior_v221 as f, mass_v229 as mass, audit_v211
c,t,o = mass.c,mass.c.t,f.o
require,digest = c.require,c.digest
WORK = Path('work_dirs/v249')
ROOT = Path('experiment_reports/v249_train')


def target(loc,valid,y,mask):
    """Nearest physical nonempty annotation, or -1 when censored."""
    raw = y.flatten()[loc].long()
    occupied = valid & (raw>=0)&(raw<17)
    first = occupied.long().argmax(1,keepdim=True)
    ok = occupied.any(1)&mask.flatten()[loc].gather(1,first).flatten().bool()
    return torch.where(ok,raw.gather(1,first).flatten(),-1)


class Bank:
    def __init__(self,bank,y):
        self.x,self.d = bank.x,bank.d
        self.y = y
        self.ids = [np.flatnonzero((v>=0).numpy()) for v in y]

    def train(self,ids,seed):
        torch.manual_seed(seed+221)
        prior = f.Prior()
        opt = torch.optim.AdamW(prior.parameters(),lr=.004,weight_decay=.005)
        orders = [t.train.batches(ids,seed,epoch) for epoch in range(f.EPOCHS)]
        cycle = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
        losses = []
        for ep,groups in enumerate(orders):
            vals = []
            rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
            for group in groups:
                chunks = []
                for j in group:
                    indexes = self.ids[j]
                    require(len(indexes)>0,'Missing all first contacts')
                    a = torch.from_numpy(rng.choice(indexes,size=f.SAMPLE,replace=len(indexes)<f.SAMPLE))
                    chunks.append((f.values(self.x[j],a),self.d[j,a],self.y[j,a]))
                x,d,y = [torch.cat(v) for v in zip(*chunks)]
                opt.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(prior.rows(x,d)[0],y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(prior.parameters(),2.,error_if_nonfinite=True)
                opt.step()
                cycle.step()
                vals.append(float(loss.detach()))
            losses.append(float(np.mean(vals)))
        return prior.eval(),losses


def load(seed,device='cuda',work=WORK,out=ROOT):
    meta = json.loads((out/'first.json').read_text())
    file = work/f'first_{seed}.pt'
    require(meta['training_only'] and meta['images']==242 and meta['sources']['prior_v221.py']==digest(Path(f.__file__))
            and meta['sources']['train_v249.py']==digest(Path(__file__)) and
            meta['fits'][str(seed)]['weights']==digest(file),'Unverified image head')
    net = f.Prior()
    net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def collect(source,train,pack,bank):
    model = t.cache.ref.Reference(source).eval()
    front = mass.Front(model,'all_restore',None)
    y,mask = t.train.score_targets(pack,train.ids)
    labels,observations = [],[]
    for j,i in enumerate(train.ids):
        x,k,e = c.frame(train,j,'cpu')
        loc,valid = f.labels.cell_indices(t.space.frustum(k,e))
        loc,valid = o.flatten(loc),o.flatten(valid)
        valid = ray.unique(loc,valid)
        raw = front(x,k,e).float()
        p = raw.softmax(-1).reshape(-1,18)[loc]
        events = ray.render(p,valid)
        u = events.mass.sum(1)
        prob = u/u.sum(1,keepdim=True).clamp_min(1.e-20)
        yi = target(loc,valid,y[i],mask[i])
        labels.append(yi)
        observations.append(prob)
        if j%40==0:
            print('rays',j,int((yi>=0).sum()),flush=True)
    return torch.stack(labels),torch.stack(observations),model.signature['checkpoint']


def records(q,y,name,fold):
    hit = q.gather(1,y[:,None]).flatten()
    good = q.argmax(1)==y
    score = (q.square().sum(1)+1.-2.*hit)
    groups = dict(all=y>=0,vru=(y==2)|(y==6)|(y==7),road=(y>=11)&(y<=14),motor=(y==4)|(y==10)|(y==9)|(y==3)|(y==5))
    for key,use in groups.items():
        if use.any():
            yield dict(model=name,fold=fold,scope=key,n=int(use.sum()),acc=float(good[use].float().mean()),
                       nll=float(-hit[use].clamp_min(1.e-12).log().mean()),brier=float(score[use].mean()))


def main(args):
    require(not args.work.exists() and not args.out.exists(),'Need new output')
    torch.set_num_threads(1)
    data,pack = f.labels.open_train()
    bank = f.Bank()
    labels,rendered,source = collect(args.source,data,pack,bank)
    first = Bank(bank,labels)
    args.out.mkdir(parents=True)
    args.work.mkdir(parents=True)
    files = [Path(__file__),Path(f.__file__),Path(ray.__file__),Path(mass.__file__),f.REPORT]
    meta = dict(training_only=True,images=len(data.ids),source=source,folds={},fits={},
                sources={p.name:digest(p) for p in files},minimum_support=min(map(len,first.ids)))
    for seed in (0,1):
        net,losses = first.train(list(range(len(data.ids))),seed)
        path = args.work/f'first_{seed}.pt'
        torch.save(net.state_dict(),path)
        meta['fits'][seed] = dict(weights=digest(path),losses=losses)
    proof = json.loads(f.REPORT.read_text())
    results = []
    for fold in range(4):
        ids,ev = (np.flatnonzero(g).tolist() for g in [bank.folds!=fold,bank.folds==fold])
        base,old = f.train(bank,ids,0)
        np.testing.assert_allclose(old,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        own,losses = first.train(ids,0)
        meta['folds'][fold] = dict(fit=len(ids),hold=len(ev),losses=losses)
        with torch.no_grad():
            used = labels[ev]>=0
            y = labels[ev][used]
            p = rendered[ev][used]
            results.extend(records(p,y,'spatial',fold))
            for name,net in [('ray',base),('first',own)]:
                q = torch.stack([net.rows(o.flatten(bank.x[j]),bank.d[j])[0].softmax(1) for j in ev])[used]
                results.extend(records(q,y,name,fold))
                mixed = (q*p).sqrt()
                mixed = mixed/mixed.sum(1,keepdim=True).clamp_min(1.e-20)
                results.extend(records(mixed,y,name+'_spatial',fold))
        print(fold,results[-4],flush=True)
    audit_v211.write(args.out/'folds.csv',results)
    meta['stats'] = digest(args.out/'folds.csv')
    (args.out/'first.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for seed in (0,1):
        load(seed,'cpu',args.work,args.out)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=ROOT)
    main(p.parse_args())
