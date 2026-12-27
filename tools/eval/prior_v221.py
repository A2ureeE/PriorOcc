"""A single pre-lift semantic appearance prior with depth-specific movable scores.

The six-camera feature extractor stays frozen. Only the training experiment
opens targets. Neither class logits nor scores depend on occupied voxel lists.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import targets_v221 as labels, ownership_v221 as o

require,digest = labels.require,labels.digest
WORK = Path('work_dirs/v221_front')
REPORT = Path('experiment_reports/v221_front.json')
FOLDS = Path('experiment_reports/v217_prior/summary.json')
EPOCHS = 6
SAMPLE = 1536


class Prior(nn.Module):
    """Class mass and a separate order score. One shared image transform."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(259,96),nn.SiLU(),nn.Linear(96,17+88))

    def rows(self,features,direction):
        if features.shape!=(len(direction),256) or direction.shape!=(len(features),3):
            raise ValueError('Expected flattened image features and direction per ray')
        x = torch.cat([F.layer_norm(features.float(),(256,)),direction.float()*4.],dim=1)
        raw = self.net(x)
        return raw[:,:17].float(),raw[:,17:].float()

    def forward(self,x,xyz):
        if (x.ndim!=4 or x.shape[1:]!=(256,16,44) or xyz.shape!=(len(x),88,16,44,3)):
            raise ValueError('Native head expects 88 depths, 256 features and registered rays')
        d = (xyz[:,-1]-xyz[:,0])/43.5
        z,a = self.rows(o.flatten(x),d.reshape(-1,3))
        return o.images(z,x.shape),o.images(a.sigmoid(),x.shape)


def objective(z,a,y,p):
    q,w = labels.marginals(y,p)
    ce = -(z.log_softmax(-1)*q).sum()/q.sum().clamp_min(1.)
    mobile = labels.movable(y)
    bce = (F.binary_cross_entropy_with_logits(a,mobile.float(),reduction='none')*w).sum()/w.sum().clamp_min(1.)
    pos,neg = w*mobile,w*(~mobile)
    u,v = pos.sum(1),neg.sum(1)
    both = (u>0)&(v>0)
    gap = (pos*a).sum(1)/u.clamp_min(1.e-9)-(neg*a).sum(1)/v.clamp_min(1.e-9)
    # Each mixed ray contributes once, regardless of the lengths of the two surfaces.
    rank = (F.softplus(-gap)*both).sum()/both.sum().clamp_min(1)
    return ce+.5*bce+.35*rank


def directions(k,poses):
    """Recover calibrated world ray slopes without storing the full depth lattice."""
    v,u = torch.meshgrid(torch.linspace(0.,255.,16,device=k.device),
                         torch.linspace(0.,703.,44,device=k.device),indexing='ij')
    uv = torch.stack([u/.44,(v+140.)/.44,torch.ones_like(u)],-1).reshape(1,704,3)
    rot = poses.reshape(-1,4,4)[:,:3,:3]@torch.linalg.inv(k.reshape(-1,3,3))
    return (uv@rot.transpose(1,2)).reshape(-1,4224,3)


def values(x,i):
    return x[i//704,:,i%704//44,i%44]


class Bank:
    def __init__(self):
        train,_ = labels.open_train()
        (self.p,self.y,self.valid),self.meta = labels.load(train)
        self.x = train.features
        self.d = directions(*(torch.from_numpy(train.geometry[k]) for k in ('K','lidar')))
        info = json.loads(FOLDS.read_text())['identity']
        require(info['archive']==self.meta['archive'],'Different fold origin')
        self.folds = np.asarray([info['fold'][s] for s in train.scenes])
        require(sorted(set(self.folds))==[0,1,2,3],'Expected four disjoint recordings')
        self.ids = [np.flatnonzero((y<17).any(1).numpy()) for y in self.y]

    def get(self,idx,rng):
        samples = []
        for j in idx:
            a = torch.from_numpy(rng.choice(self.ids[j],size=SAMPLE,replace=False))
            samples.append((values(self.x[j],a),self.d[j,a],self.y[j,a],self.p[j,a]))
        return tuple(torch.cat(v) for v in zip(*samples))


def train(bank,indices,seed,epochs=EPOCHS):
    torch.manual_seed(seed+221)
    prior = Prior()
    opt = torch.optim.AdamW(prior.parameters(),lr=.004,weight_decay=.005)
    orders = [labels.t.train.batches(indices,seed,ep) for ep in range(epochs)]
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    losses = []
    for ep,batches in enumerate(orders):
        history = []
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
        for idx in batches:
            x,d,y,p = bank.get(idx,rng)
            opt.zero_grad(set_to_none=True)
            loss = objective(*prior.rows(x,d),y,p)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prior.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            decay.step()
            history.append(loss.item())
        losses.append(float(np.mean(history)))
    return prior.eval(),losses


@torch.inference_mode()
def evaluate(prior,bank,indices):
    matrix = torch.zeros(17,17,dtype=torch.long)
    n = np.zeros(16,np.float64)
    for j in indices:
        z,a = prior.rows(o.flatten(bank.x[j]),bank.d[j])
        y,p = bank.y[j],bank.p[j]
        q,w = labels.marginals(y,p)
        active = (y<17).any(1)
        classes = q.argmax(1)*17+z.argmax(1)
        matrix += torch.bincount(classes[active],minlength=289).view(17,17)
        m = labels.movable(y)
        pos,neg = m*w,(~m)*w
        mixed = (pos.sum(1)>0)&(neg.sum(1)>0)
        pos = pos/pos.sum(1,keepdim=True).clamp_min(1.e-20)
        neg = neg/neg.sum(1,keepdim=True).clamp_min(1.e-20)
        plan = o.assign(p,bank.valid[j],a.sigmoid(),z)
        value = plan.mobile/plan.mass.clamp_min(1.e-20)
        gap = ((pos-neg)*value).sum(1)
        # Pairwise ranking under one positive and one negative sample per ray.
        r,c = mixed.nonzero().flatten(),torch.arange(88)
        loss = (pos[r,:,None]*neg[r,None,:])
        def beats(g):
            return (loss*((g>0)+.5*(g==0))).sum((1,2))
        score = beats(a[r,:,None]-a[r,None,:])
        close = beats(c[None,None,:]-c[None,:,None])
        order = ((pos-neg)*c).sum(1)[r]
        tf,tb = order<0,order>0
        share = plan.share[:,0]
        keep = labels.movable(q.argmax(1))
        delta = plan.delta.abs().sum()*.5
        n += np.asarray([len(r),score.sum(),close.sum(),tf.sum(),tb.sum(),
                         score[tf].sum(),score[tb].sum(),gap[mixed].sum(),delta,plan.mass.sum(),
                         active.sum(),((share>.5)&keep&active).sum(),((share>.5)&active).sum(),
                         (keep&active).sum(),plan.delta.sum(1).abs().max(),(gap[mixed]>.05).sum()])
    return n,matrix


def report(n,matrix):
    return dict(mixed=int(n[0]),pair_accuracy=n[1]/n[0],near_rule=n[2]/n[0],
                mobile_nearer=n[5]/n[3],mobile_farther=n[6]/n[4],
                nearer_rays=int(n[3]),farther_rays=int(n[4]),conditional_gap=n[7]/n[0],
                moved_fraction=n[8]/n[9],supported=int(n[10]),mobile_f1=2*n[11]/(n[12]+n[13]),
                sum_per_frame_max_mass_error=n[14],meaningful_fraction=n[15]/n[0],
                dominant_accuracy=float(matrix.trace()/matrix.sum()),counts=matrix.tolist())


def load(seed,work=WORK,path=REPORT):
    r = json.loads(path.read_text())
    name = work/f'front_{seed}.pt'
    require(not r['smoke'] and r['program']==digest(Path(__file__)) and r['training']==digest(labels.REPORT)
            and r['fit'][str(seed)]['weights']==digest(name),'Wrong front end')
    p = Prior()
    p.load_state_dict(torch.load(name,map_location='cpu',weights_only=True))
    return p.eval()


def main(args):
    require(not args.work.exists() and not args.report.exists(),'Use a new folder')
    torch.set_num_threads(1)
    bank = Bank()
    args.work.mkdir(parents=True)
    meta = dict(program=digest(Path(__file__)),training=digest(labels.REPORT),folds=digest(FOLDS),
                implementation=digest(Path(o.__file__)),fit={},crossfit={},smoke=args.smoke)
    for seed in (0,) if args.smoke else labels.PRETRAIN_SEEDS:
        start = time.monotonic()
        model,losses = train(bank,list(range(8 if args.smoke else len(bank.x))),seed,1 if args.smoke else EPOCHS)
        path = args.work/f'front_{seed}.pt'
        torch.save(model.state_dict(),path)
        meta['fit'][seed] = dict(losses=losses,weights=digest(path),seconds=time.monotonic()-start)
        print('Full',seed,meta['fit'][seed],flush=True)
    parts = []
    for fold in range(1 if args.smoke else 4):
        tr,dev = (np.flatnonzero(v).tolist() for v in (bank.folds!=fold,bank.folds==fold))
        if args.smoke:
            tr,dev = tr[:8],dev[:3]
        start = time.monotonic()
        model,losses = train(bank,tr,0,1 if args.smoke else EPOCHS)
        parts.append(evaluate(model,bank,dev))
        rec = report(*parts[-1])
        meta['crossfit'][fold] = dict(scores=rec,losses=losses,seconds=time.monotonic()-start,
                                      train=len(tr),heldout=len(dev))
        print('Fold',fold,{k:v for k,v in rec.items() if k!='counts'},flush=True)
    meta['aggregate'] = report(*(sum(col) for col in zip(*parts)))
    print('Overall',{k:v for k,v in meta['aggregate'].items() if k!='counts'})
    args.report.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--report',type=Path,default=REPORT)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
