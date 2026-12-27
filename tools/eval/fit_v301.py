"""Classify 3D voxel centers using only a continuous front 2D function.

All six scenes are replayed for a leave-recording-out diagnostic. Empty
labels are outside this diagnostic. Do not report these scores as 3D mIoU.
"""
from pathlib import Path
from time import monotonic
from argparse import ArgumentParser
import json
import sys
import gc
import numpy as np
import torch
from torch.nn.functional import cross_entropy

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import continuous_v301 as v, fit_v290 as base

x,f,digest,require = base.x,base.f,base.digest,base.require
POINTS,STEPS = f.SAMPLE,f.EPOCHS
ROOT = Path('experiment_reports/v301_fit')
ARMS = ('old',*v.KINDS,'remove','flip','fixed','image')


def files():
    paths = [Path(__file__),Path(v.__file__),Path(v.rays.__file__),Path(x.t.train.__file__)]
    return {**base.files(),**{str(p):digest(p) for p in paths}}


class Samples:
    def __init__(self):
        self.data,pack = f.labels.open_train()
        self.groups = x.outer.grouping(self.data)
        labels,masks = x.t.train.score_targets(pack,self.data.ids)
        camera = f.Bank()
        np.testing.assert_array_equal(camera.folds,self.groups)
        self.pyramid = base.v.taps.taps.read('pyramid')
        self.direction = camera.d.to('cuda')
        self.teacher = base.bal.labels_for_training()[2].cuda()
        require(self.teacher.shape==(242,4224,17) and self.teacher.min()>=0.
                and self.teacher.max()<=1.00001,'Unregistered teacher')
        self.features = x.o.flatten(self.pyramid.reshape(-1,256,16,44)).view(242,4224,256).cuda()
        centers = v.rays.centers(1,'cuda')
        self.y,self.sites,self.present = [],[],[]
        self.n,self.support = 0,0
        for j,idx in enumerate(self.data.ids):
            k,pose = [torch.as_tensor(self.data.geometry[key][j:j+1],device='cuda') for key in ('K','lidar')]
            mask = masks[idx].bool().reshape(-1)
            target = labels[idx].reshape(-1)
            ids = torch.where(mask&(target<17))[0]
            xyz = centers[ids.cuda()]
            sites = v.coordinates(xyz,k,pose,camera.p[j].cuda())
            values = sites.factor.new_zeros(len(ids)).index_add_(0,sites.cell,sites.factor.sum(1))
            supported = torch.where(values>0.)[0]
            torch.testing.assert_close(values[supported],torch.ones_like(values[supported]),rtol=1.e-5,atol=2.e-6)
            require(len(supported)>=POINTS,'Empty view')
            self.present.append(supported)
            self.y.append(target[ids].long().cuda())
            self.sites.append(sites)
            self.n += len(ids)
            self.support += len(supported)
        require(self.n==5292529 and len(self.y)==242,'Changed visible support')
        self.counts = torch.stack([torch.bincount(y[m],minlength=17) for y,m in zip(self.y,self.present)])

    def image(self,j):
        return self.features[j],self.direction[j]

    def samples(self,j,rng,addresses=False):
        sites = self.sites[j]
        selected = self.present[j][torch.from_numpy(rng.choice(len(self.present[j]),POINTS,replace=False)).cuda()]
        take = torch.full((sites.total,),-1,device='cuda',dtype=torch.long)
        take[selected] = torch.arange(POINTS,device='cuda')
        projected = take[sites.cell]
        use = torch.where(projected>=0)[0]
        sub = v.Points(projected[use],sites.ray[use],sites.factor[use],sites.features[use],POINTS)
        return (sub,selected) if addresses else (sub,self.y[j][selected])


def read(kind,fold,train,hold,inputs,root=ROOT):
    path = root/kind/str(fold)
    info = json.loads((path/'record.json').read_text())
    require(info['train']==train and info['hold']==hold and info['kind']==kind and
            info['fold']==fold and info['inputs']==inputs and info['epochs']==STEPS and
            info['hash']==digest(path/'weights.npz') and info['draws']==POINTS,
            'Different 2D fitted field')
    net = v.Student(kind)
    with np.load(path/'weights.npz',allow_pickle=False) as payload:
        net.load_state_dict({k:torch.from_numpy(a) for k,a in payload.items()},strict=True)
    return net.cuda().eval().requires_grad_(False)


def supervision(bank,j,kind,points,y):
    if kind not in ('teacher','roll'):
        return None
    label = y[points.cell,None]
    ray = v.prior.columns(points.ray) if kind=='roll' else points.ray
    return bank.teacher[j,ray,label]


def fit(bank,fold,kind,train,hold,inputs,root,seed,smoke):
    start = monotonic()
    torch.manual_seed(seed+221)
    net = v.Student(kind).cuda()
    params = sum(w.numel() for w in net.parameters())
    require(params==34984,'Unexpected prior size')
    frequency = bank.counts[train].sum(0)
    price = frequency.float().clamp_min(1.).rsqrt()
    opt = torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.005,fused=True)
    orders = [x.t.train.batches(train,seed,ep) for ep in range(STEPS)]
    if smoke:
        orders = [orders[0][:3]]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,orders)))
    history = []
    for ep,groups in enumerate(orders):
        rng = np.random.default_rng(np.random.SeedSequence([301,ep,seed]))
        losses = []
        for group in groups:
            opt.zero_grad(set_to_none=True)
            batch,label = [],[]
            for j in group:
                sites,y = bank.samples(j,rng)
                a = supervision(bank,j,kind,sites,y)
                z = net(*bank.image(j))
                batch.append(v.predict(z,sites,kind,teacher=a))
                label.append(y)
            objective = cross_entropy(torch.cat(batch),torch.cat(label),price)
            objective.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            losses.append(torch.stack([objective.detach(),grad]))
        history.append(torch.stack(losses).mean(0).tolist())
    interval = monotonic()-start
    print(fold,kind,round(interval,2),history[-1],flush=True)
    if smoke:
        return
    dst = root/kind/str(fold)
    dst.mkdir(parents=True)
    path = dst/'weights.npz'
    np.savez_compressed(path,**{k:t.detach().cpu().numpy() for k,t in net.state_dict().items()})
    report = dict(kind=kind,fold=fold,inputs=inputs,train=train,hold=hold,frequency=frequency.tolist(),seed=seed,
                  parameters=params,epochs=STEPS,draws=POINTS,history=history,hash=digest(path),seconds=interval)
    (dst/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    read(kind,fold,train,hold,inputs,root)


@torch.no_grad()
def evaluate(bank,root,inputs,out):
    paths = dict(inputs)
    n = len(bank.y)
    cm = np.zeros((len(ARMS),n,17,18),'i4')
    cost = np.zeros((len(ARMS),n,17))
    seen = np.zeros(n,bool)
    for fold in range(4):
        train,hold = base.split(bank.data,bank.groups,fold)
        old = base.open_model('height',fold,train,hold)
        models = {k:read(k,fold,train,hold,inputs,root) for k in v.KINDS}
        files = [base.ROOT/'height'/str(fold)/'record.json']+[root/k/str(fold)/'record.json' for k in v.KINDS]
        paths.update({str(p):digest(p) for p in files})
        for j in hold:
            require(not seen[j] and j not in train,'Overlapping supervision')
            seen[j] = True
            xyz,y = bank.sites[j],bank.y[j]
            supported = bank.present[j]
            z = {k:m(*bank.image(j)) for k,m in models.items()}
            z['old'] = v.old_image(old,*bank.image(j))
            z['image'] = models['offset'](*bank.image(j),mode='image')
            logits = []
            for name in ARMS:
                kind = name if name in ('old',*v.KINDS) else 'offset'
                mode = 'normal' if name==kind or name=='image' else name
                logits.append(v.predict(z[name if name=='image' else kind],xyz,kind,mode))
            preds = torch.stack(logits)
            hard = torch.full((len(ARMS),len(y)),17,dtype=torch.long,device=y.device)
            hard[:,supported] = preds[:,supported].argmax(-1)
            prob = -preds[:,supported].log_softmax(2).gather(2,y[supported][None,:,None].expand(len(ARMS),-1,1))
            cost[:,j] = prob.new_zeros((len(ARMS),17),dtype=torch.float64).index_add_(
                1,y[supported],prob[:,:,0].double()).cpu().numpy()
            flat = (torch.arange(len(ARMS),device=y.device)[:,None]*17+y[None])*18+hard
            cm[:,j] = torch.bincount(flat.flatten(),minlength=len(ARMS)*17*18).view(len(ARMS),17,18).cpu().numpy()
            if j==hold[0]:
                # No normalization across different query sites can influence a class vote.
                sub,at = bank.samples(j,np.random.default_rng(321),True)
                torch.testing.assert_close(v.predict(z['offset'],sub,'offset'),
                                           preds[ARMS.index('offset'),at],atol=2.e-5,rtol=1.e-5)
        print('evaluated',fold,len(hold),flush=True)
    require(seen.all() and np.isfinite(cost).all(),'Missing fold')
    out.mkdir(parents=True)
    path = out/'counts.npz'
    np.savez_compressed(path,cm=cm,nll=cost,arms=ARMS,folds=bank.groups,scenes=bank.data.scenes,
                        tokens=bank.data.geometry['tokens'],positions=np.arange(n))
    report = dict(seen=bank.n,support=bank.support,inputs=paths,hash=digest(path),
                  definition='All visible nonempty centres. Unsupported means no prediction, never a free true label.')
    (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def run(args):
    inputs = files()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    bank = Samples()
    print('ready',bank.n,bank.support,round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    for fold in args.folds:
        train,hold = base.split(bank.data,bank.groups,fold)
        for kind in args.modes:
            if args.resume and (args.out/kind/str(fold)/'record.json').exists():
                read(kind,fold,train,hold,inputs,args.out)
            else:
                fit(bank,fold,kind,train,hold,inputs,args.out,args.seed,args.smoke)
        gc.collect()
    if args.score and not args.smoke:
        evaluate(bank,args.out,inputs,args.score)
    require(inputs==files(),'Source change during training')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT)
    p.add_argument('--score',type=Path)
    p.add_argument('--modes',nargs='+',choices=v.KINDS,default=list(v.KINDS))
    p.add_argument('--folds',nargs='+',type=int,choices=[0,1,2,3,-1],default=[0,1,2,3,-1])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    run(p.parse_args())
