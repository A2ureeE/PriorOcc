"""Fit the common logit offset to known free and occupied samples along each ray."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import json
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v290 as original, surface_v317 as ray

x, f, bal = original.x, original.f, original.bal
model, require, digest = original.model, original.require, original.digest
ROOT = Path('experiment_reports/v317_prior')


def files():
    paths = [Path(__file__), Path(ray.__file__), Path(original.__file__), Path(f.labels.space.__file__)]
    return {**original.files(), **{str(k): digest(k) for k in paths}}


def projected_labels(data, pack, y):
    """Project train labels without converting occluded sites into empty targets."""
    labels, masks = x.t.train.score_targets(pack, data.ids)
    result = []
    for j, i in enumerate(data.ids):
        k, e = [torch.as_tensor(data.geometry[v][j:j+1]) for v in ('K','lidar')]
        idx, valid = f.labels.cell_indices(f.labels.space.frustum(k, e))
        truth = labels[i].flatten()[idx].long()
        use = valid & masks[i].flatten()[idx] & (truth >= 0) & (truth < 18)
        target = f.labels.o.flatten(truth.masked_fill(~use, 255).byte())
        old = target.masked_fill(target == 17, 255)
        if not torch.equal(old, y[j].cpu()):
            raise ValueError('Training rays do not reproduce the previous supervision')
        result.append(target)
    return torch.stack(result)


class Corpus(original.Samples):
    def __init__(self, device):
        super().__init__(device)
        data, pack = f.labels.open_train()
        labels = projected_labels(data, pack, self.y)
        self.known = [np.flatnonzero((row < 18).any(1).numpy()) for row in labels]
        require(min(map(len,self.known)) >= f.SAMPLE, 'Too few visible training rays')
        self.target = labels.to(device)

    def support(self, chosen, rng, mode):
        selected = np.stack([rng.choice(self.known[j], size=f.SAMPLE, replace=False) for j in chosen])
        u = torch.as_tensor(selected, device=self.device).reshape(-1)
        b = torch.as_tensor(chosen, device=self.device).repeat_interleave(f.SAMPLE)
        where = model.columns(u) if mode == 'displaced' else u
        features = self.x[b, where//704, :, where%704//44, where%44]
        return features, self.d[b, u], self.z[b, u], self.p[b, u], self.target[b, u]


def predictor(kind):
    return model.Prior('displaced' if kind=='displaced' else 'height')


def load(kind, fold, train, hold, root=ROOT, device='cuda'):
    path = root/kind/str(fold)
    info = json.loads((path/'record.json').read_text())
    require(info['train']==train and info['hold']==hold and info['kind']==kind and info['fold']==fold
            and info['sources']==files() and info['epochs']==f.EPOCHS and not info['smoke']
            and info['hash']==digest(path/'weights.npz'), 'Different predictor or recording split')
    net = predictor(kind)
    with np.load(path/'weights.npz', allow_pickle=False) as data:
        net.load_state_dict({k: torch.from_numpy(data[k]) for k in data.files}, strict=True)
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def evaluate(net, corpus, hold, kind):
    """Score p-weighted coverage on held visible ray samples, never used for fitting."""
    bins = torch.zeros(10, 5, dtype=torch.float64, device=corpus.device)
    for j in hold:
        features = corpus.x[j].permute(0,2,3,1).reshape(-1,256)
        if kind == 'displaced':
            features = model.shift(features)
        y, p = corpus.target[j], corpus.p[j]
        raw = net.field(features, corpus.d[j], corpus.z[j], p)
        s = ray.shift(*raw).sigmoid()
        r, d = torch.where(y < 18)
        prob = s[r,d]
        truth = (y[r,d] < 17).float()
        idx = (prob * 10).long().clamp(max=9)
        mass = p[r,d].double()
        vals = torch.stack([mass, truth*mass, prob*mass, (prob-truth).square()*mass, truth*mass*prob], 1)
        bins.index_add_(0, idx, vals)
    return bins.tolist()


def fit(bank, kind, fold, train, hold, root, sources, seed, smoke):
    dst = root/kind/str(fold)
    require(not dst.exists(), 'Use a new experiment directory')
    torch.manual_seed(221+seed)
    net = predictor(kind).to(bank.device)
    total = sum(w.numel() for w in net.parameters())
    require(total==34854, 'Unexpected student size')
    target = kind if kind in ('clear','roll') else 'balanced'
    weight, stats = bal.priority(bank.raw, bank.teacher, train, target)
    require(not hold or not weight[hold].count_nonzero(), 'Held-out training signals')
    weight = weight.to(bank.device)
    balance = torch.tensor(stats['balance'], device=bank.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.005)
    orders = [x.t.train.batches(train,seed,ep) for ep in range(f.EPOCHS)]
    if smoke:
        orders = [orders[0][:3]]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=sum(map(len,orders)))
    history = []
    for ep, groups in enumerate(orders):
        rng = np.random.default_rng(np.random.SeedSequence([221,ep,seed]))
        extra = np.random.default_rng(np.random.SeedSequence([317,ep,seed]))
        scores = []
        for group in groups:
            batch = bank.batch(group, rng, weight, kind)
            a, b, h, p, y = bank.support(group, extra, kind)
            opt.zero_grad(set_to_none=True)
            base, cond = original.objective(net, batch, balance)
            support = ray.supervised(*net.field(a, b, h, p), p, y)
            (base + cond + support).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            scores.append(torch.stack((base.detach(),cond.detach(),support.detach())))
        history.append(torch.stack(scores).mean(0).tolist())
    validation = evaluate(net, bank, hold[:2] if smoke else hold, kind)
    if smoke:
        return history[-1]
    dst.mkdir(parents=True)
    path = dst/'weights.npz'
    np.savez_compressed(path, **{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    info = dict(fold=fold,kind=kind,train=train,hold=hold,loss=history,labels=stats,seed=seed,smoke=False,
                parameters=total,epochs=f.EPOCHS,hash=digest(path),sources=sources,held_bins=validation,
                sample=f.SAMPLE,extra=f.SAMPLE,teacher=target if target!='balanced' else 'off',
                batches=sum(map(len,orders)),device=str(bank.device))
    (dst/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    replica = load(kind,fold,train,hold,root,bank.device)
    for a,b in zip(replica.parameters(),net.parameters()):
        require(torch.equal(a,b), 'Saved parameter mismatch')
    return history[-1]


def main(args):
    start = monotonic()
    corpus = Corpus('cuda')
    print('ready',round(monotonic()-start,2),flush=True)
    sources = files()
    for fold in args.folds:
        train,hold = original.split(corpus.data,corpus.folds,fold)
        for kind in args.modes:
            if (args.out/kind/str(fold)/'record.json').exists() and args.resume:
                load(kind,fold,train,hold,args.out)
                continue
            losses = fit(corpus,kind,fold,train,hold,args.out,sources,args.seed,args.smoke)
            print(kind,fold,*[round(v,4) for v in losses],round(monotonic()-start,2),flush=True)
    require(files()==sources, 'Changed sources')


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('--folds', nargs='+', type=int, default=[0,1,2,3,-1], choices=[0,1,2,3,-1])
    p.add_argument('--modes', nargs='+', choices=ray.TASKS, default=list(ray.TASKS))
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', type=Path, default=ROOT)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--resume', action='store_true')
    main(p.parse_args())
