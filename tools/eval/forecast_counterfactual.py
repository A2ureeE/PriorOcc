"""Train the actual deployed five-horizon decision instead of two unrelated MAPs.

No change to the deployed spatial model, motion hypotheses or class scores.
All estimates for the training rule are computed on the training minibatch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as paths

MODES = ('independent','coupled','soft','exchange','single')
FREE = 17


def policy(geometry,semantic):
    """An 18-way distribution with the same MAP as the deployed two decisions.

    The ratio of the largest occupied score to free comes only from geometry.
    Every occupied/occupied ratio comes only from the semantic readout.
    """
    if geometry.shape!=semantic.shape or geometry.ndim!=2 or geometry.size(1)!=18:
        raise ValueError('Aligned occupancy and semantic tables required')
    s = semantic[:,:FREE]
    peak = s.amax(1,keepdim=True)
    relative = torch.where(peak>0,s/peak.clamp_min(1.e-30),1.)
    fg = relative*geometry[:,:FREE].amax(1,keepdim=True)
    z = torch.cat((fg,geometry[:,FREE:]),1)
    return z/z.sum(1,keepdim=True).clamp_min(1.e-30)


@torch.no_grad()
def utilities(prediction, label, dtype=torch.float32):
    """Per-site gain for assigning c rather than free, keeping all others fixed.

    Assigning a true c changes TP by one, leaving its union unaffected.
    Assigning a false c changes only its union. Reconstruct the union as if
    this site were free before computing the exact one-site increment.
    """
    if label.ndim!=1 or prediction.shape!=label.shape:
        raise ValueError('One label and one decision per sample required')
    n = label.numel()
    gt = F.one_hot(label,18)[:,:FREE].bool()
    pred = F.one_hot(prediction,18)[:,:FREE].bool()
    tp = (gt & pred).sum(0).to(dtype)
    union = (gt | pred).sum(0).to(dtype)
    negative = -tp/(union*(union+1.)).clamp_min(1.)
    existing = -tp/((union-1.)*union).clamp_min(1.)
    value = torch.where(gt,1./union.clamp_min(1.),torch.where(pred,existing,negative))
    return torch.cat((value,value.new_zeros(n,1)),1)/FREE


def exchange_loss(p,y):
    """Expected local regret. Zero-valued targets for absent classes stay zero."""
    gain = utilities(p.detach().argmax(1),y,p.dtype)
    return (gain.amax(1)-(gain*p).sum(1)).sum()


def soft_overlap(p,y):
    hit = p.gather(1,y[:,None]).squeeze(1)
    tp = p.new_zeros(18).scatter_add_(0,y,hit)
    gt = p.new_zeros(18).scatter_add_(0,y,torch.ones_like(hit))
    union = gt+p.sum(0)-tp
    return 1.-(tp[:FREE]/union[:FREE].clamp_min(1.e-8)).mean()


class JointReadout(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.semantic = paths.PathHead('flux')
        if mode!='single':
            self.geometry = paths.PathHead('dual')

    def forward(self,x,k,y):
        semantic = self.semantic(x,k)
        if self.mode=='single':
            return exchange_loss(semantic,y)
        geometry = self.geometry(x,k)
        if self.mode=='independent':
            return paths.tr.objective(geometry,y)+paths.tr.objective(semantic,y)
        p = policy(geometry,semantic)
        if self.mode=='coupled':
            return paths.tr.objective(p,y)
        if self.mode=='soft':
            return soft_overlap(p,y)
        return exchange_loss(p,y)

    def routes(self):
        if self.mode=='single':
            return {'flux':self.semantic.record()}
        return {'fixed_flux':dict(semantic=self.semantic.record(),occupancy=self.geometry.record())}


def fit(samples,seed,epochs,modes):
    """Same 16384 sites, shuffle stream, Adam settings and horizons as tr.fit."""
    device = samples[0][0].device
    generator = torch.Generator(device=device).manual_seed(seed)
    models = nn.ModuleDict({k:JointReadout(k) for k in modes}).to(device)
    opt = torch.optim.Adam(models.parameters(),lr=.03)
    logs = []
    for ep in range(epochs):
        indices = [torch.randperm(len(x),generator=generator,device=device) for x,_ in samples]
        risks = torch.zeros(len(modes),device=device)
        steps = 0
        for offset in range(0,len(samples[0][0]),16384):
            opt.zero_grad(set_to_none=True)
            for k,(x,y) in enumerate(samples):
                ix = indices[k][offset:offset+16384]
                u,t = x[ix],y[ix]
                losses = torch.stack([head(u,k,t) for head in models.values()])
                # Backpropagate one horizon at a time to keep intermediates small.
                losses.sum().backward()
                risks += losses.detach()
            opt.step()
            steps += 1
        if not torch.isfinite(risks).all():
            raise ValueError('Non-finite objective')
        row = dict(zip(modes,(risks/(steps*len(samples))).tolist()))
        logs.append(row)
        print('seed',seed,'epoch',ep+1,row,flush=True)
    return models,logs


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bench = paths.tr.bench
    pack,train,val,labels,masks = bench.load_mini(args.cache,5)
    training,ta = paths.tr.fc.chronology(pack,train)
    scenes,va = paths.tr.fc.chronology(pack,val)
    if set(training)&set(scenes) or (len(ta),len(va))!=(206,138):
        raise ValueError('Unexpected split')
    names,seeds = zip(*(p.stem.rsplit('_',1) for p in args.checkpoints))
    if len(set(names))!=1 or len(set(seeds))!=len(seeds):
        raise ValueError('Use one spatial model and distinct seeds')
    name = names[0]
    if name not in bench.STUDENT_VARIANTS or name in bench.PRIOR_INPUTS:
        raise ValueError('Expected an internal single-frame RGB prior')
    pack = paths.forecast_inputs(pack,name)
    dirs = {m:args.out/m for m in args.modes}
    if len(dirs)!=len(args.modes):
        raise ValueError('Repeated mode')
    if not args.evaluate_only:
        args.out.mkdir(exist_ok=False,parents=True)
        for root in dirs.values():
            root.mkdir()
        for p,s in zip(args.checkpoints,seeds):
            bench.verify_fold(p,5)
            seed = int(s)
            ref = json.loads((args.reference/(p.stem+'.json')).read_text())
            paths.check_inputs(ref,pack)
            expected = dict(model=name,fold=5,seed=seed,train_scenes=sorted(set(training)),
                            train_anchors=len(ta),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                            ego='acceleration',epochs=8,samples=2048)
            if any(ref[k]!=v for k,v in expected.items()):
                raise ValueError('Reference mismatch')
            model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
            model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            model.cuda().eval()
            obs = paths.observations(model,pack,train,ref['ego'])
            samples = paths.training_samples(obs,ta,train,labels,masks,ref['samples'],seed)
            torch.cuda.synchronize()
            start = time.perf_counter()
            fitted,logs = fit(samples,seed,ref['epochs'],args.modes)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            for mode,root in dirs.items():
                record = dict(ref,routes=fitted[mode].routes(),decision=mode,
                              all_modes_train_s=elapsed,loss_history=[row[mode] for row in logs],
                              training_rule_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
                with (root/(p.stem+'.json')).open('x') as f:
                    json.dump(record,f,indent=2,allow_nan=False)
            del fitted,samples,model
    for mode,root in dirs.items():
        print('Scoring',mode,flush=True)
        job = argparse.Namespace(checkpoints=args.checkpoints,out=root)
        paths.evaluate(job,pack,val,scenes,va,labels,masks)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints',nargs='+',type=Path)
    parser.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    parser.add_argument('--evaluate-only',action='store_true')
    run(parser.parse_args())
