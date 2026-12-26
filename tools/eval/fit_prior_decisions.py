"""Fit the actual fixed_flux decision boundaries with no new inference parameters.

Dual and flux are normally fitted as independent 18-way classifiers. Deployment
uses dual solely for vacancy and flux solely to choose among occupied labels.
Fit all arms on identical sampled votes, with the same optimizer and update
count. Save ordinary fixed_flux routes, usable by the unchanged fused kernel.
"""
import argparse
from copy import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp


def decision_distribution(dual, semantic):
    """Give the largest occupied score the same odds against free as dual.

    All supplied rows should be nonnegative normalized probabilities. A
    missing semantic vote defaults to a tie, matching first-index argmax.
    Free-vs-occupied and within-occupied ties both prefer the lower ID.
    """
    if dual.shape != semantic.shape or dual.shape[-1] != 18:
        raise ValueError('Expected matching 18-class vote distributions')
    d = dual[..., :17].amax(-1, keepdim=True)
    q = semantic[..., :17]
    m = q.amax(-1, keepdim=True)
    relative = torch.where(m > 0, q / torch.where(m > 0, m, 1.), 1.)
    raw = torch.cat((d * relative, dual[..., 17:]), -1)
    return raw / raw.sum(-1, keepdim=True).clamp_min(1.e-12)


def routed_loss(flux, dual, labels, mode):
    """Single-batch equivalent for training a shared RGB spatial network."""
    if mode == 'independent':
        return (fp.tr.objective(dual, labels) + fp.tr.objective(flux, labels)) * .5
    if mode == 'joint':
        return fp.tr.objective(decision_distribution(dual, flux), labels)
    if mode == 'winner':
        from tools.eval.fit_occupied_gate import eligible
        return .5*(fp.tr.objective(flux, labels)+eligible(dual,flux,labels))
    if mode == 'locked':
        return .5 * (fp.tr.objective(dual, labels) +
                     fp.tr.objective(decision_distribution(dual.detach(), flux), labels))
    raise ValueError('Unsupported routing loss')


class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = fp.PathHead('dual')
        self.semantic = fp.PathHead('flux')

    def forward(self, x, k):
        return decision_distribution(self.geometry(x,k),self.semantic(x,k))


class Locked(nn.Module):
    def __init__(self, shared):
        super().__init__()
        # The geometry model already has its own entry and optimizer state.
        # Do not register it twice in the shared training loop.
        self._dual = (shared,)
        self.semantic = fp.PathHead('flux')

    def forward(self, x, k):
        with torch.no_grad():
            mask = self._dual[0](x,k)
        return decision_distribution(mask,self.semantic(x,k))


def heads():
    dual = fp.PathHead('dual')
    return dict(dual=dual,flux=fp.PathHead('flux'),locked=Locked(dual),joint=Joint())


def records(fitted):
    dual = fitted['dual'].record()
    joint = fitted['joint']
    return dict(independent=dict(occupancy=dual,semantic=fitted['flux'].record()),
                locked=dict(occupancy=dual,semantic=fitted['locked'].semantic.record()),
                joint=dict(occupancy=joint.geometry.record(),semantic=joint.semantic.record()))


def export(args, pack, train, labels, masks, scenes, anchors):
    bench = fp.tr.bench
    calib = fp.calibration_hash(pack,model=args.checkpoints[0].stem.rsplit('_',1)[0])
    seen = set()
    folders = {key:args.out/key for key in ('independent','locked','joint')}
    args.out.mkdir(exist_ok=False,parents=True)
    for folder in folders.values():
        folder.mkdir()
    for ckpt in args.checkpoints:
        bench.verify_fold(ckpt,5)
        trained = json.loads((ckpt.parent/'run.json').read_text())['args']
        if Path(trained['cache']).resolve() != args.cache.resolve():
            raise ValueError('Fit using the cache recorded by spatial training')
        name,seed = ckpt.stem.rsplit('_',1)
        seed = int(seed)
        source = args.reference/(ckpt.stem+'.json')
        meta = json.loads(source.read_text())
        protocol = dict(model=name,seed=seed,sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                        fold=5,train_scenes=sorted(set(scenes)),train_anchors=len(anchors),
                        calibration=calib,ego='acceleration',samples=2048,epochs=8)
        if (any(meta[k]!=v for k,v in protocol.items()) or seed in seen or
                name not in bench.PRIOR_INPUTS + bench.CAMERA_STUDENTS + bench.SCALE_STUDENTS or 'fixed_flux' not in meta['routes']):
            raise ValueError('Require matched spatial checkpoints, calibration and training split')
        seen.add(seed)
        model = bench.RealV7BenchModel(name,pack['depth_w'],pack['depth_b'])
        model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True))
        model.eval().cuda()
        events = fp.observations(model,pack,train,protocol['ego'])
        votes = fp.training_samples(events,anchors,train,labels,masks,protocol['samples'],seed)
        fitted = fp.tr.fit(votes,seed,protocol['epochs'],heads())
        choices = records(fitted)
        for key, data in choices.items():
            result = dict(**protocol,reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                          fit=key,routes=dict(fixed_flux=data))
            with (folders[key]/source.name).open('x') as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write('\n')
        del votes, model, fitted
        print('Fitted same-view decision objectives for',ckpt.stem,flush=True)
    return folders


def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if len({p.stem.rsplit('_',1)[0] for p in args.checkpoints})!=1 or len(args.checkpoints)<2:
        raise ValueError('Need at least two seeds from the same architecture')
    pack,train,val,labels,masks = fp.tr.bench.load_mini(args.cache,5)
    if args.checkpoints[0].stem.rsplit('_',1)[0] in fp.tr.bench.CAMERA_STUDENTS:
        pack.pop('segs',None)
        pack.pop('layout',None)
    if args.checkpoints[0].stem.rsplit('_',1)[0] in fp.tr.bench.SCALE_STUDENTS:
        pack.pop('subcell_labels',None)
    scenes,anchors = fp.tr.fc.chronology(pack,train)
    dev,va = fp.tr.fc.chronology(pack,val)
    if set(scenes)&set(dev) or (len(anchors),len(va))!=(206,138):
        raise ValueError('Unexpected split')
    folders = export(args,pack,train,labels,masks,scenes,anchors)
    for name,folder in folders.items():
        cfg = copy(args)
        cfg.out = folder
        fp.evaluate(cfg,pack,val,dev,va,labels,masks)
        print('Scored',name,flush=True)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints',nargs='+',type=Path)
    ap.add_argument('--reference',type=Path,required=True)
    ap.add_argument('--cache',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    run(ap.parse_args())
