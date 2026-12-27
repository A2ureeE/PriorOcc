"""Control visual surface preference with the same optimizer and endpoints as v29.9."""
from pathlib import Path
from argparse import ArgumentParser
from time import monotonic
import json
import gc
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v299 as base, support_v319 as layer, fit_v304 as migration

tip, x, t, fit, old = base.tip,base.x,base.t,base.fit,base.old
require,digest,law = base.require,base.digest,base.law
hints,cuda = base.hints,base.cuda
ROOT = Path('experiment_reports/v319_fit')
EPOCHS = base.EPOCHS


def files():
    paths = [Path(m.__file__) for m in (layer,base,migration)]
    return {**base.files(),**layer.rays.files(),**{str(p):digest(p) for p in [*paths,Path(__file__)]}}


def stamps(fold):
    paths = [layer.rays.ROOT/k/str(fold)/'record.json' for k in ('occupancy','displaced')]
    paths.append(base.ROOT/'constant'/str(fold)/'record.json')
    return {**base.stamps(fold),**{str(p):digest(p) for p in paths}}


@torch.no_grad()
def setup(net,train,hold,fold):
    students,heads,constant = migration.setup(net,train,hold,fold)
    students['surface'] = layer.rays.load('occupancy',fold,train,hold)
    students['wrong'] = layer.rays.load('displaced',fold,train,hold)
    return students,heads,constant[0]


@torch.no_grad()
def build(net,images,data,gt,train,hold,fold,tracks,smoke):
    students,heads,constant = setup(net,train,hold,fold)
    plan = old.bank.prepare_eval(data,x.subset(data,gt,train),train)
    cache,queries,checks = {},{},[]
    for step in plan:
        j = step.index
        if j not in data.anchors and j+1 not in data.anchors:
            continue
        frame = layer.prepare(net,x.c.frame(images,j),students,constant,not cache or step.cold)
        if not cache or step.cold:
            z = torch.zeros(64,device='cuda')
            torch.testing.assert_close(layer.write(frame,'surface',z),frame.grid,atol=0.,rtol=0.)
            original = base.layer.prepare(net,x.c.frame(images,j),students,True)
            w = z.new_zeros(17,64)
            w[0] = constant
            torch.testing.assert_close(layer.write(frame,'residual_surface',z),
                                       base.layer.write(original,'constant',w),rtol=2.e-5,atol=3.e-5)
        if j in data.anchors:
            require(not step.cold and j-1 in cache and data.geometry['tokens'][j]==tracks[str(j)]['token'],
                    'Broken temporal supervision')
            links = old.hist.load('train',j,tracks)
            plans = [old.move.prepare(link,'split',bool(k)) for k,link in enumerate(links)]
            maps = old.route.trajectory(step.pose,200,200,frame.grid.device)
            select = tip.gather(tip.sample(step,0),maps.cpu().numpy(),plans)
            window = tip.compile_window(select,plans)
            if not checks or j%100==0:
                checks.append(migration.check(net,(frame,previous),plans,select,heads[0],window,maps))
            queries[j] = window
        cache[j] = layer.compact(frame)
        previous = frame
        if smoke and len(queries)==4:
            break
    y = torch.cat([q.y for q in queries.values()])
    count = y.bincount(minlength=18)
    price = count.clamp_min(1).float().rsqrt()
    price[-1] = 0.
    price *= len(y)/(price*count).sum()
    require(len(y)==len(queries)*tip.N and checks and set(cache)<=set(train),'Incomplete training')
    if not smoke:
        require(set(queries)==set(train)&data.anchors,'Missing anchor')
    return cache,queries,heads,price.cuda(),dict(checked=checks,indices=sorted(queries),counts=count.tolist())


def fit_one(net,arm,frames,queries,heads,price,epochs):
    w = torch.nn.Parameter(torch.zeros(64,device='cuda'))
    opt = torch.optim.AdamW([w],lr=.025,weight_decay=.005,fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs*len(queries))
    rng = np.random.default_rng(299)
    history = []
    for epoch in range(epochs):
        values = []
        for j in rng.permutation(sorted(queries)):
            batch = (frames[j],frames[j-1])
            window = queries[j]
            cue = hints(batch,window).cuda()
            targets = cuda(window)
            opt.zero_grad(set_to_none=True)
            grids = torch.cat([layer.write(f,arm,w) for f in batch])
            votes,_ = tip.evaluate(net,grids,cue,targets,heads[(epoch+j)%2])
            occ,cls = tip.train_loss(*votes,targets.y,price)
            (occ+cls).backward()
            grad = torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True)
            opt.step()
            sched.step()
            origin = batch[0].grid.cuda().float()
            delta = (grids[:1].detach()-origin).norm()/origin.norm().clamp_min(1.e-12)
            values.append(torch.stack((occ.detach(),cls.detach(),grad,delta)))
        a,b,c,d = torch.stack(values).mean(0).tolist()
        history.append(dict(occupancy=a,semantic=b,gradient=c,relative=d))
    require(history[0]['gradient']>0 and torch.isfinite(w).all(),'Gradient lost')
    return w.detach().cpu().numpy(),history


def read(arm,fold,train,hold,source,inputs,root=ROOT):
    place = root/arm/str(fold)
    rec = json.loads((place/'record.json').read_text())
    path = place/'weights.npz'
    require(rec['arm']==arm and rec['train']==train and rec['hold']==hold and
            rec['source']==source and rec['inputs']==inputs and rec['fold']==fold and
            rec['prior']==stamps(fold) and rec['hash']==digest(path) and rec['epochs']==EPOCHS
            and rec['sample']==tip.N,'Incompatible projection')
    with np.load(path,allow_pickle=False) as f:
        w = torch.from_numpy(f['weights'])
    require(w.shape==(64,) and w.isfinite().all(),'Unexpected projection matrix')
    return w.cuda()


def main(args):
    inputs = files()
    net = x.backbone(args.source)
    data,pack = x.f.labels.open_train()
    gt = t.train.score_targets(pack,data.ids)
    groups = x.outer.grouping(data)
    images = base.layer.field.control.prev.select(data,'pyramid')
    source = net.signature['checkpoint']
    tracks = old.hist.read('train')
    for fold in args.folds:
        start = monotonic()
        train,hold = fit.fits.split(data,groups,fold)
        keys = []
        for arm in args.arms:
            if args.resume and (args.out/arm/str(fold)/'record.json').exists():
                read(arm,fold,train,hold,source,inputs,args.out)
            else:
                keys.append(arm)
        if not keys:
            continue
        feat,query,heads,price,stats = build(net,images,data,gt,train,hold,fold,tracks,args.smoke)
        print('cache',fold,len(query),stats['checked'][0],round(monotonic()-start,2),flush=True)
        for arm in keys:
            then = monotonic()
            w,history = fit_one(net,arm,feat,query,heads,price,1 if args.smoke else EPOCHS)
            seconds = monotonic()-then
            print(fold,arm,round(seconds,2),round(torch.cuda.max_memory_allocated()/2**20),history[-1],flush=True)
            if args.smoke:
                continue
            out = args.out/arm/str(fold)
            out.mkdir(parents=True)
            np.savez_compressed(out/'weights.npz',weights=w)
            report = dict(arm=arm,fold=fold,train=train,hold=hold,history=history,seconds=seconds,stats=stats,
                          epochs=EPOCHS,sample=tip.N,inputs=inputs,source=source,prior=stamps(fold),
                          parameters=int(w.size),hash=digest(out/'weights.npz'))
            (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            read(arm,fold,train,hold,source,inputs,args.out)
        del feat,query,heads
        gc.collect()
        torch.cuda.empty_cache()
    require(inputs==files(),'Changed training inputs')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT)
    parser.add_argument('--folds',nargs='+',type=int,choices=[-1,0,1,2,3],default=[0,1,2,3,-1])
    parser.add_argument('--arms',nargs='+',choices=layer.ARMS,default=list(layer.ARMS))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    main(parser.parse_args())
