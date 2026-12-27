"""Train-log screen of zero-integral foreground and background exchanges."""
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import exchange_v231 as ex, prior_v221 as f, lift_v226 as base
from tools.eval import stream_v230 as stream, audit_v211, study_v213

t = f.labels.t
digest,require = f.digest,f.require
DECISIONS = ('raw','calibrated0','calibrated1')


def select(data,n):
    ids = sorted(data.anchors)
    if n==0:
        return ids
    chosen = []
    for scene in dict.fromkeys(data.scenes):
        group = [j for j in ids if data.scenes[j]==scene]
        require(1<=n<=len(group),'Insufficient anchors')
        chosen.extend(group[int((k+.5)*len(group)/n)] for k in range(n))
    return sorted(chosen)


def heads():
    path,info = stream.report('all_restore')
    result = []
    for s in t.SEEDS:
        params = info['training'][str(s)]['config']
        result.append(t.fp.PathHead.restore('fixed_flux',params).cpu().eval())
    return result,digest(path/'results.json')


@torch.inference_mode()
def evaluate_one(model,prior,x,k,e,head,y,mask):
    xyz = t.space.frustum(k,e)
    p,v = t.space.distributions(model,x)
    z,a = prior(x,xyz)
    sites = base.addresses(xyz,p,'top2',x,None)
    native = t.space.locations(xyz)
    scale = p.flatten()[native.depth].sum()/p.flatten()[sites.depth].sum()
    delta,h,mass,share = ex.plans(p,base.physical(xyz),a,z,v)
    features = t.space.pool(sites,p,v)
    refsum = features.sum((0,2,3))
    sums = features.abs().sum((0,2,3)).amax()
    original = features.square().sum().sqrt()
    ids = (mask&(y<18)).reshape(-1).nonzero().flatten()
    gt = y.view(-1)[ids].long()
    scores,facts = [],[]
    for mode in ex.MODES:
        amount = 0.
        if mode=='base':
            grid = features
        else:
            d = delta[mode]
            direction = h if mode!='shifted' else h.roll(h.size(-1)//2,-1)
            addition = t.space.pool(sites,ex.o.images(d,p.shape),direction)
            grid = features+addition
            amount = float(.5*d.abs().sum()/mass.sum())
            moved = mass*share+d
            require(d.sum(1).abs().max()<2.e-6 and moved.min()>=-1.e-6 and
                    (mass-moved).min()>=-1.e-6,'Changed depth support or mobile mass')
        shift = float((grid.sum((0,2,3))-refsum).abs().max()/sums)
        require(shift<5.e-6,'Changed global context')
        facts.append((amount,shift,float((features-grid).square().sum().sqrt()/original)))
        raw = model.spatial(grid*scale).reshape(-1,18)[ids]
        prob = raw.softmax(-1).half()
        pred = [raw.argmax(1)]+[study_v213.calibrated(prob,b).long() for b in head]
        scores.append(torch.stack([torch.bincount(gt*18+r,minlength=324).view(18,18) for r in pred]))
    return torch.stack(scores).int().numpy(),np.asarray(facts)


def score(cm):
    gt = cm.sum(-1)
    pred = cm.sum(-2)
    hit = cm.diagonal(axis1=-2,axis2=-1)
    return (100.*hit[...,:17]/(gt+pred-hit)[...,:17].clip(min=1)).mean(-1)


def main(args):
    require(not args.out.exists(),'Use a fresh output')
    torch.set_num_threads(1)
    bank = f.Bank()
    data,pack = f.labels.open_train()
    ids = select(data,args.per_scene)
    labels,masks = t.train.score_targets(pack,[data.ids[j] for j in ids])
    model = t.cache.ref.Reference(args.source).eval().requires_grad_(False)
    head,signature = heads()
    proof = json.loads(f.REPORT.read_text())
    counts,info,order = [],[],[]
    start = monotonic()
    for fold in range(4):
        tr = np.flatnonzero(bank.folds!=fold).tolist()
        dev = [j for j in ids if bank.folds[j]==fold]
        prior,hist = f.train(bank,tr,0)
        np.testing.assert_allclose(hist,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        for j in dev:
            k,e = (torch.from_numpy(data.geometry[p][j:j+1]) for p in ('K','lidar'))
            i = data.ids[j]
            cm,diag = evaluate_one(model,prior,data.features[j],k,e,head,labels[i],masks[i])
            counts.append(cm)
            info.append(diag)
            order.append(j)
        print(fold,len(order),round(monotonic()-start,1),score(np.sum(counts,axis=0))[:,1:].mean(1),flush=True)
    idx = np.argsort(order)
    require(np.array_equal(np.asarray(order)[idx],ids),'Missing train position')
    cm,diag = np.asarray(counts)[idx],np.asarray(info)[idx]
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[:,:1,:1].sum(-1),cm.shape[:-1]))
    args.out.mkdir(parents=True)
    path = args.out/'train.npz'
    np.savez_compressed(path,counts=cm,facts=diag,positions=ids,scenes=np.asarray(data.scenes)[ids],
                        modes=ex.MODES,decisions=DECISIONS)
    results = score(cm.sum(0))
    rows = []
    for j,name in enumerate(ex.MODES):
        rows.append(dict(mode=name,raw=results[j,0],calibrated=results[j,1:].mean(),
                         mass=diag[:,j,0].mean(),max_shift=diag[:,j,1].max(),norm=diag[:,j,2].mean()))
    audit_v211.write(args.out/'scores.csv',rows)
    sources = [Path(__file__),Path(ex.__file__),Path(f.__file__),Path(base.__file__),path,f.REPORT]
    (args.out/'results.json').write_text(json.dumps(dict(per_scene=args.per_scene,frames=len(ids),
         temporal=signature,source=model.signature['checkpoint'],training_only=True,
         files={p.name:digest(p) for p in sources}),indent=2,allow_nan=False)+'\n')
    print([(r['mode'],round(float(r['raw']),3),round(float(r['calibrated']),3)) for r in rows])


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--per-scene',type=int,default=0)
    main(a.parse_args())
