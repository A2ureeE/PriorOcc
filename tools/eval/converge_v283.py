"""Whiten the same design to verify small effects against optimizer tolerances."""
from argparse import ArgumentParser
from pathlib import Path
import gc
import sys
import json
from time import monotonic
import numpy as np
import torch
from scipy.optimize import minimize

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fit_v283 as f

r,require,digest = f.logit,f.require,f.digest


def train(state,offset,y,arm):
    m = r.variables(state,arm).contiguous()
    if arm=='direct':
        offset = torch.zeros_like(offset)
    # Change coordinates for optimization only. The objective, including
    # the L2 penalty, is defined in the original model coefficients.
    gram = (m.T@m).double()
    size = gram.shape[0]
    eye = torch.eye(size,dtype=torch.float64)
    chol = torch.linalg.cholesky(eye+.25*gram)
    chart = torch.linalg.solve_triangular(chol.T,eye,upper=True)
    def objective(u):
        v = chart@torch.from_numpy(u)
        z = torch.addmv(offset,m,v.float())
        obj = torch.nn.functional.softplus((1.-y*2.)*z.double()).sum()+.5*v.square().sum()
        grad = torch.mv(m.T,torch.sigmoid(z)-y).double()+v
        return float(obj),(chart.T@grad).numpy()
    sol = minimize(objective,np.zeros(size),jac=True,method='L-BFGS-B',
                   options=dict(maxiter=120,ftol=1.e-10,gtol=1.e-5,maxls=40))
    w = (chart@torch.from_numpy(sol.x)).float()
    result = r.embed(w,arm)
    require(np.isfinite(sol.fun) and torch.isfinite(result).all(),'Invalid objective')
    return result,dict(steps=int(sol.nit),success=bool(sol.success),stop=str(sol.message),
                       weights=result.tolist(),max_grad=float(np.abs(sol.jac).max()),loss=float(sol.fun)/len(y))


def fit(frames,prior,train_ids):
    n = sum(min(f.COUNT,frames.meta[j]['voxels']) for j in train_ids)
    a = torch.empty((n,r.LABELS,r.WIDTH))
    b = torch.empty_like(a)
    target,base = torch.empty(n),torch.empty(n)
    k = 0
    for j in train_ids:
        phi,q,hits,where,y,z = frames.frame(prior,j,True)
        sl = slice(k,k+len(y))
        a[sl] = r.design(phi,q,hits,where,len(y))
        b[sl] = r.design(phi,r.wrong(q),hits,where,len(y))
        target[sl] = (y!=17).float()
        base[sl] = f.offset(z)
        k += len(y)
    require(k==n,'Missing examples')
    outputs,records = {},{}
    for mode in r.TASKS:
        outputs[mode],records[mode] = train(b if mode=='shift' else a,base,target,mode)
    return outputs,records


def main(args):
    torch.set_num_threads(2)
    require(not args.out.exists(),'New archive only')
    stamp = json.loads((f.OUT/'record.json').read_text())
    require(stamp['inputs']==f.inputs(),'Changed original run')
    timeline = monotonic()
    frames = f.Frames(args.seed)
    cm = np.zeros((len(r.TESTS),242,18,18),'i4')
    loss = np.empty((len(r.TESTS),242,5),'f8')
    folds = {}
    for i in range(4):
        train_ids,test_ids = f.x.outer.split(frames.data,frames.folds,i)
        prior = f.trained.load('center',i,train_ids,test_ids,device='cpu')
        weights,stats = fit(frames,prior,train_ids)
        gc.collect()
        c,v = f.assess(frames,test_ids,prior,weights)
        cm[:,test_ids],loss[:,test_ids] = c,v
        if args.seed==stamp['seed']:
            for mode,rec in stats.items():
                previous = stamp['folds'][str(i)]['models'][mode]
                require(rec['loss']<=previous['final']+1.e-6,'Higher objective')
        folds[i] = dict(train=train_ids,hold=test_ids,models=stats)
        print(i,round(monotonic()-timeline,2),[a['steps'] for a in stats.values()],flush=True)
    summary = f.report(cm,loss,frames.folds)
    with np.load(f.OUT/'counts.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(old['cm'][0],cm[0])
        np.testing.assert_array_equal(old['tokens'],frames.data.geometry['tokens'])
    args.out.mkdir(parents=True)
    f.utils.write(args.out/'scores.csv',summary)
    np.savez_compressed(args.out/'counts.npz',cm=cm,loss=loss,arms=r.TESTS,
                        folds=frames.folds,tokens=frames.data.geometry['tokens'])
    record = dict(folds=folds,samples=f.COUNT,seed=args.seed,inputs=f.inputs(),
                  script=digest(Path(__file__)),source=digest(f.OUT/'record.json'),
                  outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
