"""Compare a calibrated-ray MLP against appearance and probability controls.

All inputs are available before spatial pooling. Pair labels only enter the
loss or evaluation. Scoring reuses the exact set and weights from v225.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import prior_v221 as front, order_v225 as order

require,digest = front.require,front.digest
MODES = ('appearance','direction','depth')
BASE = Path('experiment_reports/v225_order')


def instead(x,p,mode):
    if mode=='appearance':
        return x
    if mode=='direction':
        return torch.zeros_like(x)
    if mode=='depth':
        return torch.cat([p,p.sqrt(),torch.log1p(88.*p[:,:80])],1)
    raise ValueError('Unknown camera counterfactual')


class Control:
    def __init__(self,bank,mode):
        self.bank,self.mode = bank,mode

    def get(self,idx,rng):
        x,d,y,p = self.bank.get(idx,rng)
        return instead(x,p,self.mode),d,y,p


@torch.inference_mode()
def experiment(bank,mode):
    proof = json.loads(front.REPORT.read_text())
    require(proof['program']==digest(Path(front.__file__)) and not proof['smoke'],'Wrong front-end training')
    rows = []
    for fold in range(4):
        tr,dev = (np.flatnonzero(v).tolist() for v in (bank.folds!=fold,bank.folds==fold))
        with torch.inference_mode(False),torch.enable_grad():
            net,hist = front.train(Control(bank,mode),tr,0)
        if mode=='appearance':
            np.testing.assert_allclose(hist,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        print(mode,fold,round(hist[-1],5),flush=True)
        for j in dev:
            y,p,v = bank.y[j],bank.p[j],bank.valid[j]
            m,s,mix = order.src.role(y.numpy())
            rows_in = np.flatnonzero(mix)
            if not len(rows_in):
                continue
            r,lo,hi,sign,q = order.pairs(m[mix],s[mix],p.numpy()[mix])
            a,b = order.src.masses(p.numpy()[mix],m[mix],s[mix])
            x = front.o.flatten(bank.x[j])
            z,l = net.rows(instead(x,p,mode),bank.d[j])
            plan = front.o.assign(p,v,l.sigmoid(),z)
            pre = plan.share[:,0]
            post = plan.mobile/plan.mass.clamp_min(1.e-20)
            i = rows_in[r]
            near = post[i,lo].numpy()
            far = post[i,hi].numpy()
            raw = l[i,lo].numpy()-l[i,hi].numpy()
            before = pre[i].numpy()
            true_after = np.where(sign>0,near,far)
            false_after = np.where(sign<0,near,far)
            # Equal total weight for each role on the ray. Positive is useful.
            gain = (np.square(1.-before)+np.square(before)
                    -np.square(1.-true_after)-np.square(false_after))*.5
            rows.append((sign,q,q*np.minimum(a,b)[r],raw,near-far,gain,np.full_like(sign,fold)))
    return [np.concatenate(e) for e in zip(*rows)]


def calculate(record,mode,reference):
    sign,w,mass,logits,score,gain,logs = record
    require(len(sign)==474541 and np.isclose(w.sum(),102052),'Other pair set')
    for fold in ['total',0,1,2,3]:
        group = np.ones_like(logs,dtype=bool) if fold=='total' else logs==fold
        name = 'total' if fold=='total' else 'log'+str(fold)
        for tag,weight in [('ray',w),('minority',mass)]:
            data = dict(near=np.ones_like(sign),raw=logits,assigned=score)
            rows = list(order.score(sign[group],weight[group],{k:v[group] for k,v in data.items()}))
            old = reference[name,tag]
            for key in ('accuracy','weight','balanced'):
                require(np.isclose(rows[0][key],float(old[key]),rtol=1.e-6),'Inconsistent weights')
            yield dict(split=name,weighting=tag,method=mode,
                       **{k:v for k,v in rows[2].items() if k!='model'},raw=rows[1]['accuracy'],
                       role_brier_gain=np.average(gain[group],weights=weight[group]),
                       signed_gap=np.average((sign*score)[group],weights=weight[group]))


def main(out):
    require(not out.exists(),'Use a fresh result directory')
    torch.set_num_threads(1)
    bank = front.Bank()
    with (BASE/'order.csv').open() as f:
        ref = {(r['split'],r['weighting']):r for r in csv.DictReader(f) if r['model']=='near'}
    results = []
    for mode in MODES:
        rows = list(calculate(experiment(bank,mode),mode,ref))
        results.extend(rows)
        print(mode,rows[:2],flush=True)
    out.mkdir(parents=True)
    order.src.save(out/'paired.csv',results)
    paths = [Path(__file__),Path(front.__file__),Path(order.__file__),front.REPORT,
             BASE/'order.csv',out/'paired.csv']
    (out/'sources.json').write_text(json.dumps({p.name:digest(p) for p in paths},indent=2)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v221_order'))
    main(parser.parse_args().out)
