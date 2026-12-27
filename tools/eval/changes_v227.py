"""Do pre-lift assignments explain the sign of observed 3D changes?

Cross-fit the 2D readout by train log. Probe the same world cells seen now
and one observation earlier. No forecast or per-object annotation here.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import csv
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import prior_v221 as f, ownership_v221 as o

require,digest = f.require,f.digest
targets = f.labels
MODES = ('independent','paired','reverse','symmetric','opposite')
GRID = (200,200,16)
COUNT = 200*200*16


def scatter(xyz,p,score,z):
    cells,valid = targets.cell_indices(xyz)
    cells,valid = o.flatten(cells),o.flatten(valid)
    r,d = valid.nonzero(as_tuple=True)
    idx = cells[r,d]
    contributions = [p[r,d]]
    for mode in MODES:
        plan = o.assign(p,valid,score,z,mode)
        contributions.append(plan.mobile[r,d])
    table = p.new_zeros((COUNT,len(contributions)))
    table.index_add_(0,idx,torch.stack(contributions,1))
    return table


def align(previous_to_current,now_index):
    """Nearest previous voxel to the current cell centre, including pitch and roll."""
    a = now_index
    xyz = torch.stack([a//3200,(a//16)%200,a%16],1).double()
    point = (xyz+.5)*.4+xyz.new_tensor([-40.,-40.,-1.])
    inv = torch.linalg.inv(torch.as_tensor(previous_to_current,dtype=torch.float64))
    return targets.cell_indices(point@inv[:3,:3].T+inv[:3,3])


def events(current,last):
    """All masks use true labels only for scoring. 17 is visible empty."""
    m,n = targets.movable(current),targets.movable(last)
    ground = (last>=11)&(last<=14)
    surface = (current>=11)&(current<=14)
    return dict(appear=(m&~n),depart=(~m&n),replace_background=m&~n&(last<17),
                expose_background=~m&n&(current<17),enter_car=(current==4)&(last==17),
                leave_car=(current==17)&(last==4),hide_surface=(current==4)&ground,
                show_surface=(last==4)&surface,stay_car=(last==4)&(current==4),
                stay_surface=ground&surface)


def compare(previous,now,previous_y,now_y,previous_mask,now_mask,pose):
    here = (now_mask.flatten()&(now_y.flatten()<18)).nonzero().flatten()
    there,ok = align(pose,here)
    keep = ok & previous_mask.flatten()[there] & (previous_y.flatten()[there]<18)
    here,there = here[keep],there[keep]
    y,x = now_y.flatten()[here],previous_y.flatten()[there]
    a,b = now[here].double(),previous[there].double()
    live = (a[:,0]>0)&(b[:,0]>0)
    ac = a[:,1:]/a[:,0:1].clamp_min(1.e-30)
    bc = b[:,1:]/b[:,0:1].clamp_min(1.e-30)
    change = ac-bc
    correct = targets.movable(y).double()[:,None]-targets.movable(x).double()[:,None]
    for kind,mask in events(y,x).items():
        use = mask&live
        diff = change[use]
        effect = diff*correct[use]
        wins = ((effect>0).double()+.5*(effect==0)).sum(0)
        error = ((diff-correct[use]).square()).sum(0)
        yield kind,np.stack([np.full(len(MODES),int(mask.sum())),np.full(len(MODES),int(use.sum())),
                             wins.numpy(),effect.sum(0).numpy(),diff.abs().sum(0).numpy(),error.numpy()],axis=1)


def summary(results):
    for (scene,kind),v in sorted(results.items()):
        for name,row in zip(MODES,v):
            n,seen,wins,gap,mag,err = row
            den = max(1,seen)
            yield dict(scene=scene,event=kind,mode=name,total=int(n),both=int(seen),
                       coverage=seen/max(1,n),accuracy=wins/den if seen and not kind.startswith('stay') else '',
                       gap=gap/den,abs_change=mag/den,error=err/den)


def observe(bank,train,gt,net,indices,results):
    y,mask = gt
    previous = None
    for j in indices:
        i = train.ids[j]
        scene = train.scenes[j]
        k,e = (torch.as_tensor(train.geometry[v][j:j+1]) for v in ('K','lidar'))
        xyz = targets.space.frustum(k,e)
        z,a = net.rows(o.flatten(train.features[j]),bank.d[j])
        now = scatter(xyz,bank.p[j],a.sigmoid(),z)
        if previous is not None and j==prevj+1 and scene==train.scenes[prevj]:
            require(train.geometry['gaps'][j,1]>0,'Bad past registration')
            h = train.ids[prevj]
            for event,values in compare(previous,now,y[h],y[i],mask[h],mask[i],train.geometry['prev2cur'][j,1]):
                for key in ('total',scene):
                    results[key,event] = results.get((key,event),0.)+values
        previous,prevj = now,j


def main(out):
    require(not out.exists(),'Use a fresh output')
    torch.set_num_threads(1)
    bank = f.Bank()
    train,pack = targets.open_train()
    gt = targets.t.train.score_targets(pack,train.ids)
    proof = json.loads(f.REPORT.read_text())
    results = {}
    for fold in range(4):
        tr,dev = (np.flatnonzero(x).tolist() for x in (bank.folds!=fold,bank.folds==fold))
        net,hist = f.train(bank,tr,0)
        np.testing.assert_allclose(hist,proof['crossfit'][str(fold)]['losses'],rtol=1.e-6,atol=1.e-8)
        with torch.no_grad():
            observe(bank,train,gt,net,dev,results)
        print('Held out',fold,len(dev),flush=True)
    out.mkdir(parents=True)
    path = out/'events.csv'
    rows = list(summary(results))
    with path.open('w') as stream:
        log = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        log.writeheader()
        log.writerows(rows)
    files = [path,Path(__file__),Path(f.__file__),Path(o.__file__),Path(targets.__file__),f.REPORT]
    info = dict(files={p.name:digest(p) for p in files},frames=242,pairs=236,roles=list(o.MOVABLE),
                training_only=True,identity=proof['folds'])
    (out/'sources.json').write_text(json.dumps(info,indent=2)+'\n')
    for row in rows:
        if row['scene']=='total' and row['mode'] in ('paired','independent'):
            print(row['event'],row['mode'],row['total'],row['both'],row['accuracy'],round(row['gap'],5))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v227'))
    main(p.parse_args().out)
