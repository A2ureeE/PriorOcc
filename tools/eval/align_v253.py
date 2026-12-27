"""What do the teacher and the spatial network see at identical camera samples?"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import torch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import teacher_v253 as tutor, ratio_v251 as audit
from tools.eval import audit_v211 as save

require,digest = tutor.require,tutor.digest
SUPPORTED = sorted(tutor.city.SHARED)


def mapped(src):
    """17 shared/unsupported channels and an extra outcome for unmatched labels."""
    projection = torch.zeros(19,18,device=src.device)
    for i in range(19):
        code = tutor.city.TABLE[i]
        projection[i,code if code!=255 else 17] = 1.
    return src@projection


def score(name,q,y,folds):
    label = y.long()
    valid = label>=0
    truth = valid&torch.isin(label,torch.tensor(SUPPORTED))
    top = q.argmax(2)
    good = top==label
    for fold in (-1,0,1,2,3):
        use = truth if fold==-1 else truth&(folds[:,None]==fold)
        for scope,categories in [('all',SUPPORTED),('vru',[2,6,7]),('road',[11,13,14]),
                                 ('car',[4]),('pedestrian',[7]),('bike',[2]),('moto',[6]),
                                 ('structure',[15]),('truck',[10])]:
            group = use if scope=='all' else use&torch.isin(label,torch.tensor(categories))
            n = int(group.sum())
            if n:
                at = q[group].gather(1,label[group].reshape(-1,1)).flatten()
                yield dict(name=name,log=fold,scope=scope,n=n,hits=int(good[group].sum()),
                           accuracy=float(good[group].float().mean()),mean_ref=float(at.mean()),
                           nll=float(-at.clamp_min(1.e-8).log().mean()))


def main(out):
    require(not out.exists(),'New diagnostic required')
    torch.set_num_threads(2)
    meta = json.loads((audit.OUT/'summary.json').read_text())
    def read(name):
        path = audit.WORK/name
        require(meta['inputs'][name]==digest(path),'Modified train labels or folds')
        return torch.load(path,weights_only=True,map_location='cpu')
    r,held = read('render.pt'),read('held.pt')
    folds,y = held['fold'].long(),r['y']
    require(y.shape==(242,4224) and len(folds.unique())==4,'Unexpected training records')
    records = []
    for name,q in [('spatial',r['spatial']),('first',held['prior'])]:
        records.extend(score(name,q,y,folds))
    for mode in ('endpoint','center','stretch'):
        mapped_q = mapped(tutor.load(mode))
        records.extend(score(mode,mapped_q,y,folds))
        if mode=='endpoint':
            grid = mapped_q.view(242,6,16,44,18)
            for k,dim,by in [('roll',3,22),('camera',1,3)]:
                records.extend(score(k,grid.roll(by,dim).reshape_as(mapped_q),y,folds))
    out.mkdir(parents=True)
    save.write(out/'alignment.csv',records)
    report = dict(shared=SUPPORTED,visible=int((y>=0).sum()),unmatched=int(((y>=0)&~torch.isin(y,torch.tensor(SUPPORTED))).sum()),
                  inputs=[digest(Path(__file__)),digest(tutor.RECORD),digest(audit.OUT/'summary.json')],
                  result=digest(out/'alignment.csv'))
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for row in records:
        if row['log']==-1 and row['scope']=='all':
            print(row['name'],row['n'],round(row['accuracy']*100,3),round(row['nll'],3))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v253'))
    main(p.parse_args().out)
