"""Matched 2D semantic controls. Only six training scenes can be opened here."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import order_v221 as control

f = control.front
require,digest = f.require,f.digest
OUT = Path('experiment_reports/v248_front.json')
WORK = Path('work_dirs/v248_front')


def load(kind,device='cuda',path=OUT,root=WORK):
    rec = json.loads(path.read_text())
    require(rec['training_only'] and rec['frames']==242 and rec['prior']==digest(f.REPORT)
            and rec['code']==digest(Path(__file__)) and rec['control']==digest(Path(control.__file__)),
            'Mismatched control models')
    file = root/(kind+'.pt')
    require(rec['sha256'][kind]==digest(file),'Control inputs changed')
    data = torch.load(file,map_location='cpu',weights_only=True)
    if kind=='position':
        require(data['q'].shape==(4224,17) and data['a'].shape==(4224,88),'Wrong training statistics')
        return data['q'].to(device),data['a'].to(device)
    model = f.Prior()
    model.load_state_dict(data)
    return model.to(device).eval().requires_grad_(False)


def main(out,work):
    require(not out.exists() and not work.exists(),'Need a new training output')
    torch.set_num_threads(1)
    bank = f.Bank()
    ids = list(range(len(bank.x)))
    require(len(ids)==242,'Only the complete training split')
    work.mkdir(parents=True)
    meta = dict(code=digest(Path(__file__)),control=digest(Path(control.__file__)),prior=digest(f.REPORT),
                training_only=True,frames=len(ids),seed=0,sha256={},losses={})
    for name in ('depth','direction','position'):
        if name=='position':
            with torch.no_grad():
                original = f.load(0)
                q,a = torch.zeros((4224,17)),torch.zeros((4224,88))
                for j in ids:
                    z,u = original.rows(f.o.flatten(bank.x[j]),bank.d[j])
                    q += z.softmax(1)/len(ids)
                    a += u.sigmoid()/len(ids)
                state = dict(q=q,a=a)
        else:
            model,losses = f.train(control.Control(bank,name),ids,0)
            state = model.state_dict()
            meta['losses'][name] = losses
        path = work/(name+'.pt')
        torch.save(state,path)
        meta['sha256'][name] = digest(path)
        print(name,meta['losses'].get(name),flush=True)
    out.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for name in meta['sha256']:
        load(name,'cpu',out,work)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--report',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    args = p.parse_args()
    main(args.report,args.work)
