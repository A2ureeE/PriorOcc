"""Find whether shared intermediate image features recover early semantics."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import taps_v261 as taps, priority_v258 as balance

x,require,digest = taps.x,taps.require,taps.digest
ROOT = Path('work_dirs/v261_fit')
OUT = Path('experiment_reports/v261')


def load(layer,fold,train,hold,epoch=6,device='cuda',work=ROOT,out=OUT):
    info = json.loads((out/'summary.json').read_text())
    for file in [Path(__file__),Path(balance.__file__),Path(taps.__file__),taps.OUT]:
        require(info['inputs'][file.name]==digest(file),'Inconsistent shared image experiment')
    return balance.warm.load(layer,fold,train,hold,epoch,device,work,out)


def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'Fresh comparison only')
    data,_ = x.f.labels.open_train()
    bank = x.f.Bank()
    np.testing.assert_array_equal(bank.folds,x.outer.grouping(data))
    del bank.x
    first,_,teacher = balance.labels_for_training()
    labels = balance.targets(bank,first)
    records,results,counts = {},[],{}
    require(json.loads(taps.OUT.read_text())['frames']==list(data.geometry['tokens']),'Different input order')
    for layer in args.layers:
        start = time.monotonic()
        bank.x = taps.read(layer)
        records[layer] = {}
        cms = []
        for fold in range(4):
            train,hold = x.outer.split(data,bank.folds,fold)
            dest = args.work/layer/str(fold)
            dest.mkdir(parents=True)
            rows,cm,summary = balance.run(bank,train,hold,fold,args.loss,teacher,first,labels,dest)
            for row in rows:
                row['model'] = layer
            records[layer][fold] = summary
            results.extend(rows)
            cms.append(cm)
        del bank.x
        counts[layer] = np.stack(cms)
        print(layer,round(time.monotonic()-start,1),flush=True)
    balance.export(args.out,records,results,counts)
    report = args.out/'summary.json'
    info = json.loads(report.read_text())
    info.update(loss=args.loss)
    for file in [Path(__file__),Path(taps.__file__),taps.OUT]:
        info['inputs'][file.name] = digest(file)
    report.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--loss',choices=('balanced','clear','hard','roll'),default='balanced')
    p.add_argument('--layers',nargs='+',choices=taps.LAYERS,default=taps.LAYERS)
    main(p.parse_args())
