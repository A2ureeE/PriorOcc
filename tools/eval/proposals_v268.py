"""Build every past-only continuous trajectory proposal before scoring."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import context_v268 as context, observations_v266 as cache, parts_v268 as motion
x,digest,require = context.x,context.digest,context.require
OUT = Path('experiment_reports/v268_proposals.json')
WORK = Path('work_dirs/v268_proposals')


def signatures():
    paths = [Path(__file__),Path(motion.__file__),Path(context.__file__),context.OUT,cache.OUT]
    return {str(p):digest(p) for p in paths}


def read(work=WORK,report=OUT):
    meta = json.loads(report.read_text())
    require(meta['inputs']==signatures(),'Changed proposal code')
    result = {}
    for name,row in meta['stream'].items():
        filename = work/(name+'.npz')
        require(digest(filename)==row['sha'],'Corrupt proposals')
        with np.load(filename,allow_pickle=False) as values:
            result[int(name)] = dict(values)
    return result,meta


@torch.inference_mode()
def main(args):
    torch.set_num_threads(1)
    require(not args.work.exists() and not args.out.exists(),'New experiment only')
    data,_ = x.f.labels.open_train()
    folds = x.outer.grouping(data)
    rec = cache.read('train')
    maps = {}
    for fold in range(4):
        train,hold = x.outer.split(data,folds,fold)
        for k in ('center','presence'):
            maps[f'{k}{fold}'] = context.read(fold,k,train,hold)
    require(json.loads(context.OUT.read_text())['tokens']==list(data.geometry['tokens']),'Wrong context')
    args.work.mkdir(parents=True)
    last,archive = [],{}
    for j,item in enumerate(rec['frames']):
        require(item['token']==data.geometry['tokens'][j],'Wrong camera')
        if j==0 or data.scenes[j]!=data.scenes[j-1]:
            last = []
        fields = {k:a[j] for k,a in maps.items()}
        fields.update({f'wrong{f}':np.roll(fields[f'presence{f}'],50,1) for f in range(4)})
        now = motion.regions(cache.load('train',j,rec),fields)
        if j in data.anchors:
            require(len(last)==2 and folds[j-2]==folds[j-1]==folds[j],'Invalid history')
            records = data.geometry['prev2cur'][j]
            poses = np.stack([x.t.fp.tr.fc.planar(p) for p in records])
            ids,v,features = motion.candidates([*last,now],poses,data.geometry['gaps'][j])
            require(all(np.isfinite(a).all() for a in [v,*features.values()]),'Broken motion features')
            file = args.work/(str(j)+'.npz')
            np.savez_compressed(file,index=now.index,extent=now.extent,kind=now.kind,
                                ids=ids,velocity=v.astype('f'),**{k:a.astype('f') for k,a in features.items()})
            archive[j] = dict(fold=int(folds[j]),sha=digest(file),regions=now.n,proposals=len(ids))
            if j%40==0:
                print(j,now.n,len(ids),flush=True)
        last = last[-1:]+[now]
    require(set(archive)==data.anchors,'Missing proposals')
    args.out.write_text(json.dumps(dict(inputs=signatures(),stream=archive),allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--work',type=Path,default=WORK)
    main(p.parse_args())
