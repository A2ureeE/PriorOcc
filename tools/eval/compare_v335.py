"""Recompute the 156 time parameters on the measured routes of each spatial trial."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v332 as study

validate,driver,model = study.validate,study.driver,study.model
require,digest,ROOT = study.require,study.digest,study.ROOT
ARMS = ['v333/proper','v333/now','v334/individual','v334/local','v334/shuffle','v334/image','v334/shift']


def get_trial(args,train,val,item):
    version,name = item.split('/')
    require(version.isalnum() and name.isidentifier(),'Invalid trial')
    report = ROOT/version/'record.json'
    data = json.loads(report.read_text())
    spec = data['spec']
    require(spec['train']==train.identity and spec['val']==val.identity and spec['smoke']==0
            and spec['replica']==args.replica and spec['source']==digest(args.source)
            and spec['bundle']==digest(args.bundle/'record.json'),'Changed trial or initial weights')
    row = data['arms'][name]
    path = args.store/version/(name+'.pt')
    require(digest(path)==row['file'] and row['name']==name and spec['code']==row['code']
            and len(row['steps'])==(len(train.anchors)+spec['batch']-1)//spec['batch'],'Invalid trial file')
    state = torch.load(path,map_location='cpu',weights_only=True)
    require(driver.learn.content_hash(state)==row['state'],'Weights do not match the trained model')
    net = model.Network(replay=False)
    net.load_state_dict(state,strict=True)
    return net,dict(file=row['file'],state=row['state'],record=digest(report),trial=item)


def reference(arms,cm,entries,val):
    results = {}
    for arm,entry in entries.items():
        version,name = entry['trial'].split('/')
        path = ROOT/version/'counts.npz'
        require(digest(path)==json.loads(path.with_name('record.json').read_text())['outputs']['counts.npz'],
                'Invalid reference')
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['tokens'],val.tokens)
            np.testing.assert_array_equal(f['scenes'],val.scenes)
            np.testing.assert_array_equal(np.flatnonzero(f['anchors']),val.anchors)
            old = f['cm'][list(f['arms']).index(name)]
            live = cm[arms.index(arm)]
            np.testing.assert_array_equal(old.sum(-1),live.sum(-1))
            diff = int(np.abs(old.astype('i8')-live).sum()//2)
            require(diff/old.sum()<.003,'Different validation outputs')
            results[arm] = dict(minimum=diff,counts=digest(path))
    return results


def main(args):
    require(not args.out.exists(),'New folder only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,val = validate.sequence.splits(args.root,args.version)
    files = study.sources((__file__,))
    start = perf_counter()
    with torch.no_grad():
        streams = {'initial':study.Routes(driver.initial(args))}
        records = {'initial':dict(trial=args.trials[0].split('/')[0]+'/initial')}
        for item in args.trials:
            name = item.split('/')[1]
            require(name not in streams and not name.endswith('_fit'),'Duplicate trial name')
            net,records[name] = get_trial(args,train,val,item)
            streams[name] = study.Routes(net)
    heads,details = study.recalibrate(streams,train,args.replica)
    arms,cm = study.evaluate(streams,heads,val)
    references = reference(arms,cm,records,val)
    require(files==study.sources((__file__,)),'Changed code during fit')
    study.save(args.out,arms,cm,val,dict(inputs=files,train=train.identity,val=val.identity,fit=details,
                                         seconds=perf_counter()-start,trials=records,replica=args.replica,
                                         reference=references))


def parser():
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--store',type=Path,default=Path('work_dirs'))
    p.add_argument('--trials',nargs='+',default=ARMS)
    p.add_argument('--replica',type=int,choices=[0,1],default=0)
    p.set_defaults(version='v1.0-mini',bundle=validate.learn.DEFAULT)
    return p


if __name__=='__main__':
    main(parser().parse_args())
