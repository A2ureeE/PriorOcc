"""Replay fitted streams before evaluating co-visible arrivals, exits and restoration."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
from functools import lru_cache
from time import perf_counter
import csv
import gc
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v352 as history, events_v358 as law

run,parent,branch = history.run,history.parent,history.branch
require,digest,ROOT = run.require,run.digest,run.ROOT
MODES = ('prior','memory','off')


class Shared:
    def __init__(self):
        self.last = None
        self.total = 0

    def compute(self,rgb,inputs,model,student,bonus):
        if self.last is not rgb:
            raw,shift,cue,_ = branch.visual(model,rgb,inputs,student,bonus,False)
            self.last = rgb
            self.total += 1
            self.value = raw,dict(prior=(shift,cue),off=(torch.zeros_like(shift),cue))
            self.primary = history.packed.fast.observe(raw,shift)
        return self.value


class Memory:
    def __init__(self,shared):
        self.shared = shared

    def compute(self,*args):
        _,signals = self.shared.compute(*args)
        return (*self.shared.primary,signals['prior'][1])


def build(args,k,s,data):
    prior,ablation,native = ('v350','v352','v344_m1') if not s else ('v350b','v352b','v344b')
    folder = ROOT/ablation/str(k)
    previous = ROOT/prior/str(k)/'record.json'
    record = folder/'record.json'
    old,current = [json.loads(p.read_text()) for p in (previous,record)]
    spec = current['spec']
    require(spec['sources']['initial']==digest(previous) and spec['scope']==old['spec']['scope'] and
            spec['fold']==k and spec['replica']==s and spec['code']==history.files()
            and spec['scope']['manifest']['source']==digest(args.source),'Different matched experiment')
    model_file = args.weights/native/str(k)/'blind.pt'
    state = torch.load(model_file,map_location='cpu',weights_only=True)
    require(run.driver.learn.content_hash(state)==spec['sources']['state'],'Unmatched spatial state')
    options = SimpleNamespace(source=args.source,store=args.weights/prior,replica=s)
    net = parent.attach(options,k,state)
    shared = Shared()
    models = {name:history.Route(net,name,Memory(shared)) if name=='memory' else parent.Stream(net,name,shared)
              for name in MODES}
    for mode,h in models.items():
        head = (current if mode=='memory' else old)['fit']['models'][mode]
        h.clock = run.t.kernel.prepare(run.ref.restore('raw',head))
    path = folder/'counts.npz'
    require(digest(path)==current['outputs']['counts.npz'],'Changed score table')
    with np.load(path,allow_pickle=False) as f:
        indices = f['indices'].tolist()
        np.testing.assert_array_equal(np.asarray(data.tokens)[indices],f['tokens'])
        ref = np.stack([f['cm'][list(f['arms']).index(mode+'_fit')] for mode in MODES])
    return models,shared,indices,ref,digest(record)


@torch.no_grad()
def replay(args,k,s,data):
    models,shared,indices,ref,signature = build(args,k,s,data)
    counts = np.zeros((len(models),5,19,18,18),dtype='i8')
    scores = np.zeros_like(ref)
    anchors = set(data.anchors)
    allowed = set(indices)
    windows = 0
    for pos,j in enumerate(indices):
        frame = data.current(j)
        # Each model has been called on exactly the observations through j.
        outputs = []
        for mode,h in models.items():
            if mode=='memory':
                result = h.sample(frame,other=h.clock)[0]
            else:
                result = h.step(frame.rgb,parent.online.inputs(frame))
            outputs.append(result.cpu().numpy())
        start,visible = data.read(j)
        for i,pred in enumerate(outputs):
            scores[i,pos,0] = run.valid.mini_scores.confusion(start,visible,pred[0])
        if j not in anchors:
            continue
        windows += 1
        transform = np.eye(4)
        for at in range(1,5):
            future = j+at
            require(future in allowed and data.scenes[j]==data.scenes[future],'Event left its fold')
            transform = data.motion[future,1]@transform
            ids,truth = law.pair(start,visible,*data.read(future),transform)
            for i,pred in enumerate(outputs):
                cube = law.histogram(ids,truth,pred[at])
                scores[i,pos,at] = cube.sum(0)
                counts[i,at] += cube
    np.testing.assert_array_equal(scores.sum(-1),ref.sum(-1))
    np.testing.assert_array_equal(counts.sum(-1),np.broadcast_to(counts[0].sum(-1),counts.shape[:-1]))
    minimum = np.abs(scores.astype('i8')-ref).sum((1,2,3,4))*.5/ref.sum((1,2,3,4))
    require(shared.total==len(indices) and minimum.max()<.003,'Different replay or image count')
    return counts,dict(record=signature,frames=len(indices),windows=windows,minimum=minimum.tolist(),
                       scenes=sorted(set(data.scenes[i] for i in indices)))


def table(arms,split,group):
    for name,x in zip(MODES,arms):
        for h in range(5):
            totals = x[h] if h else x[1:].sum(0)
            for c in (2,4,6,7,9,10):
                yield dict(split=split,group=group,model=name,step=h,category=c,**law.totals(totals,c))


def main(args):
    require(not args.out.exists(),'Choose a new output directory')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    train,val = run.valid.sequence.splits(args.root,'v1.0-mini')
    start = perf_counter()
    rows,records,arrays = [],{},{}
    for name,data,keys in [('test',val,[-1]),('train',train,[0,1,2,3])]:
        if args.dev_only and name=='train':
            continue
        data.read = lru_cache(maxsize=8)(data.read)
        data.rgb = lru_cache(maxsize=len(data.tokens))(data.rgb)
        stack = []
        for k in keys:
            counts = []
            for s in (0,1):
                cube,info = replay(args,k,s,data)
                counts.append(cube)
                records[f'{k}_{s}'] = info
                print('events',k,s,info['windows'],info['minimum'],round(perf_counter()-start,1),flush=True)
                gc.collect()
                torch.cuda.empty_cache()
            arrays[str(k)] = np.stack(counts)
            stack.append(np.mean(counts,0))
            if k>=0:
                rows.extend(table(stack[-1],name,str(k)))
        rows.extend(table(sum(stack),name,'all'))
        require(sum(records[f'{k}_0']['windows'] for k in keys)==len(data.anchors),'Missed an anchor')
        data.rgb.cache_clear()
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'counts.npz',arms=MODES,**arrays)
    with (args.out/'events.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record = dict(records=records,seconds=perf_counter()-start,code=digest(Path(__file__)),events=digest(Path(law.__file__)),
                  outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--weights',type=Path,default=Path('work_dirs'))
    parser.add_argument('--out',type=Path,default=ROOT/'v358')
    parser.add_argument('--dev-only',action='store_true')
    main(parser.parse_args())
