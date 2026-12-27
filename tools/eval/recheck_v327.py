"""Attribute RGB replay drift by reusing *only* one frame's two projected tensors.

Four histories are evaluated independently. The locked control shares the exact
result of the floating-point scatter with the raw reader. No prediction or
previous state crosses streams. This is a diagnostic, never a benchmark.
"""
from argparse import ArgumentParser
from pathlib import Path
from itertools import combinations
import sys
import json
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import validate_v327 as valid, audit_v327 as audit, bench_v321 as bench

seq,model,online = valid.sequence,valid.model,valid.online
require,digest,ROOT = audit.require,audit.digest,audit.ROOT


class Raw(valid.Predictor):
    def grid(self,feature,layer,k,e,**kwargs):
        self.original = feature,layer,k,e
        self.output = super().grid(feature,layer,k,e,**kwargs)
        return self.output


class Paired(online.Stream):
    def __init__(self,source,ref,freeze=False):
        self.first,self.freeze = ref,freeze
        super().__init__(source,prepared=True)
        self.largest = torch.zeros(2,device='cuda')
        self.mismatch = torch.zeros((),dtype=torch.long,device='cuda')

    def grid(self,feature,layer,k,e,**kwargs):
        for old,new in zip(self.first.original,(feature,layer,k,e)):
            self.mismatch += (old!=new).sum()
        if self.freeze:
            return self.first.output
        result = super().grid(feature,layer,k,e,**kwargs)
        error = torch.stack([(a-b).abs().amax().float() for a,b in zip(self.first.output[:2],result[:2])])
        self.largest = torch.maximum(self.largest,error)
        return result


def compare(x,y):
    np.testing.assert_array_equal(x.sum(-1),y.sum(-1))
    a,b = [audit.summarize(z.astype('i8').sum(0)) for z in (x,y)]
    return dict(minimum=int(np.abs(x.astype('i8')-y).sum()//2),delta={k:b[k]-a[k] for k in a})


@torch.inference_mode()
def run(args):
    require(not args.out.exists(),'Fresh diagnostic only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    _,ds = seq.splits(args.root,'v1.0-mini')
    data,(labels,masks),images = bench.b.split()
    original = Raw(model.Network(False).load_bundle(args.source,online.ROOT,0))
    readers = dict(raw=original,staged=Paired(args.source,original),
                   repeat=Paired(args.source,original),locked=Paired(args.source,original,True))
    first = original.net.state_dict()
    for arm,net in readers.items():
        params = net.net.state_dict()
        require(first.keys()==params.keys() and all(torch.equal(p,params[k]) for k,p in first.items()),
                'Different initial weights')
    count = len(ds.tokens)
    require(count==len(images)==162 and set(ds.anchors)==set(data.anchors),'Missing frames')
    records = {k:valid.Delayed(count,ds.anchors,ds.scenes) for k in readers}
    host = torch.empty_like(images[0],pin_memory=True)
    pairs = list(combinations(readers,2))
    different = np.zeros((len(pairs),count,5),dtype='i8')
    for j in range(count):
        raw = ds.current(j)
        inputs = (raw.k[None],raw.extrinsics[None],raw.motion.numpy(),raw.gaps.numpy())
        host.copy_(images[j])
        require(torch.equal(raw.rgb,host),'Different RGB at '+str(j))
        staged = bench.last.use.observations(data.geometry,j,'prior')
        for x,y in zip(inputs,staged):
            np.testing.assert_array_equal(x,y)
        values = {k:v.step(raw.rgb,inputs) if k=='raw' else v.step(host,staged) for k,v in readers.items()}
        for n,(a,b) in enumerate(pairs):
            different[n,j] = (values[a]!=values[b]).sum((1,2,3)).cpu().numpy()
        target,visible = ds.read(j)
        np.testing.assert_array_equal(visible,masks[data.ids[j]].numpy())
        np.testing.assert_array_equal(target[visible],labels[data.ids[j]].numpy()[visible])
        for arm,result in values.items():
            records[arm].score(j,result.cpu().numpy(),target,visible)
        if j%40==0:
            print(j,different.sum((1,2)),flush=True)
    drift = {k:dict(inputs=int(v.mismatch),max_grid_shift=v.largest.tolist()) for k,v in readers.items() if k!='raw'}
    require(all(z['inputs']==0 for z in drift.values()),'Unmatched encoder or geometry')
    require(not different[pairs.index(('raw','locked'))].any(),'The numerical difference is not isolated')
    tables = {k:s.finish() for k,s in records.items()}
    raw_path = ROOT/'v327/counts.npz'
    require(digest(raw_path)==audit.read(raw_path.with_name('record.json'))['outputs']['counts.npz'],
            'Changed raw counts')
    with np.load(raw_path,allow_pickle=False) as f:
        tables['recorded_raw'] = f['cm'][0]
    other = ROOT/'v321/prepared'
    tables['recorded_staged'] = audit.baseline.dev.a.load(other)[0]['fitted0']
    comparisons = {a+'_'+b:compare(tables[a],tables[b]) for a,b in combinations(tables,2)}
    result = dict(inputs_verified=count*6,weights_verified=len(first),diagnostics=drift,
                  labels={a+'_'+b:different[n].sum(0).tolist() for n,(a,b) in enumerate(pairs)},
                  comparisons=comparisons,original=digest(raw_path),staged=digest(other/'counts.npz'),
                  code={str(Path(p).resolve().relative_to(Path.cwd())):digest(Path(p)) for p in
                        (__file__,bench.__file__,online.__file__,online.live.fast.__file__,valid.__file__,audit.__file__)})
    args.out.mkdir(parents=True)
    np.savez_compressed(args.out/'counts.npz',**tables,different=different)
    result['counts'] = digest(args.out/'counts.npz')
    (args.out/'record.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(drift,result['labels'],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--source',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    run(p.parse_args())
