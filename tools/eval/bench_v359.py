"""Measure the marginal cost of a camera-row semantic reference after lifting."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_v349 as b
from projects.priorocc31 import native,deploy,sequence

require,digest,ROOT = b.require,b.digest,b.ROOT


class Residual(deploy.Runtime):
    """Keep the original motion observation and second-frame history semantics."""
    def grid(self,feature,layer,k,e,debug=False,keep=False):
        grid,xyz,p = native.lift(self.model,feature,k,e)
        code = native.image_code(self.student,layer,xyz)
        base = code.view(6,16,44,102)
        ref = ((base.sum(2,keepdim=True)-base)/43.).view_as(code)
        shift,cue = native.write(xyz,p,code,self.bonus,keep)
        correction,_ = native.write(xyz,p,ref,self.bonus,False)
        return grid,(shift-correction).contiguous(),cue


def load(args,seed):
    weights = args.store/f'native_{seed}.pt'
    model_sha = json.loads(weights.with_suffix('.json').read_text())['sha256']
    net,family,src = deploy.read(weights,model_sha)
    base = ROOT/('v350b' if seed else 'v350')/'-1/record.json'
    path = ROOT/('v357b' if seed else 'v357')/'-1/record.json'
    desc = json.loads(path.read_text())
    require(family=='native' and src['replica']==seed and desc['spec']['replica']==seed
            and src['time']=='prior_fit' and digest(base)==src['record']==desc['spec']['sources']['initial'],
            'Wrong base model or temporal fit')
    b.package.select(net,desc['fit']['models']['residual']['weights'])
    readers = dict(prior=deploy.load(weights,model_sha,'graph'),residual=Residual(net,'native','graph'))
    return readers,dict(spatial=model_sha,prior=digest(base),residual=digest(path))


def profile(args,data,frames,seed):
    b.bench.release()
    readers,meta = load(args,seed)
    for v in readers.values():
        b.prime(v,frames)
    queues = {k:b.valid.Delayed(len(frames),data.anchors,data.scenes) for k in readers}
    random = np.random.default_rng(359+seed)
    rows = []
    for j,frame in enumerate(frames):
        results = {}
        for slot,key in enumerate(random.permutation(list(readers)).tolist()):
            torch.cuda.synchronize()
            start = perf_counter()
            labels = readers[key].predict(frame)
            torch.cuda.synchronize()
            ms = (perf_counter()-start)*1000.
            rows.append(dict(name=key,seed=seed,frame=j,slot=slot,scene=data.scenes[j],
                             cold=bool(frame.gaps[-1]==0.),ms=ms))
            results[key] = labels.cpu().numpy()
        truth,mask = data.read(j)
        for key,q in queues.items():
            q.score(j,results[key],truth,mask)
    require(all(len(r.graphs)==2 and all(g.calls==4+len(frames) for g in r.graphs) for r in readers.values()),
            'Missing graph execution')
    cm = np.stack([q.finish() for q in queues.values()])
    folder = ROOT/('v357b' if seed else 'v357')/'test'
    rec = json.loads((folder/'record.json').read_text())
    require(rec['parts']['-1']==meta['residual'] and rec['outputs']['counts.npz']==digest(folder/'counts.npz'),
            'Different held-out trial')
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['tokens'],data.tokens)
        old = np.stack([f['cm'][list(f['arms']).index(k+'_fit')] for k in queues])
    np.testing.assert_array_equal(cm.sum(-1),old.sum(-1))
    diff = np.abs(cm.astype('i8')-old).sum((1,2,3,4))*.5/old.sum((1,2,3,4))
    require(diff.max()<.003,'Unexpected output drift')
    meta['minimum'] = diff.tolist()
    return cm,meta,rows


@torch.inference_mode()
def main(args):
    require(not args.out.exists(),'New comparison only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    _,data = sequence.splits(args.root,'v1.0-mini')
    frames = []
    for j in range(len(data.tokens)):
        f = data.current(j)
        frames.append(f._replace(rgb=f.rgb.pin_memory()))
    print('loaded',len(frames),flush=True)
    counts,logs,rows = [],[],[]
    for s in range(2):
        cm,meta,values = profile(args,data,frames,s)
        counts.append(cm)
        logs.append(meta)
        rows.extend(values)
        print('validated',s,meta['minimum'],flush=True)
    cm = np.stack(counts,1)
    args.out.mkdir(parents=True)
    summaries = []
    keys = ['prior','residual']
    arrays = []
    for key,x in zip(keys,cm):
        steady = np.array([r['ms'] for r in rows if r['name']==key and not r['cold']])
        require(len(steady)==316,'Missing steady frames')
        arrays.append(steady)
        result,_ = b.valid.audit_v280.collect(key,'all',x.sum(1,dtype='i8'))
        result.update(ms=float(steady.mean()),fps=float(1000./steady.mean()),p90=float(np.quantile(steady,.9)))
        summaries.append(result)
        print(key,*[round(result[k],4) for k in ('ms','fps','p90','now','future')],flush=True)
    np.savez_compressed(args.out/'counts.npz',arms=keys,cm=cm,scenes=data.scenes,tokens=data.tokens,
                        anchors=np.isin(np.arange(len(data.tokens)),data.anchors))
    b.valid.audit_v280.dev.a.write(args.out/'timings.csv',rows)
    b.valid.audit_v280.dev.a.write(args.out/'scores.csv',summaries)
    gap = arrays[1]-arrays[0]
    report = dict(code=b.bench.driver.sources((__file__,b.__file__,native.__file__,deploy.__file__)),
                  device=torch.cuda.get_device_name(),inputs=logs,pairs=len(gap),mean=float(gap.mean()),
                  median=float(np.median(gap)),slower=int((gap>0).sum()),
                  outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--store',type=Path,default=Path('work_dirs/v349/deployed'))
    parser.add_argument('--out',type=Path,default=ROOT/'v359')
    main(parser.parse_args())
