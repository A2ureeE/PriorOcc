"""Route shared image support to its own class using matched temporal fits."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import gc
import json
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v351 as branch

parent,run,valid = branch.parent,branch.run,branch.valid
require,digest,ROOT = branch.require,branch.digest,branch.ROOT
reference = branch.reference
online,packed = parent.online,parent.packed
from projects.priorocc31 import camera,ownership as law
MODES = ('conserve','opposite','specific','consensus')


def files():
    return {**branch.files(),**run.driver.sources((__file__,branch.__file__,law.__file__))}


class Shared:
    def __init__(self):
        self.last = None
        self.frames = 0
        self.audit = []

    def compute(self,rgb,inputs,stream):
        if self.last is rgb:
            return self.value
        self.last = rgb
        self.frames += 1
        raw,shift,cue,_ = branch.visual(stream.model,rgb,inputs,stream.student,stream.bonus,False)
        original,packet = packed.fast.observe(raw,shift)
        if not hasattr(self,'index'):
            self.index = camera.compact(torch.arange(640000,device=raw.device))
        dense = shift.index_select(0,self.index)
        role = stream.net.observation.role
        gain = stream.bonus[0,:3]
        q = cue[:,:17].index_select(0,self.index).float()
        now = original.view(-1,18)
        store = {}
        stats = []
        check = self.frames%50==1
        for reverse,name in enumerate(MODES[:2]):
            result = law.concentrated(now,q,gain,role,reverse)
            if check:
                stats.extend([((result[:,:17]-now[:,:17])@role).abs().max(),
                              (result[:,17]-now[:,17]).abs().max()])
            store[name] = result.view_as(raw).half().contiguous()
        other = law.alternatives(raw.view(-1,18),dense,q,gain,role)
        for name,value in zip(MODES[2:],other):
            store[name] = value.view_as(raw).half().contiguous()
            if check:
                stats.append((value.sum(1)-1.).abs().max())
        if check:
            self.audit.append(torch.stack(stats))
        self.value = store,packet,cue
        return self.value

    def inspect(self):
        error = torch.stack(self.audit).max(0).values.tolist()
        require(max(error)<2.e-6,'Invalid group mass or background')
        return dict(frames=self.frames,checks=len(self.audit),max_error=error)


class Route(parent.Stream):
    def observe_camera(self,rgb,inputs,seed):
        pose,cold = packed.live.reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None:
            raise ValueError('Missing first frame')
        grids,packet,cue = self.shared.compute(rgb,inputs,self)
        self.host[self.slot].copy_(packet,non_blocking=True)
        self.ready.record()
        return grids[self.mode],online.path(*inputs[2:],pose),cold,cue


@torch.no_grad()
def build(args,k,state,desc,train):
    shared = Shared()
    net = parent.attach(args,k,state)
    streams = {mode:Route(net,mode,shared) for mode in MODES}
    return streams,shared


def trial(args,k,train,val,desc,code):
    folder = args.out/str(k)
    state,_,sources = parent.archived(args,k,desc)
    data = train if k>=0 else val
    selected = desc['test']
    tokens = np.asarray(data.tokens)[selected]
    refs,signature = reference(args,k,desc,selected,tokens,sources)
    sources['initial'] = signature
    for tag in (args.prior,args.control):
        with np.load(ROOT/tag/str(k)/'counts.npz',allow_pickle=False) as f:
            np.testing.assert_array_equal(f['tokens'],tokens)
    cfg = dict(fold=k,code=code,replica=args.replica,seed=args.seed,scope=desc,train=train.identity,
               val=val.identity,sources=sources)
    if args.resume and (folder/'record.json').exists():
        old = json.loads((folder/'record.json').read_text())
        require(old['spec']==cfg and old['outputs']['counts.npz']==digest(folder/'counts.npz'),
                'Changed native experiment')
        return
    require(not folder.exists(),'Output exists')
    start = perf_counter()
    streams,shared = build(args,k,state,desc,train)
    heads,fit = run.fit_all(streams,train,desc,args.replica)
    print('readout',k,round(perf_counter()-start,2),flush=True)
    names,cm = parent.replay(streams,heads,data,selected,refs)
    audit = shared.inspect()
    require(audit['frames']==len(desc['manifest']['train'])+len(selected) and files()==code,
            'Expected a single shared visual forward per observation')
    folder.mkdir(parents=True)
    np.savez_compressed(folder/'counts.npz',arms=names,cm=cm,indices=selected,tokens=tokens)
    row = dict(spec=cfg,fit=fit,audit=audit,device=torch.cuda.get_device_name(),seconds=perf_counter()-start,
               outputs={'counts.npz':digest(folder/'counts.npz')})
    (folder/'record.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    print('done',k,audit,round(row['seconds'],2),flush=True)


def summarize(args,data,name,keys):
    counts = run.metadata(name)
    assigned = np.zeros(len(data.tokens),dtype=bool)
    arms,cm = None,None
    sources = {}
    for k in keys:
        src = args.out/str(k)/'record.json'
        if not src.exists():
            return
        row = json.loads(src.read_text())
        sources[str(k)] = digest(src)
        path = src.with_name('counts.npz')
        require(row['outputs']['counts.npz']==digest(path) and row['spec']['fold']==k and
                row['spec']['seed']==args.seed and row['spec']['replica']==args.replica and
                row['spec']['code']==files(),'Different completed result')
        with np.load(path,allow_pickle=False) as f:
            if arms is None:
                arms = list(f['arms'])
                cm = np.zeros((len(arms),len(data.tokens),5,18,18),dtype='i4')
            ix = f['indices']
            require(arms==list(f['arms']) and not assigned[ix].any(),'Overlapping validation rows')
            np.testing.assert_array_equal(counts['tokens'][ix],f['tokens'])
            if k>=0:
                np.testing.assert_array_equal(ix,np.flatnonzero(counts['folds']==k))
            cm[:,ix] = f['cm']
            assigned[ix] = True
    require(assigned.all(),'Missing frames in merged result')
    out = args.out/name
    if args.resume and (out/'record.json').exists():
        old = json.loads((out/'record.json').read_text())
        require(old['parts']==sources and old['outputs']['counts.npz']==digest(out/'counts.npz'),
                'Changed aggregate scores')
        return
    out.mkdir(parents=True)
    np.savez_compressed(out/'counts.npz',arms=arms,cm=cm,**counts)
    valid.csv(out,cm,arms,counts['scenes'])
    report = dict(parts=sources,seed=args.seed,replica=args.replica,
                  outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')



def main(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,val = valid.sequence.splits(args.root,'v1.0-mini')
    metadata = run.prepare(args,train,val)
    for data in (train,val):
        data.rgb = lru_cache(maxsize=len(data.tokens))(data.rgb)
        data.read = lru_cache(maxsize=len(data.tokens))(data.read)
    code = files()
    for k in args.folds:
        if args.prepare:
            state,_,_ = parent.archived(args,k,metadata[k])
            parent.attach(args,k,state)
            del state
        else:
            trial(args,k,train,val,metadata[k],code)
        gc.collect()
        torch.cuda.empty_cache()
    if not args.prepare:
        summarize(args,train,'train',[0,1,2,3])
        summarize(args,val,'test',[-1])


if __name__=='__main__':
    parser = run.parser()
    parser.add_argument('--prior',default='v343')
    parser.add_argument('--control',default='v344_m1')
    parser.add_argument('--native-store',type=Path,default=Path('work_dirs/v344_m1'))
    parser.add_argument('--previous',default='v350')
    main(parser.parse_args())
