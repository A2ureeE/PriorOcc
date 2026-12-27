"""Measure the individual effects of visual history, registration and moving objects."""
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
MODES = ('current','recent','memory','path')


def files():
    modules = (branch,packed.live,packed.state,packed.engine.sparse,packed.route,run.t.kernel)
    return {**branch.files(),**run.driver.sources((__file__,*(m.__file__ for m in modules)))}


class Shared:
    def __init__(self):
        self.last = None
        self.frames = 0
        self.moves = 0

    def compute(self,rgb,inputs,model,student,bonus):
        if self.last is rgb:
            return self.value
        self.last = rgb
        self.frames += 1
        raw,shift,cue,_ = branch.visual(model,rgb,inputs,student,bonus,False)
        now,packet = packed.fast.observe(raw,shift)
        self.value = now,packet,cue
        return self.value

    def inspect(self):
        return dict(frames=self.frames,tracked=self.moves)


class Route(run.Routes):
    def __init__(self,net,mode,shared):
        self.mode,self.shared = mode,shared
        super().__init__(net)

    def sample(self,frame,ids=None,other=None,check=False):
        inputs = online.inputs(frame)
        pose,cold = packed.live.reference.st.geometry(inputs)
        pose = online.path(*inputs[2:],pose)
        single = self.mode=='current'
        if cold:
            self.reset()
        elif self.previous is None and not single:
            raise ValueError('Missing scene start')
        now,packet,cue = self.shared.compute(frame.rgb,inputs,self.model,self.student,self.bonus)
        previous = now if cold or single else self.previous
        links,maps = None,None
        if self.mode=='path':
            self.host[self.slot].copy_(packet,non_blocking=True)
            self.ready.record()
            links,maps = self.trajectories(inputs,pose)
        if maps is None:
            maps = packed.route.trajectory(pose,200,200,now.device)
        first,second = None,None
        if links is not None:
            self.shared.moves += 1
            first = packed.engine.sparse.transfer(now,links[0])
            second = packed.engine.sparse.transfer(previous,links[1],True)
            predict = lambda head:packed.route.predict(previous,now,maps,head,first,second)
        else:
            predict = lambda head:run.t.kernel.predict((previous,now),pose,head,first=cold or single)
        if self.mode=='memory' and not cold:
            self.previous = packed.state.update(now,previous,cue,maps[0,1],None)
        elif not single:
            self.previous = now
        if ids is not None:
            require(not cold and other is None,'Incomplete training window')
            votes = run.ref.law.rows(now,previous,maps,first,second,ids,cold=single)
            changed = None
            if check:
                k = torch.arange(5,device=ids.device)[:,None].expand_as(ids)
                y = run.ref.tip.law.decide(*run.ref.tip.law.scores(votes.view(-1,4,18),k.flatten(),self.clock))
                diff = int((y.reshape_as(ids)!=predict(self.clock).view(5,-1).gather(1,ids)).sum())
                require(diff<=1,'Temporal ablation changed the sparse readout')
                if single:
                    require(self.previous is None and not votes[:,:,[1,3]].count_nonzero(),
                            'A past image leaked into the current-only control')
                changed = dict(sites=ids.numel(),errors=diff)
            return votes,changed
        if other is not None:
            return predict(self.clock),predict(other)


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
