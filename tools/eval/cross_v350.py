"""Native M1 visual lift, early semantic coupling and causal motion, matched by log.

The experimental variants share the exact same image, BEV and raw spatial
calculation per observation. Each has its own past state and readout fitting.
No tensor from another time or feedback from scoring is cached.
"""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import gc
import json
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import native, camera
from tools.eval import cross_v343 as run, cross_v344 as control, audit_v345 as matched

valid,driver,online,packed = run.valid,run.driver,run.online,run.online.packed
require,digest,ROOT = run.require,run.digest,run.ROOT
MODES = ('prior','off','independent','shift')


def files():
    modules = (native,native.kernels,native.old,native.kernels.ev,native.old.space,matched)
    return {**control.files(),**driver.sources((__file__,*(mod.__file__ for mod in modules)))}


def archived(args,k,description):
    sources,rows,counts = {},[],{}
    for key,tag in [('main',args.prior),('m1',args.control)]:
        folder = ROOT/tag/str(k)
        record = folder/'record.json'
        path = folder/'counts.npz'
        row = json.loads(record.read_text())
        cfg = row['spec']
        require(row['outputs']['counts.npz']==digest(path) and cfg['scope']==description and
                cfg['fold']==k and cfg['replica']==args.replica and cfg['seed']==args.seed and
                cfg['code']==(run.files() if key=='main' else control.files()),'Other source experiment')
        rows.append(row)
        sources[key] = dict(record=digest(record),counts=digest(path),folder=str(folder))
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(description['test'],f['indices'])
            for suffix in ('','_fit'):
                counts[key+suffix] = f['cm'][list(f['arms']).index('blind'+suffix)]
    matched.equal_protocol(*rows)
    rec = rows[1]['updates']['blind']
    path = args.native_store/str(k)/'blind.pt'
    require(digest(path)==rec['file'],'Unexpected native weight file')
    state = torch.load(path,map_location='cpu',weights_only=True)
    require(driver.learn.content_hash(state)==rec['state'],'Native spatial state changed')
    sources['state'] = rec['state']
    return state,counts,sources


@torch.no_grad()
def attach(args,k,state):
    net = run.model.Network(False).load_bundle(args.source,args.store/str(k)/'bundle',args.replica)
    base = net.state_dict()
    expected = [key for key in base if key.startswith('body.') and not key.startswith('body.projection.')]
    require(set(expected)==set(state),'Native model shape differs')
    for name,value in state.items():
        if run.trial.parts.block(name)!='space' and not torch.equal(base[name],value):
            raise ValueError('Native checkpoint also modified the encoder')
    base.update(state)
    net.load_state_dict(base,strict=True)
    return net.eval()


class Shared:
    def __init__(self):
        self.last = None
        self.checks = []
        self.frames = 0

    def compute(self,rgb,inputs,model,student,bonus):
        if self.last is rgb:
            return self.value
        self.last = rgb
        self.frames += 1
        k,e = (v.cuda(non_blocking=True) for v in inputs[:2])
        with torch.autocast('cuda',dtype=torch.float16):
            feature,layer = model.encoder(camera.normalize(rgb.cuda()[None]),False)
        grid,xyz,p = native.lift(model,feature.float(),k,e)
        layer = layer.float()
        code = native.image_code(student,layer,xyz)
        keep = inputs[3][0]==0. and inputs[3][1]>0.
        raw = xyz.permute(0,2,3,1,4).reshape(-1,88,3)
        flat,diagnostic = native.marginal_code(p,raw,code)
        self.checks.append(diagnostic)
        moved = native.image_code(student,layer,xyz,True)
        cues = {tag:native.write(xyz,p,q,bonus,keep)
                for tag,q in [('prior',code),('independent',flat),('shift',moved)]}
        shift,cue = cues['prior']
        cues['off'] = torch.zeros_like(shift),torch.zeros_like(cue) if keep else None
        with torch.autocast('cuda',dtype=torch.float16):
            logits = model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        self.value = logits,cues
        return self.value

    def inspect(self):
        a,b,m,s = torch.stack(self.checks).double().cpu().numpy().T
        require(max(a.max(),b.max())<2.e-6 and 0.<m.sum()<s.sum(),'Invalid marginal control')
        return dict(frames=self.frames,classes=float(a.max()),depth=float(b.max()),
                    mass=float(s.sum()),moved=float(m.sum()/s.sum()))


class Stream(run.Routes):
    def __init__(self,net,mode,shared):
        self.mode,self.shared = mode,shared
        super().__init__(net)

    def observe_camera(self,rgb,inputs,seed):
        pose,cold = packed.live.reference.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.previous is None:
            raise ValueError('Missing frame')
        logits,cues = self.shared.compute(rgb,inputs,self.model,self.student,self.bonus)
        shift,cue = cues[self.mode]
        now,packet = packed.fast.observe(logits,shift)
        self.host[self.slot].copy_(packet,non_blocking=True)
        self.ready.record()
        return now,online.path(*inputs[2:],pose),cold,cue


@torch.no_grad()
def build(args,k,state,desc):
    shared = Shared()
    net = attach(args,k,state)
    streams = {mode:Stream(net,mode,shared) for mode in MODES}
    path = ROOT/'v312_fit/raw'/str(k)/'record.json'
    require(digest(path)==desc['raw'],'Mismatched no-image readout')
    cfg = json.loads(path.read_text())['fit'][args.replica]
    streams['off'].clock = run.t.kernel.prepare(run.ref.restore('raw',cfg))
    return streams,shared


@torch.inference_mode()
def replay(streams,heads,data,indices,reference):
    anchors = [i for i,j in enumerate(indices) if j in data.anchors]
    scenes = [data.scenes[j] for j in indices]
    pending = {key+suffix:valid.Delayed(len(indices),anchors,scenes)
               for key in streams for suffix in ('','_fit')}
    for h in streams.values():
        h.reset()
    for i,j in enumerate(indices):
        frame = data.current(j)
        preds = {m:h.sample(frame,other=heads[m]) for m,h in streams.items()}
        truth,visible = data.read(j)
        for label,(old,new) in preds.items():
            pending[label].score(i,old.cpu().numpy(),truth,visible)
            pending[label+'_fit'].score(i,new.cpu().numpy(),truth,visible)
    cm = {**reference,**{name:q.finish() for name,q in pending.items()}}
    counts = np.stack(list(cm.values()))
    np.testing.assert_array_equal(counts.sum(-1),np.broadcast_to(counts[0].sum(-1),counts.shape[:-1]))
    return list(cm),counts


def trial(args,k,train,val,desc,code):
    folder = args.out/str(k)
    state,refs,sources = archived(args,k,desc)
    data = train if k>=0 else val
    selected = desc['test']
    tokens = np.asarray(data.tokens)[selected]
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
    streams,shared = build(args,k,state,desc)
    heads,fit = run.fit_all(streams,train,desc,args.replica)
    print('readout',k,round(perf_counter()-start,2),flush=True)
    names,cm = replay(streams,heads,data,selected,refs)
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
            state,_,_ = archived(args,k,metadata[k])
            attach(args,k,state)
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
    main(parser.parse_args())
