"""Fit conditional image evidence and redistribute class mass without a new network."""
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import gc
import json
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import native, camera, factorization, redistribution as law
from tools.eval import cross_v350 as parent

run,valid,driver = parent.run,parent.valid,parent.driver
require,digest,ROOT = parent.require,parent.digest,parent.ROOT
MODES = ('center','learn','transfer','moved')


def files():
    return {**parent.files(),**driver.sources((__file__,law.__file__))}


def reference(args,k,desc,selected,tokens,original):
    folder = ROOT/args.previous/str(k)
    path = folder/'record.json'
    row = json.loads(path.read_text())
    cfg = row['spec']
    require(cfg['scope']==desc and cfg['code']==parent.files() and cfg['sources']==original and
            cfg['replica']==args.replica and cfg['seed']==args.seed and cfg['fold']==k and
            row['outputs']['counts.npz']==digest(folder/'counts.npz'),'Not the paired reference')
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['indices'],selected)
        np.testing.assert_array_equal(f['tokens'],tokens)
        return {str(a):c for a,c in zip(f['arms'],f['cm'])},digest(path)


def visual(model,rgb,inputs,student,bonus,negative):
    k,e = (v.cuda(non_blocking=True) for v in inputs[:2])
    with torch.autocast('cuda',dtype=torch.float16):
        feature,layer = model.encoder(camera.normalize(rgb.cuda()[None]),False)
    grid,xyz,p = native.lift(model,feature.float(),k,e)
    code = native.image_code(student,layer.float(),xyz)
    shift,cue = native.write(xyz,p,code,bonus,True)
    wrong = None
    if negative:
        moved = native.image_code(student,layer.float(),xyz,True)
        wrong = native.write(xyz,p,moved,bonus,True)[1]
    with torch.autocast('cuda',dtype=torch.float16):
        raw = model.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
    return raw,shift,cue,wrong


@torch.inference_mode()
def fit(stream,train,desc,seed):
    stats = []
    role = stream.net.observation.role.double()
    include = desc['anchors']
    require(train.split=='train' and set(include)<=set(desc['manifest']['train']),'Invalid training subset')
    for j in include:
        frame = train.current(j)
        raw,_,cue,_ = visual(stream.model,frame.rgb,parent.online.inputs(frame),
                             stream.student,stream.bonus,False)
        keys = np.random.SeedSequence([337,seed,0,j])
        points = factorization.sites(*train.read(j),keys)
        ids,y,w = (val.cuda(non_blocking=True) for val in points[:3])
        prob = raw.reshape(-1,18)[ids].double().softmax(1)[:,:17]
        q = cue[camera.compact(ids),:17].double()
        stats.append(law.moments(prob,q,y,w.double(),role))
    coeff,detail = law.solve(stats)
    require(coeff.isfinite().all(),'Invalid conditional likelihood update')
    print('semantic fit',len(include),detail['coefficient'],flush=True)
    return coeff.float(),detail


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
        raw,old,signal,negative = visual(model,rgb,inputs,student,bonus,True)
        parent_mass = law.parent_mass(raw)
        actual,moved = (q[:,:17].float() for q in (signal,negative))
        visible = actual.sum(1)>0.
        local = law.score(actual,self.role,self.coeff)
        wrong = law.score(moved,self.role,self.coeff)
        center,x = law.reallocate(parent_mass,old,visible)
        shifted,y = law.reallocate(parent_mass,local,visible)
        broken,z = law.reallocate(parent_mass,wrong,moved.sum(1)>0.)
        self.value = raw,dict(center=(center.contiguous(),signal),learn=(local.contiguous(),signal),
                             transfer=(shifted.contiguous(),signal),moved=(broken.contiguous(),negative))
        before = torch.stack([x.max(),y.max(),z.max()])
        after = torch.zeros_like(before)
        if self.frames==1 or self.frames%50==0:
            total = parent_mass.sum(0)
            for j,delta in enumerate((center,shifted,broken)):
                dense = delta.view(100,100,8,17)[:,None,:,None,:,None,:]
                updated = raw.float().clone().view(100,2,100,2,8,2,18)
                updated[...,:17] += dense
                change = law.parent_mass(updated.reshape_as(raw)).sum(0)-total
                after[j] = (change.abs()/total.clamp_min(1.e-20)).max()
        self.checks.append(torch.stack((before,after)))
        return self.value

    def inspect(self):
        values = torch.stack(self.checks).amax(0)
        require(values.isfinite().all() and values[0].max()<1.e-4,'Class budgets not preserved')
        return dict(frames=self.frames,before=values[0].tolist(),after=values[1].tolist())


@torch.no_grad()
def build(args,k,state,desc,train):
    shared = Shared()
    net = parent.attach(args,k,state)
    streams = {mode:parent.Stream(net,mode,shared) for mode in MODES}
    shared.role = net.observation.role
    shared.coeff,stats = fit(streams['transfer'],train,desc,args.seed)
    return streams,shared,stats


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
    streams,shared,coeff = build(args,k,state,desc,train)
    heads,fit = run.fit_all(streams,train,desc,args.replica)
    print('readout',k,round(perf_counter()-start,2),flush=True)
    names,cm = parent.replay(streams,heads,data,selected,refs)
    audit = shared.inspect()
    require(audit['frames']==len(desc['manifest']['train'])+len(selected) and files()==code,
            'Expected a single shared visual forward per observation')
    folder.mkdir(parents=True)
    np.savez_compressed(folder/'counts.npz',arms=names,cm=cm,indices=selected,tokens=tokens)
    row = dict(spec=cfg,coefficients=coeff,fit=fit,audit=audit,device=torch.cuda.get_device_name(),seconds=perf_counter()-start,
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
