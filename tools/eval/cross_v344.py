"""The same one-epoch spatial fitting and causal time fitting on native FlashOcc M1."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from copy import copy
from functools import lru_cache
import json
import gc
import sys
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import camera, prevalence
from tools.eval import cross_v343 as experiment, stream_v278 as native, compare_v329 as original

driver,valid,study = experiment.driver,experiment.valid,experiment.study
trial,online,t,ref = experiment.trial,experiment.online,experiment.t,experiment.ref
require,digest = experiment.require,experiment.digest
ROOT = experiment.ROOT
TRAIN = ('direct','blind')
ARMS = ('initial',*TRAIN)


class M1(nn.Module):
    def __init__(self,body):
        super().__init__()
        self.body = body
        del self.body.projection
        require(sum(p.numel() for p in self.parameters())==44744312,'Not the native R50 M1')

    def forward(self,rgb,k,e):
        y,_ = self.body.encoder(camera.normalize(rgb),False)
        bev = t.space.lift(self.body,y,k,e)
        return self.body.spatial(bev.contiguous(memory_format=torch.channels_last))


class Baseline(trial.Study):
    modes = TRAIN

    def initialize(self,net,arm):
        m = M1(net.body)
        for key,p in m.named_parameters():
            p.requires_grad_(trial.parts.block(key)=='space')
        return m

    def loss(self,net,clip,arm,check):
        inputs = [v[:,0].cuda(non_blocking=True) for v in clip.inputs[:3]]
        with torch.autocast('cuda',dtype=torch.bfloat16):
            raw = net(*inputs)
        ids,y,w = [v.to(raw.device,non_blocking=True) for v in clip[2:5]]
        b = torch.arange(len(raw),device=raw.device)[:,None]
        z = raw.view(len(raw),-1,18)[b,ids].float()
        loss,error = prevalence.objective(z,y,w,'frame' if arm=='blind' else 'direct')
        return loss.new_zeros(()),loss,dict(residual=float(error))


def head(desc,k,s):
    path = original.location(k)
    info = json.loads(path.read_text())
    manifest = desc['manifest']
    require(info['source']==manifest['source'] and digest(path.with_name('counts.npz'))==info['counts'],
            'Different M1 source')
    if k>=0:
        require(info['train']==manifest['train'] and info['hold']==manifest['hold'] and info['clock']=='lidar',
                'M1 fit crosses logs')
        weights = info['training']['base'+str(s)]['config']
    else:
        require(info['arm']=='m1clock' and not info['smoke'],'Different time reference')
        weights = info['training'][str(s)]['temporal']['config']
    return t.kernel.prepare(t.fp.PathHead.restore('fixed_flux',weights).eval().cuda())


class Stream:
    def __init__(self,net,clock):
        self.body = online.packed.preconvert(net.to('cuda',memory_format=torch.channels_last).eval().body)
        self.clock = clock
        self.reset()

    def reset(self):
        self.last = None

    def sample(self,frame,ids=None,other=None,check=False):
        inputs = online.inputs(frame)
        k,e = (v.cuda(non_blocking=True) for v in inputs[:2])
        pose,cold = native.st.geometry(inputs)
        if cold:
            self.reset()
        elif self.last is None:
            raise ValueError('Missing camera frame')
        with torch.autocast('cuda',dtype=torch.float16):
            feature,_ = self.body.encoder(camera.normalize(frame.rgb.cuda()[None]),False)
        grid = native.ev.old.project(self.body,None,feature.float(),k,e,'native')
        with torch.autocast('cuda',dtype=torch.float16):
            raw = self.body.spatial(grid.contiguous(memory_format=torch.channels_last))[0]
        now = raw.float().softmax(-1).half().contiguous()
        pose = online.path(*inputs[2:],pose)
        previous,self.last = (now if cold else self.last),now
        predict = lambda cfg:t.kernel.predict((previous,now),pose,cfg,first=cold)
        if ids is not None:
            require(not cold and other is None,'Invalid training anchor')
            maps = study.valid.route.trajectory(pose,200,200,now.device)
            votes = ref.law.rows(now,previous,maps,None,None,ids)
            detail = None
            if check:
                k = torch.arange(5,device=ids.device)[:,None].expand_as(ids)
                y = ref.tip.law.decide(*ref.tip.law.scores(votes.view(-1,4,18),k.flatten(),self.clock))
                live = predict(self.clock).view(5,-1).gather(1,ids)
                errors = int((live!=y.reshape_as(ids)).sum())
                require(errors<=1,'M1 sparse target differs')
                detail = dict(sites=ids.numel(),errors=errors)
            return votes,detail
        if other is not None:
            return predict(self.clock),predict(other)


def files():
    modules = (native,native.ev,native.ev.old,native.st,t.space,t.kernel,original,experiment)
    return {**experiment.files(),**driver.sources((__file__,*(m.__file__ for m in modules)))}


def adapt(options,desc,train,code):
    subset = copy(train)
    subset.anchors = tuple(desc['anchors'])
    cfg = dict(seed=options.seed,replica=options.replica,lr=options.lr,decay=options.decay,
               batch=options.batch,source=digest(options.source),code=code,train=train.identity,
               manifest=desc['manifest'])
    stamp = options.store/'spec.json'
    if stamp.exists():
        require(options.resume and json.loads(stamp.read_text())==cfg,'Different starting data')
    else:
        stamp.write_text(json.dumps(cfg,indent=2)+'\n')
    rows = {}
    for arm in TRAIN:
        path = options.store/(arm+'.json')
        if options.resume and path.exists():
            row = json.loads(path.read_text())
        else:
            row = driver.train_one(Baseline(),arm,subset,options,code)
        require(row['parameters']==19820192 and row['code']==code and row['name']==arm
                and digest(path.with_suffix('.pt'))==row['file'],'Updated more than the spatial path')
        order = [i for step in row['steps'] for i in step['ids']]
        require(sorted(order)==list(subset.anchors),'Missed training anchors')
        rows[arm] = row
        gc.collect()
        torch.cuda.empty_cache()
    return rows


@torch.no_grad()
def build(options,k,rows,desc):
    streams = {}
    clock = head(desc,k,options.replica)
    for arm in ARMS:
        net = M1(camera.Camera(False).load_m1(options.source))
        if arm!='initial':
            state = torch.load(options.store/(arm+'.pt'),map_location='cpu',weights_only=True)
            require(driver.learn.content_hash(state)==rows[arm]['state'],'Changed M1 checkpoint')
            net.load_state_dict(state,strict=True)
        streams[arm] = Stream(net,clock)
    return streams

@torch.inference_mode()
def replay(streams,heads,data,selected,k,s):
    size = len(selected)
    local = [i for i,j in enumerate(selected) if j in data.anchors]
    scenes = [data.scenes[j] for j in selected]
    queues = {key+suffix:valid.Delayed(size,local,scenes) for key in streams for suffix in ('','_fit')}
    for stream in streams.values():
        stream.reset()
    for i,j in enumerate(selected):
        frame = data.current(j)
        values = {key:stream.sample(frame,other=heads[key]) for key,stream in streams.items()}
        gt,mask = data.read(j)
        for key,(old,new) in values.items():
            queues[key].score(i,old.cpu().numpy(),gt,mask)
            queues[key+'_fit'].score(i,new.cpu().numpy(),gt,mask)
    names = list(queues)
    cm = np.stack([queue.finish() for queue in queues.values()])
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))
    checks = {}
    path = ROOT/'v329'/('test' if k<0 else 'train')/'counts.npz'
    with np.load(path,allow_pickle=False) as f:
        for key,other in [('initial','m1_limited')]:
            expected = f['cm'][list(f['arms']).index(other),s][selected]
            got = cm[names.index(key)]
            np.testing.assert_array_equal(expected.sum(-1),got.sum(-1))
            minimum = int(np.abs(expected.astype('i8')-got).sum()//2)
            rate = float(minimum/expected.sum())
            require(rate<.003,'Initial model differs from matched log')
            checks[key] = dict(minimum=minimum,rate=rate)
    return names,cm,checks


def run(k,args,train,val,desc,code):
    folder = args.out/str(k)
    options = copy(args)
    options.store = args.store/str(k)
    options.bundle = options.store/'bundle'
    details = dict(replica=args.replica,seed=args.seed,fold=k,code=code,scope=desc,
                   train=train.identity,val=val.identity,batch=args.batch,lr=args.lr,decay=args.decay)
    if args.resume and (folder/'record.json').exists():
        row = json.loads((folder/'record.json').read_text())
        require(row['spec']==details and row['outputs']['counts.npz']==digest(folder/'counts.npz'),
                'Unmatched finished fold')
        return
    require(not folder.exists(),'Refusing to replace a previous result')
    start = perf_counter()
    rows = adapt(options,desc,train,code)
    print('spatial',k,round(perf_counter()-start,2),flush=True)
    streams = build(options,k,rows,desc)
    heads,fit = experiment.fit_all(streams,train,desc,args.replica)
    print('temporal',k,round(perf_counter()-start,2),flush=True)
    data = val if k<0 else train
    selected = desc['test']
    names,cm,controls = replay(streams,heads,data,selected,k,args.replica)
    require(files()==code,'Trial code changed')
    folder.mkdir(parents=True)
    tokens = np.asarray(data.tokens)[selected]
    np.savez_compressed(folder/'counts.npz',arms=names,cm=cm,indices=selected,tokens=tokens)
    report = dict(spec=details,updates=rows,fit=fit,reference=controls,seconds=perf_counter()-start,
                  outputs={'counts.npz':digest(folder/'counts.npz')},device=torch.cuda.get_device_name())
    (folder/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('completed',k,round(report['seconds'],2),flush=True)


def summarize(args,data,name,keys):
    counts = experiment.metadata(name)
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


def parser():
    p = ArgumentParser()
    for name in ('root','source','out','store'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,-1],choices=[0,1,2,3,-1])
    p.add_argument('--seed',type=int,default=327)
    p.add_argument('--replica',type=int,choices=(0,1),default=0)
    p.add_argument('--prepare',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.set_defaults(batch=4,lr=1.e-5,decay=1.e-4,workers=0,smoke=0)
    return p


def main(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,val = valid.sequence.splits(args.root,'v1.0-mini')
    metadata_by_fold = experiment.prepare(args,train,val)
    if args.prepare:
        return
    # Cache raw decoded pixels and evaluation labels, never predictions or
    # trainable features. Each call to the model still performs all six encodes.
    for source in (train,val):
        source.rgb = lru_cache(maxsize=len(source.tokens))(source.rgb)
        source.read = lru_cache(maxsize=len(source.tokens))(source.read)
    code = files()
    for k in args.folds:
        run(k,args,train,val,metadata_by_fold[k],code)
        gc.collect()
        torch.cuda.empty_cache()
    summarize(args,train,'train',[0,1,2,3])
    summarize(args,val,'test',[-1])


if __name__=='__main__':
    main(parser().parse_args())
