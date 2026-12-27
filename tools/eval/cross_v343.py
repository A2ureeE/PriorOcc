"""One-pass spatial adaptation with causal replay on entirely held-out sensor logs."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from copy import copy
import gc
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fold_v343 as folds, train_v340 as trial, compare_v332 as study
from projects.priorocc31 import stream as online

valid,driver,model,ref,t = study.validate,study.driver,study.model,study.ref,study.t
require,digest = study.require,study.digest
ROOT = Path('experiment_reports')
TRAIN = ('direct','frame','blind')
ARMS = ('initial',*TRAIN,'initial_raw','blind_raw')


def files():
    return study.sources((*trial.Study.files,__file__,folds.__file__,folds.upstream.__file__,
                          online.__file__,online.ego.__file__,online.twist.__file__))


def metadata(name):
    record = ROOT/'v329'/name/'record.json'
    file = record.with_name('counts.npz')
    require(digest(file)==json.loads(record.read_text())['outputs']['counts'],'Reference changed')
    with np.load(file,allow_pickle=False) as f:
        return {k:f[k] for k in ('tokens','scenes','anchors','folds')}


def prepare(args,train,val):
    report = {}
    for name,data in [('train',train),('test',val)]:
        source = metadata(name)
        np.testing.assert_array_equal(source['tokens'],data.tokens)
        np.testing.assert_array_equal(source['scenes'],data.scenes)
        np.testing.assert_array_equal(np.flatnonzero(source['anchors']),data.anchors)
        if name=='train':
            groups = source['folds']
    sha = digest(args.source)
    for k in (-1,0,1,2,3):
        a,b = folds.indices(groups,k,train.scenes,train.anchors) if k>=0 else (list(range(242)),[])
        out = args.store/str(k)/'bundle'
        manifest,stats = folds.package(sha,k,a,b,out)
        anchors = [j for j in a if j in train.anchors]
        require(stats['anchors']==anchors,'Training order changed')
        raw = ROOT/'v312_fit/raw'/str(k)/'record.json'
        no_image = json.loads(raw.read_text())
        require(no_image['train']==a and no_image['hold']==b and no_image['fold']==k and
                no_image['source']==sha and no_image['stats']['anchors']==anchors,'Other raw calibration')
        report[k] = dict(manifest=manifest,labels=stats['counts'][args.replica],anchors=anchors,
                         raw=digest(raw),test=b if k>=0 else list(range(len(val.tokens))))
        if k<0:
            for s in (0,1):
                name = f'model{s}.npz'
                with np.load(driver.learn.DEFAULT/name,allow_pickle=False) as old,np.load(out/name,allow_pickle=False) as new:
                    require(set(old.files)==set(new.files),'Package format changed')
                    for key in old.files:
                        np.testing.assert_array_equal(old[key],new[key])
        print('prepared',k,len(a),len(anchors),len(report[k]['test']),flush=True)
    return report


def variant(arm):
    return trial.Study()


def adapt(options,description,train,code):
    cfg = dict(seed=options.seed,replica=options.replica,lr=options.lr,decay=options.decay,
               batch=options.batch,source=digest(options.source),code=code,train=train.identity,
               manifest=description['manifest'])
    stamp = options.store/'spec.json'
    if stamp.exists():
        require(options.resume and json.loads(stamp.read_text())==cfg,'Settings differ from existing work')
    else:
        stamp.write_text(json.dumps(cfg,indent=2)+'\n')
    rows = {}
    subset = copy(train)
    subset.anchors = tuple(description['anchors'])
    for arm in TRAIN:
        path = options.store/(arm+'.json')
        if options.resume and path.exists():
            row = json.loads(path.read_text())
        else:
            row = driver.train_one(variant(arm),arm,subset,options,code)
        require(row['name']==arm and row['code']==code and digest(path.with_suffix('.pt'))==row['file'],
                'Changed spatial trial')
        order = [j for item in row['steps'] for j in item['ids']]
        require(order==[j for batch in valid.sequence.order(len(subset.anchors),options.batch,1,options.seed)
                        for _,i in batch for j in [subset.anchors[i]]],'Incorrect training anchors')
        rows[arm] = row
        gc.collect()
        torch.cuda.empty_cache()
    return rows


class Routes(study.Routes):
    def observe_camera(self,rgb,inputs,seed):
        now,original,cold,cue = super().observe_camera(rgb,inputs,seed)
        return now,online.path(*inputs[2:],original),cold,cue


@torch.no_grad()
def build(options,k,rows,desc):
    streams = {}
    for arm in ARMS:
        mode = arm.split('_')[0]
        if mode=='initial':
            net = driver.initial(options)
        else:
            state = torch.load(options.store/(mode+'.pt'),map_location='cpu',weights_only=True)
            require(driver.learn.content_hash(state)==rows[mode]['state'],'Parameter content mismatch')
            net = model.Network(False)
            net.load_state_dict(state,strict=True)
        if arm.endswith('_raw'):
            path = ROOT/'v312_fit/raw'/str(k)/'record.json'
            require(digest(path)==desc['raw'],'Changed no-prior time head')
            item = json.loads(path.read_text())['fit'][options.replica]
            net.observation.weight.zero_()
            for key,p in net.clock.named_parameters():
                p.copy_(torch.tensor(item['weights'][key]))
        streams[arm] = Routes(net)
    return streams


@torch.no_grad()
def collect(streams,data,desc,seed):
    frames = desc['manifest']['train']
    anchors = desc['anchors']
    shape = (len(anchors),5,ref.COUNT)
    bank = {arm:torch.empty(*shape,4,18,dtype=torch.float16) for arm in streams}
    labels = torch.empty(shape,dtype=torch.long)
    checks = []
    done = []
    for j in frames:
        f = data.current(j)
        selected = j in anchors
        n = len(done)
        if selected:
            require(all(i in frames for i in range(j-2,j+5)),'Readout target crosses folds')
            done.append(j)
            pairs = [tuple(torch.from_numpy(v) for v in data.read(i)) for i in range(j,j+5)]
            ids,y = t.draws(*zip(*pairs),j,seed)
            labels[n].copy_(y[:,:ref.COUNT])
            ids = ids[:,:ref.COUNT].contiguous().cuda()
        else:
            ids = None
        for key,stream in streams.items():
            output = stream.sample(f,ids,check=selected and n%50==0)
            if selected:
                votes,check = output
                bank[key][n].copy_(votes)
                if check is not None:
                    checks.append(dict(arm=key,frame=j,**check))
    require(done==anchors and labels.reshape(-1).bincount(minlength=18).tolist()==desc['labels'],
            'Changed readout targets')
    return bank,labels,checks


def fit_all(streams,train,desc,seed):
    bank,labels,checks = collect(streams,train,desc,seed)
    heads,details = {},{}
    for key in streams:
        item = study.fit.fit_arm('batch_refit',dict(refit=bank.pop(key),labels=labels),seed,False)
        require(item['size']==156 and len(item['losses'])==6,'Temporal budget changed')
        heads[key] = t.kernel.prepare(ref.restore('raw',item))
        details[key] = item
    gc.collect()
    torch.cuda.empty_cache()
    return heads,dict(checks=checks,models=details)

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
        for key,other in [('initial','refit_limited'),('initial_raw','raw_limited')]:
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
    heads,fit = fit_all(streams,train,desc,args.replica)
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
    counts = metadata(name)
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
    metadata_by_fold = prepare(args,train,val)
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
