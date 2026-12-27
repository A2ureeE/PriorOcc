"""Fit and export the native PriorOcc v35 stream directly from a spatial checkpoint.

Requires raw data, the M1 source and the small packaged image/motion
initialization. Historical fold outputs and scored predictions are unused.
Use a local scratch filesystem for a file-backed temporal training bank.
"""
from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import gc
import json
import math
import shutil
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from projects.priorocc31 import deploy, native, sequence
from tools import train_priorocc34 as train, export_priorocc34 as export
from tools.eval import compare_v332 as time_fit, compare_v347 as score

require,digest = train.require,train.digest
t,fit = time_fit.t,time_fit.fit


class Reader(deploy.Runtime):
    """Sample the same four causal probability sources as the deployed stream."""
    sample = time_fit.Routes.sample


def source_files():
    return time_fit.sources((__file__,deploy.__file__,native.__file__,score.__file__,export.__file__,
                             deploy.stream.__file__,deploy.stream.packed.__file__,sequence.__file__,
                             native.kernels.__file__,native.kernels.ev.__file__,t.train.__file__,t.fp.__file__))


def check_partition(train_scenes,val_scenes,source_scenes):
    train_names,val_names = set(train_scenes),set(val_scenes)
    require(train_names and val_names and not train_names & val_names and
            source_scenes and set(source_scenes)<=train_names,'Pretraining or split crosses validation')


def spatial(args,data,val):
    row = train.learn.read(args.spatial)
    cfg,state = row['config'],row['body']
    study = train.method(SimpleNamespace(model='m1'))
    require(cfg['format']=='priorocc34-spatial-1' and cfg['model']=='m1' and cfg['policy']=='blind'
            and cfg['version']==args.version and cfg['train']==data.identity and cfg['val']==val.identity
            and cfg['source']==digest(args.source) and cfg['code']==train.code(study),
            'Use the matching native spatial checkpoint')
    step = state['step']
    seed = cfg['replica']
    require(0<step and state['next_batch']==train.learn.next_batch(data,step,cfg),
            'Bad checkpoint position')
    check_partition(data.scenes,val.scenes,sequence.source.raw.sdk_partitions('v1.0-mini').train)
    net = train.model.Network(False).load_bundle(args.source,args.bundle,seed)
    del net.body.projection.channel
    saved = state['parameters']
    base = net.state_dict()
    expected = {k for k in base if k.startswith('body.') and not k.startswith('body.projection.')}
    require(saved.keys()==expected,'Expected native M1 state')
    learned = {k for k,_ in net.named_parameters() if k in expected and train.prior.parts.block(k)=='space'}
    changed = {k for k,v in saved.items() if not torch.equal(v,base[k])}
    optimizer = state['optimizer']['state']
    require(changed and changed<=learned and len(optimizer)==len(learned) and
            all(int(q['step'])==step and q['exp_avg'].isfinite().all() and q['exp_avg_sq'].isfinite().all()
                for q in optimizer.values()),'Unexpected encoder or optimizer state')
    base.update(saved)
    source = dict(model=cfg['source'],replica=seed,step=step,checkpoint=digest(args.spatial),
                  state=row['hash'],spatial=train.learn.content_hash(saved),time='batch_refit',
                  bundle=digest(args.bundle/'record.json'),weights=digest(args.bundle/f'model{seed}.npz'))
    return deploy.restore('native',base),source,dict(config=cfg,changed=sorted(changed))


def bank_bytes(n):
    if n<1:
        raise ValueError('No complete windows')
    return n*5*fit.COUNT*(4*18*2+8)


def mapped(folder,n):
    needed = bank_bytes(n)
    require(shutil.disk_usage(folder).free>=needed,'Insufficient scratch storage for temporal rows')
    def allocate(name,shape,dtype):
        path = folder/name
        require(not path.exists(),'Use an empty scratch directory')
        return torch.from_file(str(path),shared=True,size=math.prod(shape),dtype=dtype).view(*shape)
    shape = (n,5,fit.COUNT)
    return allocate('votes',(*shape,4,18),torch.float16),allocate('targets',shape,torch.long)


@torch.no_grad()
def collect(reader,data,seed,votes,labels):
    require(data.split=='train' and len(data.anchors)==len(votes)==len(labels),'Training split only')
    anchors = set(data.anchors)
    @lru_cache(maxsize=5)
    def label(j):
        return tuple(torch.from_numpy(x) for x in data.read(j))
    n = 0
    checks = []
    counts = torch.zeros(18,dtype=torch.long)
    for j in range(len(data.tokens)):
        frame = data.current(j)
        if j in anchors:
            require(data.anchors[n]==j and j>=2 and j+4<len(data.tokens) and
                    len(set(data.scenes[j-2:j+5]))==1,'Broken temporal window')
            ids,y = t.draws(*zip(*(label(i) for i in range(j,j+5))),j,seed)
            ids = ids[:,:fit.COUNT].contiguous().cuda()
            observed,check = reader.sample(frame,ids,check=n%50==0)
            labels[n].copy_(y[:,:fit.COUNT])
            counts += labels[n].reshape(-1).bincount(minlength=18)
            votes[n].copy_(observed)
            if check is not None:
                checks.append(dict(frame=j,**check))
            n += 1
        else:
            reader.sample(frame)
        if j%200==0:
            print('collected',j,n,flush=True)
    require(n==len(anchors) and int(counts.sum())==labels.numel(),'Incomplete calibration')
    return dict(windows=n,frames=len(data.tokens),counts=counts.tolist(),checks=checks)


def optimize(votes,labels,seed):
    """v31.6 batch overlap with a bounded GPU working set and the same batch order."""
    require(votes.shape==(*labels.shape,4,18) and labels.ndim==3 and labels.shape[1]==5,
            'Unexpected shape of recorded time inputs')
    head = t.fp.PathHead('flux')
    head.occupancy = t.fp.PathHead('dual')
    head.cuda()
    objective = fit.law.Overlap(len(labels),'batch')
    params = list(head.parameters())
    opt = torch.optim.AdamW(params,lr=.025,weight_decay=1.e-4,fused=True)
    batches = [t.train.batches(list(range(len(votes))),seed,i) for i in range(fit.EPOCHS)]
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=sum(map(len,batches)))
    losses = []
    for epoch in batches:
        require(sorted(j for batch in epoch for j in batch)==list(range(len(votes))),
                'Missing or repeated temporal clip')
        values = []
        for batch in epoch:
            ids = torch.tensor(batch,dtype=torch.long)
            x = votes.index_select(0,ids).cuda()
            y = labels.index_select(0,ids).cuda()
            loss = objective(fit.law.decisions(head,x),y,ids.cuda())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step()
            schedule.step()
            values.append(torch.stack((loss.detach(),norm)))
        value,norm = torch.stack(values).mean(0).tolist()
        losses.append(dict(loss=value,norm=norm))
    size = sum(p.numel() for p in params if p.requires_grad)
    require(size==156 and losses[0]['norm']>0. and all(p.isfinite().all() for p in params),
            'Temporal fit failed')
    return dict(losses=losses,weights={k:p.detach().tolist() for k,p in head.named_parameters()},size=size)


def calibrate(net,data,seed,folder):
    votes,labels = mapped(folder,len(data.anchors))
    reader = Reader(deepcopy(net),'native','base')
    info = collect(reader,data,seed,votes,labels)
    del reader
    gc.collect()
    torch.cuda.empty_cache()
    fitted = optimize(votes,labels,seed)
    export.select(net,fitted['weights'])
    return dict(data=info,fit=fitted,scratch_bytes=bank_bytes(len(data.anchors)))


def main(args):
    require(not args.report.exists() and args.out.suffix=='.pt' and not args.out.exists() and
            not args.out.with_suffix('.json').exists(),'Use new report and export paths')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    start = perf_counter()
    code = source_files()
    data,val = sequence.splits(args.root,args.version)
    net,source,details = spatial(args,data,val)
    seed = source['replica']
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory(dir=args.scratch,prefix='priorocc35-') as tmp:
        fit_info = calibrate(net,data,seed,Path(tmp))
    peak = torch.cuda.max_memory_allocated()/2**20
    elapsed = perf_counter()-start
    info = export.save(args.out,net,'native',source)
    del net
    torch.cuda.empty_cache()
    reader = deploy.load(args.out,info['sha256'],mode='base')
    counts = score.evaluate(dict(native=reader),val)
    require(code==source_files(),'Code changed during training')
    out = args.report
    out.mkdir(parents=True)
    score.score.csv(out,counts,['native'],np.asarray(val.scenes))
    np.savez_compressed(out/'counts.npz',arms=['native'],cm=counts,tokens=val.tokens,
                        scenes=val.scenes,anchors=np.isin(np.arange(len(val.tokens)),val.anchors))
    result = dict(code=code,spatial=details,temporal=fit_info,export=info,device=torch.cuda.get_device_name(),
                  calibration_seconds=elapsed,seconds=perf_counter()-start,peak_mib=peak,
                  outputs={p.name:digest(p) for p in out.iterdir()})
    (out/'record.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    for key in ('root','source','spatial','out','report'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--version',required=True,choices=('v1.0-mini','v1.0-trainval'))
    p.add_argument('--bundle',type=Path,default=train.learn.DEFAULT)
    p.add_argument('--scratch',type=Path,help='Existing local directory for temporary temporal training rows')
    main(p.parse_args())
