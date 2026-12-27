"""Streaming validation of bounded PriorOcc spatial fit checkpoints on raw input."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools import train_priorocc34 as train
from projects.priorocc31 import stream
from tools.eval import validate_v327 as score

require,digest = train.require,train.digest


def load(path,staged,source,bundle,train_data,data,version):
    state = train.learn.read(path)
    cfg = state['config']
    require(cfg['format']=='priorocc34-spatial-1' and cfg['version']==version and
            cfg['model']=='prior' and cfg['source']==digest(source) and cfg['train']==train_data.identity
            and cfg['val']==data.identity and cfg['prior']['bundle']==digest(bundle/'record.json') and
            cfg['prior']['weights']==digest(bundle/f"model{cfg['replica']}.npz") and
            cfg['code']==train.code(train.prior.Study()),'Incompatible spatial checkpoint')
    net = train.model.Network(False)
    values = state['body']['parameters']
    net.load_state_dict(values,strict=True)
    fixed = staged.state_dict()
    updated = {k for k,p in staged.named_parameters() if train.prior.parts.block(k)=='space'}
    changed = [k for k in values if not torch.equal(fixed[k],values[k])]
    require(set(changed)<=updated and len(changed)>0 and all(p.isfinite().all() for p in values.values()),
            'Unexpected parameter change')
    step = state['body']['step']
    opt = state['body']['optimizer']['state']
    require(len(opt)==len(updated) and all(int(p['step'])==step and
            p['exp_avg'].isfinite().all() and p['exp_avg_sq'].isfinite().all()
            for p in opt.values()),'Missing Adam history or invalid step')
    require(state['body']['next_batch']==train.learn.next_batch(train_data,step,cfg),
            'Invalid training position')
    return net,dict(step=step,sha=digest(path),state=state['hash'],changed=changed,config=cfg)


class Stream(score.Predictor):
    def observe_camera(self,rgb,inputs,seed):
        now,original,cold,cue = super().observe_camera(rgb,inputs,seed)
        return now,stream.path(*inputs[2:],original),cold,cue


def summarize_runs(dirs,cfg,ds):
    steps = []
    files = {}
    prev = None
    for directory in dirs:
        src = directory/'report.json'
        log = directory/'training.jsonl'
        row = json.loads(src.read_text())
        require(row['config']==cfg and digest(log)==row['log'] and row['start']==len(steps),
                'Training log is disconnected')
        if prev is not None:
            require(row['resume']['state']==prev['state'] and row['resume']['next_batch']==prev['next_batch'],
                    'Reloaded another optimizer or next batch')
        prev = row['checkpoints'][-1]
        steps.extend(json.loads(r) for r in log.read_text().splitlines())
        require(row['end']==len(steps),'Incomplete segment')
        files[directory.name] = dict(report=row,sha=digest(src))
    order = iter(train.sequence.order(len(ds.anchors),cfg['batch'],cfg['epochs'],cfg['seed']))
    for i,r in enumerate(steps,1):
        expected = [[int(e),ds.anchors[j]] for e,j in next(order)]
        require(r['step']==i and r['order']==expected,'Duplicated or skipped training example')
    return files,steps


@torch.inference_mode()
def evaluate(streams,data):
    require(data.split=='val','Need a validation split')
    n = len(data.tokens)
    queue = {key:score.Delayed(n,data.anchors,data.scenes) for key in streams}
    for j in range(n):
        obs = data.current(j)
        inputs = stream.inputs(obs)
        values = {k:v.step(obs.rgb,inputs).cpu().numpy() for k,v in streams.items()}
        labels,mask = data.read(j)
        for key,pred in values.items():
            queue[key].score(j,pred,labels,mask)
        if not j%100:
            print('validated',j,n,flush=True)
    cm = np.stack([q.finish() for q in queue.values()])
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))
    return cm


def main(args):
    require(not args.out.exists(),'New evaluation directory only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    start = perf_counter()
    trainset,val = train.sequence.splits(args.root,args.version)
    meta = train.learn.read(args.checkpoints[0])['config']
    base = train.model.Network(False).load_bundle(args.source,args.bundle,meta['replica'])
    reports,steps = summarize_runs(args.runs,meta,trainset)
    nets,details = dict(initial=base),{}
    for path in args.checkpoints:
        net,row = load(path,base,args.source,args.bundle,trainset,val,args.version)
        key = 'update'+str(row['step'])
        require(key not in nets and row.pop('config')==meta,'Mismatched checkpoints')
        if reports:
            require(any(c['sha256']==row['sha'] for q in reports.values()
                        for c in q['report']['checkpoints']),'Checkpoint missing from logs')
        nets[key],details[key] = net,row
        print('weights',key,len(row['changed']),flush=True)
    with torch.no_grad():
        streams = {key:Stream(net) for key,net in nets.items()}
    cm = evaluate(streams,val)
    reference = None
    if args.version=='v1.0-mini':
        path = Path('experiment_reports/v329/test/counts.npz')
        require(digest(path)==json.loads(path.with_name('record.json').read_text())['outputs']['counts'],
                'Changed control scores')
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['tokens'],val.tokens)
            old = f['cm'][list(f['arms']).index('refit_limited'),meta['replica']]
            np.testing.assert_array_equal(old.sum(-1),cm[0].sum(-1))
            rate = float(np.abs(old.astype('i8')-cm[0]).sum()*.5/old.sum())
            require(rate<.003,'Incorrect initialization')
            reference = dict(source=digest(path),difference=rate)
    args.out.mkdir(parents=True)
    scenes = np.array(val.scenes)
    anchors = np.zeros(len(scenes),dtype=bool)
    anchors[list(val.anchors)] = True
    np.savez_compressed(args.out/'counts.npz',cm=cm,arms=list(nets),scenes=scenes,tokens=val.tokens,anchors=anchors)
    score.csv(args.out,cm,list(nets),scenes)
    if steps:
        with (args.out/'training.jsonl').open('x') as f:
            for row in steps:
                f.write(json.dumps(row,allow_nan=False)+'\n')
    digest_paths = {p.name:digest(p) for p in args.out.iterdir()}
    files = (__file__,stream.__file__,stream.ego.__file__,stream.twist.__file__)
    report = dict(config=meta,runs=reports,updates=details,reference=reference,seconds=perf_counter()-start,
                  evaluation=train.driver.sources(files),outputs=digest_paths,device=torch.cuda.get_device_name())
    (args.out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    for key in ('root','source','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--bundle',type=Path,default=train.learn.DEFAULT)
    parser.add_argument('--version',required=True,choices=['v1.0-mini','v1.0-trainval'])
    parser.add_argument('--checkpoints',type=Path,nargs='+',required=True)
    parser.add_argument('--runs',type=Path,nargs='*',default=[])
    main(parser.parse_args())
