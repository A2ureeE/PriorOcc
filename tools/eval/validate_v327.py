"""Chronological evaluation from raw images with a bounded pending score queue."""
from argparse import ArgumentParser
from collections import deque
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import model, sequence
from tools.eval import train_v327 as learn, stream_v321 as online, mini_scores, audit_v280


class Predictor(online.Stream):
    """Bind already-loaded trainable weights to the tested inference kernels."""
    def __init__(self,network):
        self.bound = network
        super().__init__(source='.',fused=True,prepared=True)

    def configure(self,seed):
        if seed!=0:
            raise ValueError('One replica per evaluation stream')
        self.seed = seed
        self.motion = self.bound.motion.detach().cpu().numpy().copy()
        self.net = self.bound.to(self.device,memory_format=torch.channels_last).eval()
        self.model = online.preconvert(self.net.body)
        self.student = self.model.projection
        self.beta = self.student.channel.tanh().contiguous()
        self.bonus = F.pad(2.*(self.net.observation.weight/2.).tanh(),(0,1)).contiguous()
        self.clock = self.net.clock.tables()
        self.reset()


def attach(path,args,train,val):
    report = learn.read(path)
    cfg = report['config']
    if (cfg['version']!=args.version or cfg['validation']!=val.identity or cfg['train']!=train.identity
            or cfg['replica']!=args.replica or cfg['code']!=learn.inputs()
            or cfg['source']!=model.digest(args.source) or cfg['package']!=model.digest(args.bundle/'record.json')
            or cfg['weights']!=model.digest(args.bundle/f'model{args.replica}.npz')):
        raise ValueError('Changed split, initial weights or training code')
    net = model.Network(replay=False)
    net.load_state_dict(report['body']['parameters'],strict=True)
    return net,dict(update=report['body']['step'],state=report['hash'],checkpoint=model.digest(path))


class Delayed:
    """Only predictions, never future observations, are passed to a later frame."""
    def __init__(self,frames,anchor,scenes):
        self.count = np.zeros((frames,5,18,18),dtype='i4')
        self.queue = deque(maxlen=5)
        self.anchor = set(anchor)
        self.scenes = tuple(scenes)
        self.current = 0

    def score(self,index,output,gt,mask):
        if index!=self.current or (index in self.anchor and index+4>=len(self.scenes)):
            raise ValueError('Non-chronological or incomplete validation')
        self.current += 1
        if index==0 or self.scenes[index]!=self.scenes[index-1]:
            self.queue.clear()
        self.queue.appendleft((index,output))
        for horizon,(start,predictions) in enumerate(self.queue):
            if horizon and start not in self.anchor:
                continue
            if start+horizon!=index:
                raise ValueError('Out-of-order evaluation queue')
            self.count[start,horizon] = mini_scores.confusion(gt,mask,predictions[horizon])

    def finish(self):
        used = self.count.sum((-1,-2))>0
        expected = np.array([[True]+[i in self.anchor]*4 for i in range(len(self.scenes))])
        np.testing.assert_array_equal(used,expected)
        return self.count


def csv(out,cm,names,scenes):
    allrows,details = [],[]
    for key,part in [('all',slice(None))]+[(name,scenes==name) for name in np.unique(scenes)]:
        for arm,counts in zip(names,cm):
            row,classes = audit_v280.collect(arm,key,counts[part].sum(0,dtype='i8')[None])
            allrows.append(row)
            details.extend(classes)
            if key=='all':
                print(arm,*[round(row[k],5) for k in ('now','future','two','vru_now','vru_future')],flush=True)
    audit_v280.dev.a.write(out/'scores.csv',allrows)
    audit_v280.dev.a.write(out/'classes.csv',details)


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,data = sequence.splits(args.root,args.version)
    count = len(data.tokens)
    initial = model.Network(replay=False).load_bundle(args.source,args.bundle,args.replica)
    copies = {'initial':Predictor(initial)}
    states = {}
    for path in args.checkpoints:
        net,meta = attach(path,args,train,data)
        name = 'update'+str(meta['update'])
        if name in copies:
            raise ValueError('Different checkpoints at the same step need separate evaluations')
        copies[name] = Predictor(net)
        states[name] = meta
    scoring = {k:Delayed(count,data.anchors,data.scenes) for k in copies}
    start = perf_counter()
    for i in range(count):
        obs = data.current(i)
        inputs = (obs.k[None],obs.extrinsics[None],obs.motion.numpy(),obs.gaps.numpy())
        predictions = {k:arm.step(obs.rgb,inputs).cpu().numpy() for k,arm in copies.items()}
        target,visible = data.read(i)
        for name,result in predictions.items():
            scoring[name].score(i,result,target,visible)
        if i%40==0:
            print('scored',i,round(perf_counter()-start,2),flush=True)
    cm = np.stack([s.finish() for s in scoring.values()])
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))
    args.out.mkdir(parents=True)
    anchor = np.zeros(count,dtype=bool)
    anchor[list(data.anchors)] = True
    scenes = np.asarray(data.scenes)
    names = list(copies)
    np.savez_compressed(args.out/'counts.npz',arms=names,scenes=scenes,tokens=data.tokens,anchors=anchor,cm=cm)
    csv(args.out,cm,names,scenes)
    extra = [Path(p.__file__) for p in (online,online.fast,online.live,online.live.fast,mini_scores,audit_v280)]
    extra.extend([Path(__file__),args.bundle/'record.json'])
    root = Path(__file__).resolve().parents[2]
    snapshot = {str(p.resolve().relative_to(root)):model.digest(p) for p in extra[:-1]}
    info = dict(version=args.version,replica=args.replica,frames=count,anchors=len(data.anchors),
                validation=data.identity,training=train.identity,states=states,seconds=perf_counter()-start,
                source=model.digest(args.source),package=model.digest(args.bundle/'record.json'),
                inputs={**learn.inputs(),**snapshot},outputs={p.name:model.digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--version',choices=['v1.0-mini','v1.0-trainval'],required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--bundle',type=Path,default=learn.DEFAULT)
    p.add_argument('--replica',type=int,choices=[0,1],default=0)
    p.add_argument('--checkpoints',nargs='+',required=True,type=Path)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args())
