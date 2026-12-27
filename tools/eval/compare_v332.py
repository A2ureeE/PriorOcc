"""Fresh chronological vote collection and paired readout fitting on raw RGB."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import gc
import sys
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

from tools.eval import validate_v327 as validate, blocks_v331 as parts
from tools.eval import fit_v316 as fit, train_v330 as driver

ref,t,valid,model = fit.ref,fit.t,validate.online,validate.model
require,digest = driver.require,model.digest

ARMS = ('initial','update4','space','update52')
ROOT = Path('experiment_reports')


def sources(extra=()):
    return driver.sources((__file__,fit.__file__,fit.law.__file__,ref.__file__,ref.law.__file__,parts.__file__,
                           t.__file__,ref.tip.law.__file__,*extra))


def network(args,train,val,arm):
    start = driver.initial(args)
    if arm=='initial':
        return start
    path = args.four if arm=='update4' else args.last
    net,meta = validate.attach(path,args,train,val)
    log = json.loads((ROOT/'v327/record.json').read_text())
    require(log['states']['update'+str(meta['update'])]==meta,'Unknown update')
    if arm=='space':
        changed = net.state_dict()
        net.load_state_dict(parts.combine(start,changed,'space'),strict=True)
    return net


class Routes(validate.Predictor):
    def sample(self,frame,ids=None,other=None,check=False):
        inputs = (frame.k[None],frame.extrinsics[None],frame.motion.numpy(),frame.gaps.numpy())
        now,pose,cold,cue = self.observe_camera(frame.rgb,inputs,0)
        prev = now if cold else self.previous
        links,maps = self.trajectories(inputs,pose)
        if links is None:
            require(ids is None,'Missing movement in a full window')
            if cold:
                self.previous = now
            else:
                maps = valid.route.trajectory(pose,200,200,now.device)
                self.previous = valid.state.update(now,prev,cue,maps[0,1],None)
            predict = lambda head:t.kernel.predict((prev,now),pose,head,first=cold)
        else:
            first = valid.engine.sparse.transfer(now,links[0])
            second = valid.engine.sparse.transfer(prev,links[1],True)
            original,self.previous = valid.fast.predict(prev,now,maps,self.clock,first,second)
            predict = lambda head:valid.route.predict(prev,now,maps,head,first,second)
        if ids is not None:
            assert links is not None and other is None
            votes = ref.law.rows(now,prev,maps,first,second,ids)
            changed = None
            if check:
                k = torch.arange(5,device=ids.device)[:,None].expand_as(ids)
                y = ref.tip.law.decide(*ref.tip.law.scores(votes.view(-1,4,18),k.flatten(),self.clock))
                diff = int((y.reshape_as(ids)!=original.view(5,-1).gather(1,ids)).sum())
                require(diff<=1,'Incorrect window scores')
                changed = dict(sites=ids.numel(),errors=diff)
            return votes,changed
        if other is not None:
            # Both alternatives see the same four routes in the same prediction kernel.
            return predict(self.clock),predict(other)
        return None


@torch.no_grad()
def gather(models,train,seed=0):
    require(train.split=='train' and len(train.anchors)==206,'Unexpected training set')
    @lru_cache(maxsize=6)
    def pair(j):
        return tuple(torch.from_numpy(x) for x in train.read(j))
    shape = (len(train.anchors),5,ref.COUNT)
    labels = torch.empty(shape,dtype=torch.long)
    inputs = {key:torch.empty(*shape,4,18,dtype=torch.float16) for key in models}
    report = {key:[] for key in models}
    anchors = []
    for j in range(len(train.tokens)):
        obs = train.current(j)
        if j in train.anchors:
            index = len(anchors)
            anchors.append(j)
            ids,y = t.draws(*zip(*(pair(z) for z in range(j,j+5))),j,seed)
            labels[index].copy_(y[:,:ref.COUNT])
            ids = ids[:,:ref.COUNT].contiguous().cuda()
        else:
            ids = None
        for key,stream in models.items():
            result = stream.sample(obs,ids,check=ids is not None and index%40==0)
            if ids is not None:
                votes,verify = result
                inputs[key][index].copy_(votes)
                if verify is not None:
                    report[key].append(dict(frame=j,**verify))
        if not j%40:
            print('fit inputs',j,flush=True)
    path = ref.ROOT/'refit'/'-1/record.json'
    original = json.loads(path.read_text())['stats']
    ident = labels.flatten().bincount(minlength=18).tolist()
    require(anchors==original['anchors'] and ident==original['counts'][seed],'Different optimization targets')
    return inputs,labels,dict(checks=report,counts=ident,anchors=anchors,reference=digest(path))


def recalibrate(models,train,seed=0):
    inputs,labels,identity = gather(models,train,seed)
    updates,stats = {},{}
    for key in models:
        item = fit.fit_arm('batch_refit',dict(refit=inputs.pop(key),labels=labels),seed,False)
        require(item['size']==156 and len(item['losses'])==6,'Different head budget')
        updates[key] = t.kernel.prepare(ref.restore('raw',item))
        stats[key] = item
        print('fitted',key,round(item['losses'][-1]['loss'],5),flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    return updates,dict(data=identity,heads=stats)


@torch.inference_mode()
def evaluate(models,updates,val):
    require(val.split=='val' and len(val.anchors)==138,'Incorrect validation split')
    total = len(val.tokens)
    queues = {name+n:validate.Delayed(total,val.anchors,val.scenes) for name in models for n in ('','_fit')}
    for model in models.values():
        model.reset()
    for i in range(total):
        obs = val.current(i)
        preds = {k:v.sample(obs,other=updates[k]) for k,v in models.items()}
        gt,mask = val.read(i)
        for k,(a,b) in preds.items():
            queues[k].score(i,a.cpu().numpy(),gt,mask)
            queues[k+'_fit'].score(i,b.cpu().numpy(),gt,mask)
        if not i%40:
            print('score',i,flush=True)
    cm = np.stack([v.finish() for v in queues.values()])
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))
    return list(queues),cm


def save(out,arms,cm,val,report):
    anchor = np.zeros(len(val.tokens),dtype=bool)
    anchor[list(val.anchors)] = True
    out.mkdir(parents=True)
    scenes = np.asarray(val.scenes)
    np.savez_compressed(out/'counts.npz',cm=cm,arms=arms,scenes=scenes,tokens=val.tokens,anchors=anchor)
    validate.csv(out,cm,arms,scenes)
    report['outputs'] = {p.name:digest(p) for p in out.iterdir()}
    (out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


def main(args):
    require(not args.out.exists(),'New folder only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    train,val = validate.sequence.splits(args.root,args.version)
    files = sources()
    start = perf_counter()
    with torch.no_grad():
        streams = {arm:Routes(network(args,train,val,arm)) for arm in ARMS}
    heads,details = recalibrate(streams,train)
    arms,cm = evaluate(streams,heads,val)
    references = {}
    for run,keys in [('v327',['initial','update4','update52']),('v331',['space'])]:
        path = ROOT/run/'counts.npz'
        require(digest(path)==json.loads(path.with_name('record.json').read_text())['outputs']['counts.npz'],
                'Changed control')
        with np.load(path,allow_pickle=False) as f:
            np.testing.assert_array_equal(f['tokens'],val.tokens)
            for tag in keys:
                old = f['cm'][list(f['arms']).index(tag)]
                live = cm[arms.index(tag)]
                np.testing.assert_array_equal(old.sum(-1),live.sum(-1))
                diff = int(np.abs(old.astype('i8')-live).sum()//2)
                require(diff/old.sum()<.003,'Unmatched raw camera scores')
                references[tag] = dict(minimum=diff,counts=digest(path))
    require(files==sources(),'Changed code')
    save(args.out,arms,cm,val,dict(inputs=files,train=train.identity,val=val.identity,fit=details,
                                   seconds=perf_counter()-start,reference=references))


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--four',type=Path,default=Path('work_dirs/v327_open/update-0000004.pt'))
    p.add_argument('--last',type=Path,default=Path('work_dirs/v327_finish/update-0000052.pt'))
    p.set_defaults(version='v1.0-mini',bundle=validate.learn.DEFAULT,replica=0)
    main(p.parse_args())
