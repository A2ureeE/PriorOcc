"""Replay the original weights, the complete update and swaps on all validation frames."""
from pathlib import Path
from argparse import ArgumentParser
import json
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import blocks_v331 as parts, validate_v327 as valid
from tools.eval import audit_v327 as audit

require,model,seq = audit.require,valid.model,valid.sequence
digest = model.digest


class CameraOnly(valid.Predictor):
    def observe_camera(self,rgb,inputs,seed):
        now,pose,cold,cue = super().observe_camera(rgb,inputs,seed)
        self.single = now.argmax(-1).byte()
        return now,pose,cold,cue


def sources():
    return {**valid.learn.inputs(),**{str(Path(p).resolve().relative_to(Path.cwd())):digest(Path(p))
            for p in (__file__,valid.__file__,parts.__file__,audit.__file__,valid.online.__file__,
                      valid.online.fast.__file__,valid.online.live.fast.__file__)}}


@torch.inference_mode()
def run(args):
    require(not args.out.exists(),'Refuse to overwrite an existing intervention')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    signature = sources()
    train,ds = seq.splits(args.root,'v1.0-mini')
    net = model.Network(False).load_bundle(args.source,args.bundle,0)
    updated,stamp = valid.attach(args.checkpoint,args,train,ds)
    record = audit.read(audit.ROOT/'v327/record.json')
    require(record['states']['update52']==stamp,'Wrong training checkpoint')
    other = updated.state_dict()
    changes = parts.inspect(net,other)
    total = len(ds.tokens)
    readers = {}
    for arm in parts.ARMS:
        trial = model.Network(False)
        trial.load_state_dict(parts.combine(net,other,arm),strict=True)
        readers[arm] = CameraOnly(trial)
    require(sum(s['weights'] for s in changes.values())==44779392,'Missing parameter')
    scoring = {k:valid.Delayed(total,ds.anchors,ds.scenes) for k in readers}
    raw = np.zeros((len(readers),total,18,18),dtype='i4')
    for i in range(total):
        frame = ds.current(i)
        inputs = (frame.k[None],frame.extrinsics[None],frame.motion.numpy(),frame.gaps.numpy())
        labels = {k:r.step(frame.rgb,inputs).cpu().numpy() for k,r in readers.items()}
        y,visible = ds.read(i)
        for j,(key,op) in enumerate(readers.items()):
            scoring[key].score(i,labels[key],y,visible)
            raw[j,i] = valid.mini_scores.confusion(y,visible,op.single.cpu().numpy())
        if i%40==0:
            print('frame',i,flush=True)
    cm = np.stack([r.finish() for r in scoring.values()])
    path = audit.ROOT/'v327/counts.npz'
    require(digest(path)==record['outputs']['counts.npz'],'Archived replay changed')
    with np.load(path,allow_pickle=False) as f:
        np.testing.assert_array_equal(ds.tokens,f['tokens'])
        np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(f['cm'][0].sum(-1),cm.shape[:-1]))
        np.testing.assert_array_equal(raw.sum(-1),cm[:,:,0].sum(-1))
        differences = {}
        for arm in ('initial','update52'):
            expected,current = f['cm'][list(f['arms']).index(arm)],cm[list(readers).index(arm)]
            diff = int(np.abs(expected.astype('i8')-current).sum()//2)
            differences[arm] = dict(minimum=diff,fraction=diff/int(expected.sum()))
            require(diff/expected.sum()<.003,'Different intervention baseline')
    single = np.stack([100.*np.diag(x)[:17]/(x.sum(0)+x.sum(1)-np.diag(x))[:17].clip(1)
                       for x in raw.sum(1)])
    audit.require(signature==sources(),'Changed code')
    args.out.mkdir(parents=True)
    names,scenes = list(readers),np.asarray(ds.scenes)
    np.savez_compressed(args.out/'counts.npz',cm=cm,single=raw,arms=names,scenes=scenes,tokens=ds.tokens)
    valid.csv(args.out,cm,names,scenes)
    paper = dict(source=digest(args.source),train=train.identity,test=ds.identity,checkpoint=stamp,
                 blocks=changes,interventions=parts.ARMS,inputs=signature,reference=digest(path),
                 replay=differences,single={k:float(x.mean()) for k,x in zip(names,single)},
                 outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'record.json').write_text(json.dumps(paper,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,default=Path('work_dirs/v327_finish/update-0000052.pt'))
    p.set_defaults(version='v1.0-mini',bundle=valid.learn.DEFAULT,replica=0)
    run(p.parse_args())
