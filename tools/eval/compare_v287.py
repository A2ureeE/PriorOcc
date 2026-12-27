"""Change the evidence address without changing the fitted readout.

The prediction pass has no access to segmentation labels or masks.
Report changed current cells by type of truth boundary only after decoding.
"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
from time import monotonic
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v285 as ref, boundary_v287 as shape, bank_v264 as bank
from tools.eval import trace_v245 as trace

require,digest,x,t = ref.require,ref.digest,ref.x,ref.t
ARMS = shape.METHODS
BORDERS = ('single','same','empty_edge','class_edge','both')
SIZE = 640000


def provenance(name):
    paths = [Path(m.__file__) for m in (ref,shape,shape.old,bank,trace)]
    paths += [Path(__file__),baseline(name)/'record.json']
    return {**ref.files(name),**{str(f):digest(f) for f in paths}}


def baseline(name):
    return Path('experiment_reports')/('v285' if name=='train' else 'v285dev')


def verify(name,data,cm,folds,positions,arm='still'):
    root = baseline(name)
    stamp = json.loads((root/'record.json').read_text())
    require(digest(root/'counts.npz')==stamp['outputs']['counts'],'Different reference')
    with np.load(root/'counts.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(data.geometry['tokens'][positions],f['tokens'][positions])
        np.testing.assert_array_equal(np.asarray(data.scenes)[positions],f['scenes'][positions])
        np.testing.assert_array_equal(folds[positions],f['folds'][positions])
        other = f['cm'][list(f['arms']).index(arm)][:,positions]
        np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(other.sum(-1),cm.shape[:-1]))
        diff = np.abs(cm[0].astype('i8')-other).sum((1,2,3,4))//2
        require((diff/other[0].sum()<1.e-5).all(),'Initial prediction changed')
    return diff.tolist()


def group(ids,y):
    """An exclusive partition of jointly visible children. Ignore unobserved cells."""
    x_,y_,z = ids//3200,ids//16%200,ids%16
    parent = (x_//2*100+y_//2)*8+z//2
    n = 80000
    size = np.bincount(parent,minlength=n)
    flags = np.zeros(n,np.uint32)
    np.bitwise_or.at(flags,parent,np.left_shift(np.uint32(1),y.astype(np.uint32)))
    labels = flags&((1<<17)-1)
    edge = ((flags>>17)>0)&(labels!=0)
    mixed = (labels&(labels-np.uint32(1)))!=0
    kind = np.where(size<2,0,np.where(mixed&edge,4,np.where(mixed,3,np.where(edge,2,1))))
    return kind[parent]


def summarize(predictions,plan):
    """Read labels after all interventions. Keep paired event counts."""
    n = len(predictions)
    indices = plan.visible.to(predictions[0].device)
    values = torch.stack([p.flatten().index_select(0,indices) for p in predictions]).cpu().numpy()
    require(values.max()<18,'Incomplete labels')
    counts = np.stack([np.bincount(v+plan.truth,minlength=1620).reshape(5,18,18) for v in values])
    valid = plan.visible.numpy()<SIZE
    truth = plan.truth[valid]//18
    kinds = group(plan.visible.numpy()[valid],truth)
    today = values[:,valid].astype(np.int32)
    tag = kinds*18+truth
    edges = np.stack([np.bincount(tag*18+v,minlength=len(BORDERS)*324).reshape(-1,18,18)
                      for v in today])
    np.testing.assert_array_equal(edges.sum(1),counts[:,0])
    hist = np.zeros((n,len(BORDERS),3),np.int32)
    for j in range(n):
        base = today[j%2]
        changed = today[j]!=base
        gain = (today[j]==truth)&changed
        error = (base==truth)&changed
        for col,mask in enumerate((changed,gain,error)):
            hist[j,:,col] = np.bincount(kinds[mask],minlength=len(BORDERS))
    return counts,edges,hist


def predict(frame,view,heads,states,pose,cold,inspect):
    raw,cue = view(*frame)
    models = [v[1] for v in heads]
    decoded = []
    for method,s,prob in shape.process(raw.softmax(-1),cue,models,inspect):
        require((method,s)==(ARMS[len(decoded)//2],len(decoded)%2),'Unregistered ordering')
        if inspect and method=='repeat':
            require(torch.equal(prob,models[s].volume(raw,cue,2)),'Initial addresses changed')
        other = prob if cold else states[method,s]
        decoded.append(t.kernel.predict((other,prob),pose,heads[s][0],first=cold))
        states[method,s] = prob
    require(len(decoded)==2*len(ARMS),'Lost predictions')
    return decoded


@torch.inference_mode()
def run(net,name,out,smoke):
    require(not out.exists() and tuple(ref.SEEDS)==(0,1),'Fresh study, two initializations')
    sources = provenance(name)
    data,images,gt,folds,models = ref.dataset(name,net)
    plan = bank.prepare_eval(data,gt,list(range(len(data.ids))))
    n = 6 if smoke else len(data.ids)
    pos = np.arange(n)
    scores = np.zeros((len(ARMS),2,n,5,18,18),'i4')
    edges = np.zeros((len(ARMS),2,n,len(BORDERS),18,18),'i4')
    change = np.zeros((len(ARMS),2,n,len(BORDERS),3),'i4')
    start = monotonic()
    states = {}
    for j,step in enumerate(plan[:n]):
        require(step.index==j and (step.cold or folds[j]==folds[j-1]),'Nonconsecutive history')
        if step.cold:
            states.clear()
        view,heads = models[folds[j]]
        output = predict(x.c.frame(images,j),view,heads,states,step.pose,step.cold,step.cold or smoke)
        a,b,c = summarize(output,step)
        scores[:,:,j] = a.reshape(len(ARMS),2,5,18,18)
        edges[:,:,j] = b.reshape(len(ARMS),2,len(BORDERS),18,18)
        change[:,:,j] = c.reshape(len(ARMS),2,len(BORDERS),3)
        if j%20==0:
            print(name,j,round(monotonic()-start,2),flush=True)
    checks = verify(name,data,scores,folds,pos)
    require(provenance(name)==sources,'Changed inputs')
    out.mkdir(parents=True)
    paths = {k:out/(k+'.npz') for k in ['counts','boundary']}
    np.savez_compressed(paths['counts'],cm=scores,arms=ARMS,positions=pos,tokens=data.geometry['tokens'][pos],
                        scenes=np.asarray(data.scenes)[pos],folds=folds[pos],
                        anchors=np.asarray([j in data.anchors for j in pos]))
    np.savez_compressed(paths['boundary'],cm=edges,borders=BORDERS,arms=ARMS,change=change)
    meta = dict(inputs=sources,name=name,outputs={k:digest(p) for k,p in paths.items()},
                smoke=smoke,reference=checks,seconds=monotonic()-start,frames=n,arms=ARMS)
    (out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(name,checks,round(meta['seconds'],2),flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    model = x.backbone(args.source)
    for label in args.names:
        run(model,label,args.out/label,args.smoke)
        gc.collect()
        torch.cuda.empty_cache()
