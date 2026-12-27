"""Frozen camera, identical time coefficients, different spatial transport."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import fraction_v246 as f, mass_v229 as source, audit_v211

c,t = source.c,source.c.t
require,digest = c.require,c.digest
REFERENCE = Path('experiment_reports/v229/all_restore')


def legs(pose,k,device):
    d,forecast = t.ego_motion.unpack(pose)
    past = t.fp.tr.fc.planar(d)
    future = np.linalg.matrix_power(past,k) if forecast is None else forecast[k]
    return f.stencil([future,future@past],device)


def gather(heads,now,prev,pose,k,ids):
    maps = legs(pose,k,now.device)
    table = t.fp.indices(pose,k,200,200,now.device)
    require(torch.equal(maps[0],table[:,:2].T),'Nearest reference differs')
    out = []
    for idx in ids.split(16384 if now.device.type=='cpu' else 131072):
        vals = []
        for v in f.distributions(now,prev,maps,idx):
            vals.extend(h.decide(v,k) for h in heads)
        out.append(torch.stack(vals))
    return torch.cat(out,1)


@torch.inference_mode()
def main(args):
    start = time.monotonic()
    require(not args.out.exists(),'New output required')
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = t.cache.ref.Reference(args.source).to(args.device).eval()
    base,keys,rec = audit_v211.load(REFERENCE)
    require(rec['provenance']['source']==model.signature['checkpoint'] and rec['camera']==digest(t.cache.REPORT),
            'Source mismatch')
    heads = [t.fp.PathHead.restore('fixed_flux',rec['training'][str(s)]['config']).to(args.device).eval()
             for s in t.SEEDS]
    front = source.Front(model,'all_restore',None)
    pack = t.train.b.input_cache(t.train.ar.BASE,mmap=True)
    dev = t.split_data('test',pack)
    for key,item in [('indices',dev.ids),('scenes',dev.scenes),('tokens',dev.geometry['tokens'])]:
        np.testing.assert_array_equal(keys[key],item)
    labels,masks = t.train.score_targets(pack,dev.ids)
    order = list(range(3 if args.smoke else len(dev.ids)))
    modes = [name+str(s) for name in f.MODES for s in t.SEEDS]
    tally = np.zeros((len(modes),len(order),5,18,18),np.int32)
    prev = None
    for j in order:
        cold = not bool(dev.geometry['gaps'][j,1])
        require(cold==(j==0 or dev.scenes[j]!=dev.scenes[j-1]),'Unexpected reset')
        raw = front(*c.frame(dev,j,args.device))
        now = raw.softmax(-1).half().contiguous()
        pose = t.get_pose(dev.geometry,j)
        for k in range(5 if j in dev.anchors else 1):
            t.mini_scores.validate_step(dev.ids,dev.scenes,j,k,dev.anchors)
            i = dev.ids[j+k]
            # Query only at scoring sites. No targets or visible-neighbour
            # features enter the per-query transport function.
            ids = torch.where(masks[i].reshape(-1).bool())[0]
            pred = gather(heads,now,None if cold else prev,pose,k,ids.to(args.device)).cpu().numpy()
            target = labels[i].reshape(-1)[ids].long().numpy()
            good = (target>=0)&(target<18)
            for m,label in enumerate(pred):
                tally[m,j,k] = np.bincount((18*target+label)[good],minlength=324).reshape(18,18)
        prev = now
        if j%20==2:
            print('progress',j,round(time.monotonic()-start,1),flush=True)
    replay = []
    for s in t.SEEDS:
        original = base['fitted'+str(s)][order]
        np.testing.assert_array_equal(tally[s].sum(-1),original.sum(-1))
        err = float(np.abs(tally[s]-original).sum()/2/original.sum())
        require(err<1.e-4,'Unmatched original prediction')
        np.testing.assert_array_equal(tally[modes.index('current'+str(s)),:,0],tally[s,:,0])
        replay.append(err)
    args.out.mkdir(parents=True)
    metrics = c.summarize(args.out,tally,dev,order,modes)
    files = [Path(f.__file__),Path(__file__),Path(source.__file__),REFERENCE/'results.json']
    record = dict(metrics=metrics,smoke=args.smoke,device=args.device,nearest_error=replay,refit=False,
                  seconds=time.monotonic()-start,counts=digest(args.out/'counts.npz'),
                  source=model.signature['checkpoint'],inputs={str(k):digest(k) for k in files})
    (args.out/'results.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    for key in f.MODES:
        print(key,*[round(np.mean([metrics[key+str(s)][p] for s in t.SEEDS]),4)
              for p in ('now','future_mean','two_seconds')],flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
