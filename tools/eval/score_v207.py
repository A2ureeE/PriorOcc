"""Score a frozen external reference on our four development scenes.

Single-frame semantics. The optional future comparison only shifts predictions
using past odometry, with no learned dynamics and no future poses.
"""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as cam, reference_v207 as ref
from tools.eval import mini_scores as scores, windows_v173 as windows, ego_motion

ar = cam.ar
require = ref.require
fc = scores.fp.tr.fc


def bind(root):
    _, val = windows.build_datasets(root, 'v1.0-mini')
    raw = ref.reg.Raw(root,val)
    pack = ar.b.input_cache(ar.BASE,mmap=True)
    native = cam.Windows(pack,'test','cubic_bgr')
    full = ar.Windows(pack,'test')
    require(native.reverse and native.ids==full.ids and len(val)==len(native.ids)==162 and
            native.anchors==full.anchors=={i for i,v in enumerate(val.valid) if v[1]} and
            len(native.anchors)==138,'Anchor protocol mismatch')
    require(tuple(native.scenes)==val.scenes and len(set(val.scenes))==4,'Wrong scene split')
    for j,i in enumerate(native.ids):
        require(native.rows[i]['token']==full.rows[i]['token']==val.tokens[j],'Wrong key')
    return val,raw,native,full


def summarize(out, counts, native, ordered, modes):
    idx = np.array(ordered)
    scenes = np.array(native.scenes)[idx]
    future = np.array([j in native.anchors for j in ordered])
    require((counts>=0).all() and (counts[:,:,0].sum((-2,-1))>0).all() and
            (counts[:,future,1:].sum((-2,-1))>0).all() and not counts[:,~future,1:].any(),
            'Missing target')
    require(np.array_equal(counts.sum(-1), np.broadcast_to(counts[:1].sum(-1),counts.shape[:-1])),
            'Masks changed with method')
    rows = []
    compact = {}
    for n,mode in enumerate(modes):
        for scene in ['all',*dict.fromkeys(scenes.tolist())]:
            group = np.ones(len(scenes),bool) if scene=='all' else scenes==scene
            steps = {}
            for t in (-1,0,1,2,3,4):
                valid = group if t<0 else group & future
                if not valid.any():
                    continue
                cm = counts[n,valid,max(t,0)].sum(0)
                step = fc.metrics(cm)
                rows.append(dict(mode=mode,scene=scene,subset='all' if t<0 else 'anchor',
                                 seconds=max(t,0)*.5,frames=int(valid.sum()),**step))
                steps[t] = float(step['miou17'])
            if scene=='all':
                compact[mode] = dict(now=steps[-1],anchor=steps[0],static_future_mean=float(
                    np.mean([steps[t] for t in range(1,5)])),static_two_seconds=steps[4])
    with (out/'metrics.csv').open('x') as f:
        log = csv.DictWriter(f,fieldnames=tuple(rows[0]),lineterminator='\n')
        log.writeheader()
        log.writerows(rows)
    np.savez_compressed(out/'counts.npz',cm=counts,positions=idx,scenes=scenes,anchor=future,
                        indices=np.array(native.ids)[idx],modes=np.array(modes),
                        tokens=np.array([native.rows[native.ids[j]]['token'] for j in ordered]))
    return compact


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--root',required=True,type=Path)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--save-current',type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    model = ref.Reference(args.checkpoint)
    val,raw,native,full = bind(args.root)
    modes = ref.MODES
    order = [0,min(native.anchors)] if args.smoke else list(range(len(val)))
    args.out.mkdir(parents=True,exist_ok=False)
    counts = np.zeros((len(modes),len(order),5,18,18),np.int32)
    archive = None
    if args.save_current is not None:
        require(not args.smoke and not args.save_current.exists(),'Expected fresh complete prediction file')
        archive = np.lib.format.open_memmap(args.save_current,mode='w+',dtype=np.uint8,shape=(len(order),200,200,16))
    start = time.perf_counter()
    for row,j in enumerate(order):
        i = native.ids[j]
        x = native.rows[i]
        r = raw.frame(x['token'])
        require(np.allclose(r['s2e'],x['s2e'][1].numpy(),atol=1e-5,rtol=1e-5),'LiDAR time differs')
        shared = model.image(x['rgb'][1].flip(-1))
        guesses = []
        for m in modes:
            features = model.image(full.rows[i]['rgb'][1]) if m=='student' else shared
            logits = ref.logits(model,r,features,m)
            require(torch.isfinite(logits).all().item(),'Nonfinite output')
            guesses.append(logits.argmax(-1).byte().numpy())
            del logits
        if archive is not None:
            archive[j] = guesses[modes.index('public')]
        path = ego_motion.predict(x['prev2cur'].numpy(),x['gaps'].numpy(),'acceleration') if j in native.anchors else None
        for t in range(5 if path is not None else 1):
            scores.validate_step(native.ids,native.scenes,j,t,native.anchors)
            gt,mask = val.targets(j+t)
            for n,current in enumerate(guesses):
                guess = fc.warp(current,path[t]) if t else current
                counts[n,row,t] = scores.confusion(gt,mask,guess)
        if row%10==0 or args.smoke:
            print(row+1,'of',len(order),round(time.perf_counter()-start,2),
                  [round(fc.metrics(c)['miou17'],3) for c in counts[:,row,0]],flush=True)
    if archive is not None:
        archive.flush()
    compact = summarize(args.out,counts,native,order,modes)
    details = dict(scope='external frozen reference, unverified pretraining overlap',
                   torch=torch.__version__,replay='cpu_fp32',smoke=args.smoke,
                   checkpoint=model.signature,parameters=sum(p.numel() for p in model.parameters()),
                   frames=len(order),anchors=sum(j in native.anchors for j in order),
                   source={Path(p).name:ar.digest(Path(p)) for p in (
                       __file__,ref.__file__,cam.__file__,ref.reg.__file__,ar.__file__,ar.adapter.__file__,
                       ego_motion.__file__,fc.__file__,scores.__file__,windows.__file__)},
                   raster=ar.digest(cam.CACHE/'test_image_cubic.npy'),
                   archive=ar.digest(args.save_current) if archive is not None else None,
                   counts=ar.digest(args.out/'counts.npz'),metrics=ar.digest(args.out/'metrics.csv'),
                   scores=compact)
    (args.out/'results.json').write_text(json.dumps(details,indent=2,allow_nan=False)+'\n')
    print(json.dumps(compact,allow_nan=False))


if __name__=='__main__':
    main()
