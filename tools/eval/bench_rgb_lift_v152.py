"""Check live-vs-fused camera coupling under the v14.3 winning-label recipe."""
from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
import gc
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import lift_inference_v152 as fast,stream_trained_camera as live
from tools.eval import report_priorocc_joint as report
from tools.eval.bench_camera_ingest import paths,live as raw
from tools.eval.check_priorocc_v7_images import normalized
from tools.eval.export_rgb_windows import digest
from tools.eval.mini_scores import Writer


train = live.train
b = train.b


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    tick = time.perf_counter()
    value = fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter()-tick)*1000
    mib = (torch.cuda.max_memory_allocated()-base)/2**20
    return value,dt,mib


def assert_support(p,pts):
    idx,bev,n = fast.support(pts.contiguous(),p.contiguous())
    hits = int(n)
    indices,order = idx[:hits].long().sort()
    destinations = bev[:hits][order].long()
    keep = p>1./88
    keep.scatter_(1,p.argmax(1,keepdim=True),True)
    expect = keep.flatten().nonzero().flatten()
    x,y,z = pts.reshape(-1,3)[expect].unbind(1)
    ix = ((x+40.)/.4).floor().long()
    iy = ((y+40.)/.4).floor().long()
    valid = (ix>=0)&(iy>=0)&(ix<200)&(iy<200)&(z>=-1.)&(z<5.4)
    if not torch.equal(indices,expect[valid]) or not torch.equal(destinations,(iy*200+ix)[valid]):
        raise ValueError('Kernel changed the accepted frustum samples')
    return hits


def test_lift(core,row,repeats):
    net = core.spatial
    views = row['rgb'][1]
    points = b.make_frustum_ego(row['s2e'][1],row['K'][1],'cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        feat = core.encoder(normalized(views,'cuda'))
    d = net.depth_conv(feat.float())
    p,s,a,u,v = net.lifter.forward_marginal(d[:,:88],d[:,88:])
    hits = assert_support(p,points)
    def original():
        return b.pv7.lift_compact_v7(points,p,d[:,88:],None,net.vbasis,b.GRID_CFG,
            lifter_pack=(s,a,u,v,net.lifter))
    def fused():
        return fast.fused(points,p,d[:,88:],s,u,v,net.vbasis,net.lifter.j_scale)
    first,second = original(),fused()
    errors = []
    for x,y in zip(first,second):
        torch.testing.assert_close(x,y,atol=2.e-4,rtol=2.e-5)
        errors.append(dict(mean=float((x-y).abs().mean()),maximum=float((x-y).abs().max())))
    del first,second
    times = []
    for j in range(repeats+4):
        for f in ((original,fused) if j%2==0 else (fused,original)):
            t,dt,mib = timed(f)
            if j>=4:
                times.append(dict(rep=j-4,mode=f.__name__,elapsed_ms=dt,extra_mib=mib))
            del t
    result = dict(hits=hits,errors=errors)
    for name in ('original','fused'):
        samples = [r for r in times if r['mode']==name]
        result[name] = dict(median_ms=float(np.median([r['elapsed_ms'] for r in samples])),
                            extra_mib=max(r['extra_mib'] for r in samples))
    return result,times


def compare(test,files,core,reader,candidate,timings,paired,visible,gt,seed):
    models = {m:live.Stream.from_student(core) for m in ('original','repeat','fused')}
    models['fused'].model = fast.FusedSpatial(core.spatial)
    stage = live.ReusableFrames()
    labels = {m:np.empty((5,200,200,16),dtype=np.uint8) for m in models}
    length = 0
    for j,i in enumerate(test.ids):
        row = test.rows[i]
        if not row['image_valid'][0]:
            length = 0
        if bool(length)!=bool(row['image_valid'][0]):
            raise ValueError('Unexpected missing history')
        delta = row['prev2cur'][1].numpy() if length else None
        gap = float(row['gaps'][1]) if length else None
        def forward():
            return model.push_pixels(stage.read(reader,files[i]),row['s2e'][1],row['K'][1],delta,elapsed=gap)
        order = (('original','fused') if (seed+j)%2==0 else ('fused','original'))
        for place,name in enumerate((*order,'repeat')):
            model = models[name]
            out,dt,mib = timed(forward)
            if not torch.equal(stage.host,row['rgb'][1]):
                raise ValueError('Different decoded camera pixels')
            labels[name][:] = stage.copy(out)
            del out
            timings[name].append(dict(id=i,elapsed_ms=dt,hot=length>=2,extra_mib=mib,place=place))
        for name in ('repeat','fused'):
            diff = labels[name]!=labels['original']
            valid = flips = 0
            for k in range(5 if j in test.anchors else 1):
                nxt = test.ids[j+k]
                mask = visible[nxt].numpy() & (gt[nxt].numpy()<18)
                valid += int(mask.sum())
                flips += int((diff[k] & mask).sum())
            paired.append(dict(seed=seed,index=i,mode=name,n=diff.size,changed=int(diff.sum()),
                               visible=valid,changed_visible=flips))
        length += 1
        candidate[j] = labels['fused']
        if (j+1)%54==0:
            print('Input',seed,j+1,live.host_usage(),flush=True)
        yield j,row['token'],labels['original']


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    records = raw.seg.source.build_index()
    scenes = [r['scene'] for r in records]
    pack = dict(scenes=scenes,gt_paths=[r['gt_path'] for r in records],
                has_prev=[j>0 and scene==scenes[j-1] for j,scene in enumerate(scenes)])
    test = train.ar.Windows(pack,'test')
    files = {i:paths(records[i]) for i in test.ids}
    labels,masks = train.score_targets(pack,test.ids)
    root = args.out
    root.mkdir(parents=True)
    timings,paired,summary = [],[],[]
    candidate = np.empty((len(test.ids),5,200,200,16),dtype=np.uint8)
    with ExitStack() as stack:
        reader = stack.enter_context(live.CameraReader())
        writers = {m:stack.enter_context(Writer(root/m,pack,test.ids)) for m in ('original','fused')}
        for seed in (0,1):
            path = args.work/f'student_{seed}.pt'
            meta = json.loads(path.with_suffix('.json').read_text())
            if (meta['seed']!=seed or meta['fold']!=5 or meta['mode']!='winner'
                    or not meta['use_history'] or meta['windows']!=digest(train.ar.MANIFEST)):
                raise ValueError('Use the v143 winner paired models')
            core = live.load_core(path,meta).cuda()
            detail,kernel = test_lift(core,test.rows[test.ids[2]],args.repeats)
            print('Lift',seed,detail,flush=True)
            report.write(root/f'isolated_{seed}.csv',kernel)
            for scene in sorted(set(writers['original'].scenes)):
                row = test.rows[next(i for i in test.ids if scenes[i]==scene)]
                test_lift(core,row,1)
            speed = dict(original=[],repeat=[],fused=[])
            it = compare(test,files,core,reader,candidate,speed,paired,masks,labels,seed)
            writers['original'].score(dict(meta,implementation='original'),labels,masks,it)
            it = ((j,test.rows[i]['token'],candidate[j]) for j,i in enumerate(test.ids))
            writers['fused'].score(dict(meta,implementation='fused',kernel_hash=digest(Path(fast.__file__))),
                                   labels,masks,it)
            for name,rows in speed.items():
                timings.extend(dict(seed=seed,mode=name,**r) for r in rows)
                info = dict(seed=seed,mode=name,**live.summary(rows),
                            hot_peak_extra_mib=max(r['extra_mib'] for r in rows if r['hot']))
                print(info,flush=True)
                summary.append(info)
            with (root/f'kernel_{seed}.json').open('x') as f:
                json.dump(detail,f,indent=2,allow_nan=False)
            del core
            gc.collect()
            torch.cuda.empty_cache()
    report.run([root.parent/'v143/winner',root/'original',root/'fused'],root/'summary',leave_one_out=True)
    report.write(root/'labels.csv',paired)
    report.write(root/'frames.csv',timings)
    report.write(root/'speed.csv',summary)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v143_finetune/winner'))
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v152'))
    ap.add_argument('--repeats',type=int,default=40)
    run(ap.parse_args())
