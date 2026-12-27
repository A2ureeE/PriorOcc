"""Interleave JPEG-to-five-label measurements on warm streams, including scene resets."""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import stream_v188 as opt, stream_priorocc as baseline, lift_inference_v152 as fused

live,fast = opt.live,opt.fast
METHODS = ('dense','joint')


def playback(values):
    for j,(token,data) in enumerate(values):
        yield j,token,np.frombuffer(zlib.decompress(data),np.uint8).reshape(5,200,200,16)


def summary(rows):
    if (len(rows)!=324 or sum(x['hot'] for x in rows)!=308 or
            any(row['changed_readout'] for row in rows)):
        raise ValueError('Incomplete paired replay or decision changed')
    keep = [r for r in rows if r['hot']]
    out = {}
    for mode in METHODS:
        ms = np.array([r[mode+'_ms'] for r in keep])
        out[mode] = dict(mean_ms=ms.mean(),median_ms=np.median(ms),p90_ms=np.percentile(ms,90),
                         p99_ms=np.percentile(ms,99),fps=1000/ms.mean(),
                         peak_increment_bytes=max(r[mode+'_extra'] for r in keep))
    savings = np.array([r['dense_ms']-r['joint_ms'] for r in keep])
    return dict(methods=out,hot=len(keep),faster=int((savings>0).sum()),mean_saved_ms=savings.mean(),
                median_saved_ms=np.median(savings),cases_per_method=324*5*640000,
                changed_readout=0,changed_end_to_end=sum(r['changed_e2e'] for r in rows),
                changed_hot_end_to_end=sum(r['changed_e2e'] for r in keep))


def same_posterior(model,previous,output):
    if model.previous is None or model._cache[0] is not model.previous:
        raise ValueError('Unexpected descriptor history')
    motion = model.deltas[-1]
    if len(model.gaps)==2:
        motion = baseline.ego_motion.extrapolate(model.deltas,model.gaps,model.ego)
    cold = previous is None
    pair = (model.previous if cold else previous,model.previous)
    ref = fast.full.predict(pair,motion,model.paths,cold)
    if not torch.equal(ref,output):
        raise ValueError('Readout changed on the same posterior')


def replay(test,files,reader,seed,ckpt,rows):
    core = live.load_core(ckpt,json.loads(ckpt.with_suffix('.json').read_text())).cuda()
    models = dict(dense=live.Stream.from_student(core),joint=opt.CertifiedStream.from_student(core))
    for net in models.values():
        net.model = fused.FusedSpatial(net.model)
    if models['joint'].encoder is not models['dense'].encoder:
        raise ValueError('Different encoders')
    stage = live.ReusableFrames()
    values = {m:[] for m in METHODS}
    length = 0
    for j,i in enumerate(test.ids):
        row = test.rows[i]
        d = gap = None
        if row['image_valid'][0]:
            d = row['prev2cur'][1].numpy()
            gap = float(row['gaps'][1])
        else:
            length = 0
        if bool(length)!=bool(row['image_valid'][0]):
            raise ValueError('Broken stream boundary')
        s2e,k = row['s2e'][1],row['K'][1]
        one = dict(seed=seed,id=i,hot=length>=2,length=length,first=METHODS[(seed+j)%2])
        previous = models['joint'].previous if length else None
        result = {}
        for m in (METHODS if one['first']=='dense' else METHODS[::-1]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            started = time.perf_counter()
            pixels = stage.read(reader,files[i])
            result[m] = models[m].push_pixels(pixels,s2e,k,d,elapsed=gap)
            torch.cuda.synchronize()
            one[m+'_ms'] = (time.perf_counter()-started)*1.e3
            one[m+'_extra'] = torch.cuda.max_memory_allocated()-before
            if not torch.equal(stage.host,row['rgb'][1]):
                raise ValueError('JPEG decoder mismatch')
        same_posterior(models['joint'],previous,result['joint'])
        one['changed_readout'] = 0
        one['changed_e2e'] = int(torch.count_nonzero(result['dense']!=result['joint']))
        for m in METHODS:
            p = result[m]
            if p.dtype!=torch.uint8 or p.shape!=(5,200,200,16):
                raise ValueError('Unexpected decisions')
            values[m].append((row['token'],zlib.compress(stage.copy(p).tobytes(),1)))
        rows.append(one)
        length += 1
        del previous,result,p
        if (j+1)%40==0:
            print('Replayed',seed,j+1,flush=True)
    return values


@torch.inference_mode()
def main(opts):
    from tools.eval.bench_camera_ingest import paths,live as ingest
    if opts.out.exists():
        raise FileExistsError(opts.out)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = ingest.seg.source.build_index()
    scenes = [r['scene'] for r in records]
    pack = dict(scenes=scenes,gt_paths=[r['gt_path'] for r in records],
                has_prev=[j>0 and s==scenes[j-1] for j,s in enumerate(scenes)])
    test = live.train.ar.Windows(pack,'test')
    files = {i:paths(records[i]) for i in test.ids}
    labels,masks = live.train.score_targets(pack,test.ids)
    rows = []
    sources = {p.name:live.digest(p) for p in map(Path,
        [__file__,opt.__file__,fast.__file__,fast.full.__file__,baseline.__file__,live.__file__,fused.__file__])}
    expected = json.loads(Path('experiment_reports/v188/report.json').read_text())
    if any(sources[k]!=v for k,v in expected['sources'].items() if k in sources):
        raise ValueError('Readout differs from the tested implementation')
    out = opts.out
    with live.CameraReader() as reader,live.Writer(out/'dense',pack,test.ids) as ref, \
            live.Writer(out/'joint',pack,test.ids) as accelerated:
        for s in range(2):
            ckpt = Path('work_dirs/v150_finetune/reflect')/f'student_{s}.pt'
            meta = json.loads(ckpt.with_suffix('.json').read_text())
            if (meta['mode']!='reflect' or meta['seed']!=s or meta['sha256']!=expected['models'][s]
                    or meta['windows']!=live.digest(live.train.ar.MANIFEST)):
                raise ValueError('Unmatched replay identity')
            values = replay(test,files,reader,s,ckpt,rows)
            for name,writer in zip(METHODS,(ref,accelerated)):
                subrows = [r for r in rows if r['seed']==s]
                score = [dict(id=r['id'],hot=r['hot'],elapsed_ms=r[name+'_ms']) for r in subrows]
                print(name,s,live.summary(score),flush=True)
                writer.score(dict(meta,stream='v188',readout=name,fused=True),labels,masks,playback(values[name]))
            del values
            gc.collect()
            torch.cuda.empty_cache()
    report = dict(summary=summary(rows),rows=rows,sources=sources,gpu=torch.cuda.get_device_name())
    (out/'timing.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    live.report.run([out/m for m in METHODS],out/'summary',leave_one_out=True)
    print(report['summary'],flush=True)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v188_stream'))
    main(p.parse_args())
