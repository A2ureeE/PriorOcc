"""Measure release weights, class recalibration and equal temporal fitting separately."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import gc
import json
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import calibrate_v277 as bias, stream_v276 as stream, cross_v264 as mainline
from tools.eval import size_v275 as identity, audit_v211 as review
x,bank,require,digest = mainline.x,mainline.bank,mainline.require,mainline.digest
t = x.t
ARMS = ('m1clock','m1public','m1geometry','m1range','m2public','m2clock')
SCOPE = ('static','calibrated0','fitted0','no_image_history0','calibrated1','fitted1','no_image_history1')
REF = {'m1public':('v207','public'),'m1clock':('v211_temporal','static'),
       'm1geometry':('v245/base','static'),'m1range':('v270/blind-original-center','static')}


def expected(name,out):
    if name not in REF:
        return {}
    folder,tag = REF[name]
    path = Path('experiment_reports')/folder
    src = review.load(path)[0]
    now = review.load(out)[0]
    checks = {}
    pairs = [('static',tag)]
    if name in ('m1clock','m1geometry'):
        pairs += [(k,k) for k in SCOPE if k.startswith('fitted')]
    for a,b in pairs:
        c = src[b].astype(np.int64)
        m = now[a].astype(np.int64)
        np.testing.assert_array_equal(c.sum(-1),m.sum(-1))
        diff = np.abs(c-m).sum()/c.sum()
        require(diff<.001,'Did not reproduce '+folder+' '+b)
        checks[a] = float(diff)
    return checks


class NoPrior:
    """Non-informative placeholder. Both tested views ignore its semantic output."""
    def __call__(self,image,xyz):
        return xyz.new_zeros((6,17,16,44)),xyz.new_zeros((6,88,16,44))


def frames(name,model,subset,raw,checks):
    clock = 'public' if name.endswith('public') else 'lidar'
    stereo = name.startswith('m2')
    if stereo:
        camera = stream.timeline(subset,model,raw,clock)
    elif name in ('m1geometry','m1range'):
        view = mainline.View(model,NoPrior(),'same' if name=='m1geometry' else 'blind','original',False)
    for j in range(len(subset.ids)):
        if stereo:
            logits = camera.predict(j)
            if j in (0,1,2,len(subset.ids)-1) or subset.scenes[j]!=subset.scenes[j-1]:
                checks.append(camera.verify(j,logits))
        elif name in ('m1geometry','m1range'):
            logits = view(*x.c.frame(subset,j))[0]
        else:
            logits = t.observation(model,subset,j,clock)
        require(logits.shape==(200,200,16,18) and logits.dtype==torch.float32
                and torch.isfinite(logits).all(),'Bad spatial output')
        yield j,logits


@torch.no_grad()
def sample(name,model,data,raw,schedule,checks,smoke):
    temporal = {s:[] for s in t.SEEDS}
    only = {s:[] for s in t.SEEDS}
    require(data.name=='train','No development images in calibration')
    last = None
    for j,z in frames(name,model,data,raw,checks):
        row = schedule[j]
        if row.index!=j:
            raise ValueError('Nonchronological samples')
        if row.cold:
            last = None
        if row.maps is not None:
            require(j in data.anchors and last is not None,'Missing causal anchor')
            maps = row.maps.cuda().long()
            for s in t.SEEDS:
                pair,single = bias.gather(z,last,maps,row.samples[s])
                temporal[s].append(pair)
                only[s].append(single)
            if smoke and len(only[0])==4:
                break
        last = z
        if j%50==0:
            print(name,'train',j,flush=True)
    return temporal,only


@torch.inference_mode()
def score(name,model,data,raw,schedule,checks,shifts,heads,smoke):
    require(data.name=='test','Development only')
    order = list(range(4 if smoke else len(schedule)))
    counts = np.zeros((len(SCOPE),len(order),5,18,18),np.int32)
    config = {s:t.kernel.prepare(m) for s,m in heads.items()}
    last = None
    for j,z in frames(name,model,data,raw,checks):
        row = schedule[j]
        require(row.index==j,'Changed development order')
        now = z.softmax(-1).half().contiguous()
        pair = (now if row.cold else last,now)
        results = [bias.static(z,row.pose)]
        for s in t.SEEDS:
            calibrated = bias.static(z,row.pose,shifts[s])
            full = t.kernel.predict(pair,row.pose,config[s],first=row.cold)
            single = t.kernel.predict((now,now),row.pose,config[s],first=True)
            if row.cold:
                require(torch.equal(full,single),'Cold-start inconsistency')
            results.extend([calibrated,full,single])
        counts[:,j] = bank.count(results,row)
        last = now
        if j==order[-1]:
            break
        if j%50==0:
            print(name,'test',j,flush=True)
    return counts,order


def run(args,name,data,raw,train,valid,src):
    source = args.stereo if name.startswith('m2') else args.source
    signature = identity.M2 if name.startswith('m2') else identity.M1
    require(digest(source)==signature,'Release signature mismatch')
    start = time.monotonic()
    model = (stream.stereo.Stereo(source).eval().cuda().requires_grad_(False)
             if name.startswith('m2') else x.backbone(source))
    checks = {'train':[],'test':[]}
    temporal,only = sample(name,model,data['train'],raw,train,checks['train'],args.smoke)
    records,heads,shifts = {},{},{}
    for s in t.SEEDS:
        shifts[s],b = bias.calibrate(only.pop(s),s,args.smoke)
        heads[s],h = t.fitted(temporal.pop(s),s,args.smoke)
        records[s] = dict(current_only=b,temporal=h)
    print(name,'fit',round(time.monotonic()-start,1),flush=True)
    tally,order = score(name,model,data['test'],raw,valid,checks['test'],shifts,heads,args.smoke)
    out = args.out/name
    out.mkdir(parents=True)
    metrics = x.c.summarize(out,tally,data['test'],order,SCOPE)
    x.c.reference_support(out,SCOPE)
    result = dict(arm=name,source=signature,smoke=args.smoke,inputs=src,training=records,checks=checks,
                  counts=digest(out/'counts.npz'),metrics=metrics,seconds=time.monotonic()-start)
    record = out/'results.json'
    record.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if not args.smoke:
        result['replay'] = expected(name,out)
        record.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(name,'done',round(result['seconds'],1),*[round(r['now'],4) for r in metrics.values()],flush=True)


def main(args):
    require(not args.out.exists() and len(set(args.arms))==len(args.arms),'New run only')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    data,gt = x.c.observations()
    raw = stream.metadata(args.root,data) if any(k.startswith('m2') for k in args.arms) else None
    train = bank.prepare_train(data['train'],gt['train'],range(242),t.SEEDS)
    valid = bank.prepare_eval(data['test'],gt['test'],range(162))
    modules = [x.c,bank,x,t,t.train,t.w,t.fp.tr,t.kernel,t.space,t.cache,t.cache.ref,mainline,
               mainline.visual,stream,stream.stereo,bias,identity]
    files = [Path(x.__file__) for x in modules]+[Path(__file__),t.cache.REPORT,
              t.cache.table.ROOT/'geometry.json',t.cache.table.CAMERA_META]
    if raw is not None:
        files += [args.root/'v1.0-mini'/(k+'.json') for k in
                  ('sensor','ego_pose','calibrated_sensor','sample','sample_data')]
    src = {str(p):digest(p) for p in files}
    for name in args.arms:
        run(args,name,data,raw,train,valid,src)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--stereo',type=Path,default=Path('work_dirs/flashocc-r50-4d-stereo-256x704.pth'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
