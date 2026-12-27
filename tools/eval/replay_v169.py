"""Score held-out camera streams one CPU student at a time, recording both ends of a track.

The learned operating point sees only camera predictions and past motion. The
separate budget control is a diagnostic on the visible evaluation support.
"""
from argparse import ArgumentParser
from collections import Counter,defaultdict
import csv
import gzip
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_swap_v144 as base


GATES = ('natural','fixed','budget')
REGIONS = ('target','entered','vacated')
MODELS = {'reflect':'v150','paired':'v165','unpaired':'v165'}
CM = tuple(f'gt{i}_pred{j}' for i in range(18) for j in range(18))
META = ('scene','anchor','target_frame','step')
INSTANCE = (*META,'track','cls','status','static','gate_wins_x2','class_wins_x2','mean_order_x2',
            *[v for region in REGIONS for v in [
                region,*[f'{region}_{gate}_{field}' for gate in GATES for field in ('hit','occupied')]]])


def top_budget(ratios,count):
    """Largest scores first; the earliest voxel indices break exact ties."""
    if ratios.ndim!=1 or not 0<=count<=len(ratios) or not np.isfinite(ratios).all():
        raise ValueError('Expected finite scalar scores and a valid visible budget')
    if not count:
        return np.zeros(len(ratios),dtype=bool)
    pivot = np.partition(ratios,len(ratios)-count)[len(ratios)-count]
    chosen = ratios>pivot
    chosen[np.flatnonzero(ratios==pivot)[:count-chosen.sum()]] = True
    return chosen


def twice_auc(pos,neg):
    """Count twice the positive/negative score-order wins, ties count once."""
    a,b = np.asarray(pos),np.asarray(neg)
    if not (a.ndim==b.ndim==1 and a.size and b.size and np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('AUC needs valid scores on both sides')
    b = np.sort(b)
    return int(np.searchsorted(b,a,'left').sum()+np.searchsorted(b,a,'right').sum())


def stationary(prior,box,visible):
    return bool(visible and prior is not None and box['status'] in ('standing','parked','stopped')
                and prior['status']==box['status']
                and np.linalg.norm(np.subtract(prior['translation'],box['translation']))<=.2)


def query(fp,head,pair,table,valid,k,bias,budget):
    """Read all three operating points from the same spatial observations."""
    natural,fixed,labels,ratios,scores = [],[],[],[],[]
    checks = 0
    for v in torch.from_numpy(valid).split(16384):
        votes = fp.query(pair,table,v)
        s,g = head(votes,k),head.occupancy(votes,k)
        h = (g if budget is None else
             torch.func.functional_call(head.occupancy,{'bias':bias},(votes,k)))
        active = g.argmax(-1)!=17
        label = s[:,:17].argmax(-1)
        ref = head.decide(votes[::257],k)
        if not torch.equal(label[::257].masked_fill(~active[::257],17),ref):
            raise ValueError('Natural output disagrees with PathHead')
        checks += len(ref)
        natural.append(active.numpy())
        fixed.append((h.argmax(-1)!=17).numpy())
        labels.append(label.byte().numpy())
        tiny = torch.finfo(g.dtype).tiny
        ratio = g[:,:17].amax(1).double()/g[:,17].double().clamp_min(tiny)
        ratios.append(ratio.numpy())
        # The log-ratio differences and AUC within one track cancel both
        # intercepts. Evaluate in float64 to avoid cancellation in the log.
        q = s[:,[4,7,17]].double().clamp_min(tiny).log()
        p = g[:,[4,7,17]].double().clamp_min(tiny).log()
        score = .5*((p[:,:2]-p[:,2:])+(q[:,:2]-q[:,2:]))
        scores.append(score.numpy())
    live,held,semantic,ratio,score = [np.concatenate(x) for x in (natural,fixed,labels,ratios,scores)]
    if not (np.isfinite(score).all() and np.array_equal(live,ratio>=1.)):
        raise ValueError('Invalid gate score')
    mask = top_budget(ratio,int(live.sum()) if budget is None else budget)
    if budget is None and not (np.array_equal(mask,live) and np.array_equal(held,live)):
        raise ValueError('Reference control departs from natural mask')
    pred = {g:np.where(m,semantic,np.uint8(17)) for g,m in zip(GATES,(live,held,mask))}
    return pred,ratio,score,checks


def rows(strata,scene,i,t,k,valid,pred,ratio,score,support):
    grouped = defaultdict(dict)
    duplicates = Counter()
    for token,c,status,kind,idx in strata.subsets(i,t):
        v = np.searchsorted(valid,idx)
        if not np.array_equal(valid[v],idx) or kind in grouped[token,c,status]:
            raise ValueError('Bad target index or duplicate region')
        grouped[token,c,status][kind] = v
        if kind=='vacated':
            duplicates.update(idx.tolist())
    out = []
    for (token,c,status),parts in sorted(grouped.items()):
        static = int(stationary(strata.box[i].get(token),strata.box[t][token],token in strata.tracks(i)))
        wins = (-1,-1,-1)
        if 'entered' in parts and 'vacated' in parts:
            a,b = parts['entered'],parts['vacated']
            x = score[:,int(c==7)]
            d = x[a].mean()-x[b].mean()
            wins = (twice_auc(ratio[a],ratio[b]),twice_auc(x[a],x[b]),1+int(np.sign(d)))
        record = [scene,i,t,k,token,c,status,static,*wins]
        support.update(str(record[:8]).encode())
        for region in REGIONS:
            selected = parts.get(region,np.empty(0,np.int64))
            support.update(len(selected).to_bytes(8,'little'))
            support.update(valid[selected].astype('<i8',copy=False).tobytes())
            record.append(len(selected))
            for gate in GATES:
                values = pred[gate][selected]
                record.extend((int((values==c).sum()),int((values!=17).sum())))
        out.append(record)
    return out,sum(v for v in duplicates.values() if v>1)


def checkpoint(mode,seed):
    folder = Path('work_dirs')/(MODELS[mode]+'_finetune')/mode
    p = folder/f'student_{seed}.pt'
    meta = json.loads(p.with_suffix('.json').read_text())
    expected = dict(model='Real_v96_both',seed=seed,mode=mode,fold=5,train_anchors=206,
                    ego='acceleration',epochs=6,batch=4,samples=4096,teacher=None,
                    temporal_objective='independent',use_history=True,windows=base.digest(base.MANIFEST))
    if (any(meta[key]!=val for key,val in expected.items())
        or meta['train_scenes']!=['scene-'+s for s in ('0061','0655','0757','1077','1094','1100')]
        or meta['sha256']!=base.digest(p) or meta['details']['experiment']!=MODELS[mode]
        or [(x['epoch'],x['actual_samples'],x['batches']) for x in meta['training']]
           !=[(k,206,52) for k in range(1,7)]):
        raise ValueError('Checkpoint and six-epoch history do not match the registered setup')
    if mode!='reflect':
        src = json.loads(Path('experiment_reports/v165_audit/manifest.json').read_text())
        if meta['details']['pair_sha256']!=src['run']['pair_sha256']:
            raise ValueError('Mismatched training pair identity')
    return torch.load(p,map_location='cpu',weights_only=True,mmap=True),meta


def control(root,meta,seed):
    src = root/f'reflect_{seed}'
    info = json.loads((src/'run.json').read_text())
    state,reference = checkpoint('reflect',seed)
    for key in ('spatial_origin','route_origin','backbone_origin','windows','initial_lr'):
        if meta[key]!=reference[key]:
            raise ValueError('Mismatched '+key)
    path = src/'counts.csv.gz'
    if info['sha256']!=reference['sha256'] or info['counts_sha256']!=base.digest(path):
        raise ValueError('Reference frame budget source does not match')
    quotas = {}
    with gzip.open(path,'rt',newline='') as f:
        for r in csv.DictReader(f):
            if r['gate']=='natural':
                key = (r['scene'],int(r['anchor']),int(r['target_frame']),int(r['step']))
                if key in quotas:
                    raise ValueError('Duplicate frame')
                quotas[key] = int(r['occupied'])
    if len(quotas)!=714:
        raise ValueError('Incomplete reference replay')
    return state['head.occupancy.bias'].clone(),quotas,info


def gz(path,cols,items):
    with gzip.GzipFile(filename=str(path),mode='xb',compresslevel=5,mtime=0) as raw, \
            io.TextIOWrapper(raw,newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(cols)
        for row in items:
            if len(row)!=len(cols):
                raise ValueError('Unexpected schema')
            w.writerow(row)


@torch.inference_mode()
def run(root,mode,seed):
    from tools.eval import rgb_archive as ar
    from tools.eval.audit_path_motion import Strata
    out = root/f'{mode}_{seed}'
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    pack,groups,ids,files,entries = base.load_split()
    manifest = json.loads(base.MANIFEST.read_text())
    for record in manifest['shards']:
        if record['phase']=='test':
            if base.digest(ar.ROOT/record['name'])!=record['sha256']:
                raise ValueError('Changed RGB shard')
    strata = Strata(pack,ids,{},{})
    state,meta = checkpoint(mode,seed)
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    bias,quotas,other = (control(root,meta,seed) if mode!='reflect' else
                         (model.head.occupancy.bias,None,None))
    support = sha256()
    checks = collisions = 0
    records,instances = [],[]
    coverage = Counter()
    for duo in groups:
        for seq in duo:
            scene = pack['scenes'][seq[0]]
            prev = None
            for j,i in enumerate(seq):
                row = base.window(i,entries,files)
                if bool(row['image_valid'][0])!=(prev is not None) or bool(row['gaps'][0]>0)!=(j>=2):
                    raise ValueError('Incorrect scene reset or ego history')
                feat = model.encoder(ar.adapter.normalize_views(row['rgb'][None,-1],'cpu'))
                pts = ar.adapter.frustum(row['s2e'][None,-1],row['K'][None,-1],'cpu')
                now = model.spatial.forward_frame(feat,None,pts)[0][0]
                now = now.float().softmax(-1).half().contiguous()
                pair = (torch.zeros_like(now) if prev is None else prev,now)
                motion = (ar.fp.ego_motion.extrapolate(row['prev2cur'].numpy(),row['gaps'].numpy(),'acceleration')
                          if j>=2 else row['prev2cur'][-1].numpy())
                del feat,pts,row
                # Truth is first used to select the scoring support, after
                # predicting the spatial posterior and the ego transform.
                for k,(t,gt,visible) in enumerate(base.load_targets(
                        files,base.targets(seq,j),strata.labels,strata.masks)):
                    valid = np.flatnonzero(visible & (gt<18))
                    key = (scene,i,t,k)
                    support.update(str(key).encode())
                    support.update(valid.astype('<i8',copy=False).tobytes())
                    support.update(gt[valid].tobytes())
                    table = ar.fp.indices(motion,k,200,200,'cpu')
                    quota = None if quotas is None else quotas.pop(key)
                    pred,ratio,score,n = query(ar.fp,model.head,pair,table,valid,k,bias,quota)
                    checks += n
                    ref = gt[valid].astype(np.int32)*18
                    for gate,p in pred.items():
                        cm = np.bincount(ref+p,minlength=324)
                        records.append([*key,gate,int((p!=17).sum()),*cm])
                    extra,overlap = rows(strata,scene,i,t,k,valid,pred,ratio,score,support)
                    instances.extend(extra)
                    collisions += overlap
                    coverage[k] += 1
                prev = now
                strata.labels.pop(i)
                strata.masks.pop(i)
                del pair
                if (j+1)%8==0:
                    base.release_memory()
                if (j+1)%10==0:
                    print(mode,seed,scene,j+1,round(time.monotonic()-start,2),
                          round(base.memory_mib(),1),flush=True)
            strata.cache.clear()
    if (quotas or [coverage[i] for i in range(5)]!=[162,138,138,138,138] or
            (other is not None and other['support_sha256']!=support.hexdigest())):
        raise ValueError('Wrong number of frames or mismatched support')
    out.mkdir(exist_ok=False,parents=True)
    gz(out/'counts.csv.gz',(*META,'gate','occupied',*CM),records)
    gz(out/'instances.csv.gz',INSTANCE,instances)
    def relative(h):
        return (h.bias-h.bias[17]).tolist()
    report = dict(mode=mode,seed=seed,sha256=meta['sha256'],windows=meta['windows'],
            pair_sha256=meta['details'].get('pair_sha256'),script=base.digest(Path(__file__)),
            coverage=dict(coverage),rows=len(instances),support_sha256=support.hexdigest(),
            counts_sha256=base.digest(out/'counts.csv.gz'),instances_sha256=base.digest(out/'instances.csv.gz'),
            collisions=collisions,checks=checks,gate_bias_relative_free=relative(model.head.occupancy),
            flux_bias_relative_free=relative(model.head),operating_thresholds=np.exp(
                -np.asarray(relative(model.head.occupancy))[:17]).tolist(),
            semantic_routes=model.head.routes.softmax(1).tolist(),
            occupancy_routes=model.head.occupancy.routes.softmax(1).tolist(),
            seconds=time.monotonic()-start,peak_mib=base.memory_mib(),
            threads=torch.get_num_threads(),torch=str(torch.__version__))
    print(mode,seed,'summary',checks,len(instances),support.hexdigest(),report['seconds'],flush=True)
    (out/'run.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--mode',choices=tuple(MODELS),required=True)
    cli.add_argument('--seed',type=int,choices=(0,1),required=True)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v169'))
    args = cli.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES')!='-1':
        raise ValueError('Use a single CPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(args.root,args.mode,args.seed)
