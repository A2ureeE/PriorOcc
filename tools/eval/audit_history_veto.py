"""Paired v10.6 occupancy-only history intervention on fold 5.

Hold the full flux semantic winner fixed. In the dual occupancy gate:
full = original, ac = remove only historical B,D votes, aligned = keep
historical free and total nonfree score but distribute its nonfree score
according to the current spatial votes. Scores include the original bias.
AC is not the separately fitted 'current' head. Alignment is a diagnostic
intervention after scoring, not a deployable improvement or GT correction.

Veto = AC occupied, full free. Rescue = AC free, full occupied. 'useful'
restricts these transitions to visible GT pedestrians for which flux already
picks pedestrian. 'future' is the arithmetic mean of the four single-step
rows, including count columns. Scene 'all' pools frames before taking IoUs.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp, audit_path_motion as motion

b = fp.tr.bench
ROOT = Path('experiment_reports')
ARMS = ('plain', 'binary')
GATES = ('full', 'ac', 'aligned')
PED, FREE = 7, 17


def gate(x, head, step):
    """Original current and historical weights. Ties favor nonfree."""
    semantic = head(x,step)[:,:FREE].argmax(1)
    dual = head.occupancy
    w, bias = dual.routes[step].softmax(0),dual.bias.exp()
    raw = x[:,:4].float()
    a,b0,c,d = (raw/raw.sum(-1,keepdim=True).clamp_min(1.e-8)).unbind(1)
    wa,wb,wc,wd = a*w[0],b0*w[1],c*w[2],d*w[3]
    joint = ((wa+wb)+(wc+wd))*bias
    now = (wa+wc)*bias
    history = (wb+wd)*bias
    original = joint.argmax(1)==FREE
    current = now.argmax(1)==FREE
    # Avoid fabricating a current conditional if it is unsupported.
    mass = now[:,:FREE].sum(1)
    total = mass+history[:,:FREE].sum(1)
    peak = now[:,:FREE].amax(1)
    aligned = torch.where(mass>0, joint[:,FREE] > peak*(total/mass.clamp_min(1.e-30)), original)
    return semantic, torch.stack((original,current,aligned))


def predict(obs, head, table, step, selected):
    result = []
    for ids in torch.from_numpy(selected).split(32768):
        x = fp.query(obs,table,ids)
        s, free = gate(x,head,step)
        result.append(torch.cat((s.byte()[None],free.byte()),0))
    encoded = torch.cat(result,1).numpy()
    return encoded[0],encoded[1:].astype(bool)


def statistics(gt, semantic, free, regions):
    person = gt==PED
    candidate = semantic==PED
    full,ac,aligned = free
    veto,rescue = full & ~ac, ~full & ac
    data = dict(visible=len(gt), gt_ped=int(person.sum()),
                candidate_gt=int((person & candidate).sum()),
                veto_gt=int((veto & person).sum()),rescue_gt=int((rescue & person).sum()),
                veto_useful=int((veto & person & candidate).sum()),
                rescue_useful=int((rescue & person & candidate).sum()),
                veto_fp=int((veto & ~person & candidate).sum()),
                rescue_fp=int((rescue & ~person & candidate).sum()),
                veto_dilution=int((veto & person & candidate & ~aligned).sum()),
                changed=int((full!=ac).sum()),changed_aligned=int((full!=aligned).sum()))
    for region, sites in regions.items():
        data[region] = len(sites)
    cms = []
    for key, blank in zip(GATES,free):
        labels = np.where(blank,FREE,semantic)
        cm = np.bincount(18*gt.astype(np.int32)+labels,minlength=324).reshape(18,18)
        cms.append(cm)
        data[key+'_tp'] = int(cm[PED,PED])
        data[key+'_miss_free'] = int(cm[PED,FREE])
        data[key+'_miss_other'] = int(cm[PED,:FREE].sum()-cm[PED,PED])
        data[key+'_fp_free'] = int(cm[FREE,PED])
        data[key+'_fp_other'] = int(cm[:FREE,PED].sum()-cm[PED,PED])
        for region, sites in regions.items():
            data[key+'_'+region] = int((labels[sites]==PED).sum())
    if (data['full_miss_free']-data['ac_miss_free'] != data['veto_gt']-data['rescue_gt']
            or data['ac_tp']-data['full_tp'] != data['veto_useful']-data['rescue_useful']):
        raise AssertionError('Unpaired voxel accounting')
    return data, np.stack(cms)


def regions_for(strata, i, t, selected):
    rows = {'entered':[], 'vacated':[], 'standing':[]}
    for _,cls,status,region,sites in strata.subsets(i,t):
        if cls != PED:
            continue
        key = 'standing' if region=='target' and status=='standing' else region
        if key not in rows:
            continue
        at = np.searchsorted(selected,sites)
        if not np.array_equal(selected[at],sites):
            raise ValueError('Unscored trajectory site')
        rows[key].append(at)
    return {k:np.concatenate(v) if v else np.empty(0,np.int64) for k,v in rows.items()}


def load(arm, seed, pack):
    folder = ROOT / ('v106_'+arm)
    name = 'Real_v106_'+arm
    stem = name+'_'+str(seed)
    path = Path('work_dirs/v106_geometry') / (stem+'.pth')
    b.verify_fold(path,5)
    meta = json.loads((folder / (stem+'.json')).read_text())
    fp.check_inputs(meta,pack)
    routes = meta['routes']
    if (meta['model']!=name or meta['seed']!=seed or meta['fold']!=5 or meta['ego']!='acceleration'
            or meta['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest()
            or routes['fixed_flux']!=dict(occupancy=routes['dual'],semantic=routes['flux'])):
        raise ValueError('Unmatched fixed_flux checkpoint')
    net = b.RealV7BenchModel(name,pack['depth_w'],pack['depth_b']).eval()
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if net.requires_prior:
        raise ValueError('Only RGB student inputs allowed')
    head = fp.PathHead.restore('fixed_flux',routes['fixed_flux']).eval()
    return net,head,meta['sha256']


def archived(arm):
    out = {}
    with gzip.open(ROOT / ('v106_'+arm) / 'counts.csv.gz','rt') as f:
        reader = csv.reader(f)
        if next(reader)[6:] != [f'gt{i}_pred{j}' for i in range(18) for j in range(18)]:
            raise ValueError('Matrix order changed')
        for row in reader:
            seed,scene,a,t,method,k = row[:6]
            if method=='fixed_flux':
                key = int(seed),scene,int(a),int(t),int(k)
                if key in out:
                    raise ValueError('Duplicate reference frame')
                out[key] = np.array(row[6:],np.int64).reshape(18,18)
    return out


def scores(cm):
    tp = np.diag(cm)
    union = cm.sum(0)+cm.sum(1)-tp
    iou = 100*tp/union.clip(min=1)
    return dict(ped_iou=iou[PED],miou17=iou[:FREE].mean(),
                geo=100*cm[:FREE,:FREE].sum()/max(cm.sum()-cm[FREE,FREE],1))


def summarize(totals, counts):
    results = []
    for seed in (0,1):
        for arm in ARMS:
            for scene in sorted({key[2] for key in totals}):
                series = []
                for step in range(5):
                    key = seed,arm,scene,step
                    row = dict(totals[key])
                    for name, cm in zip((*GATES,'cuda'),counts[key]):
                        row.update({name+'_'+k:v for k,v in scores(cm).items()})
                    for name in ('ped_iou','miou17','geo'):
                        row['cpu_minus_cuda_'+name] = row['full_'+name]-row['cuda_'+name]
                    row['history_miss_net'] = row['veto_gt']-row['rescue_gt']
                    row['history_tp_net'] = row['rescue_useful']-row['veto_useful']
                    row['history_fp_net'] = row['rescue_fp']-row['veto_fp']
                    row['history_ped_pp'] = row['full_ped_iou']-row['ac_ped_iou']
                    series.append(row)
                series.append({k:sum(r[k] for r in series[1:])/4 for k in series[0]})
                for step,row in zip((0,1,2,3,4,'future'),series):
                    results.append(dict(seed=seed,arm=arm,scene=scene,step=step,**row))
    return results


@torch.inference_mode()
def run(out,threads):
    frames = out.with_name(out.stem+'_frames.csv')
    info = out.with_suffix('.json')
    if any(p.exists() for p in (frames,info,out)):
        raise FileExistsError(out)
    torch.set_num_threads(threads)
    tick = time.monotonic()
    pack = b.input_cache('work_dirs/v86_rgb.pt',mmap=True)
    _,ids = b.scene_split(pack['scenes'],5)
    scenes,anchors = fp.tr.fc.chronology(pack,ids)
    if len(ids)!=162 or len(anchors)!=138 or 'segs' in pack:
        raise ValueError('Expected paired RGB fold 5')
    times = fp.frame_times(pack)
    refs = {m:archived(m) for m in ARMS}
    totals = defaultdict(lambda:defaultdict(int))
    counts = defaultdict(lambda:np.zeros((4,18,18),np.int64))
    labels,masks,digests = {},{},{}
    strata = motion.Strata(pack,ids,labels,masks)
    with frames.open('x',newline='') as f:
        writer = None
        for seed in (0,1):
            models = {m:load(m,seed,pack) for m in ARMS}
            for m in ARMS:
                digests[m+'_'+str(seed)] = models[m][2]
            previous = {}
            for j,i in enumerate(ids):
                if j%10==0:
                    print(seed,j,round(time.monotonic()-tick,1),flush=True)
                    f.flush()
                first = not j or scenes[j]!=scenes[j-1]
                if first:
                    previous.clear()
                    start = j
                delta = np.eye(4) if first else pack['prev2cur'][i].numpy()
                if j-start>=2:
                    recent = ids[j-2:j+1]
                    delta = fp.ego_motion.extrapolate(pack['prev2cur'][recent[1:]].numpy(),
                                                       np.diff([times[v] for v in recent]),'acceleration')
                feat = pack['feats'][i]
                points = b.make_frustum_ego(pack['s2e'][i],pack['K'][i],'cpu')
                now = {m:net(feat,points)[0].softmax(-1).half().contiguous()
                       for m,(net,_,_) in models.items()}
                if first:
                    previous = {m:torch.zeros_like(x) for m,x in now.items()}
                for step in range(5 if j in anchors else 1):
                    t = ids[j+step]
                    if t not in labels:
                        with np.load(pack['gt_paths'][t],allow_pickle=False) as data:
                            labels[t] = torch.from_numpy(data['semantics'])
                            masks[t] = torch.from_numpy(data['mask_camera'].astype(bool))
                    gt = labels[t].numpy().ravel()
                    selected = np.flatnonzero(masks[t].numpy().ravel() & (gt<18))
                    regions = regions_for(strata,i,t,selected)
                    table = fp.indices(delta,step,200,200,'cpu')
                    for arm,(_,head,_) in models.items():
                        semantic,free = predict((previous[arm],now[arm]),head,table,step,selected)
                        data,cms = statistics(gt[selected],semantic,free,regions)
                        if first and (data['changed'] or data['changed_aligned']):
                            raise AssertionError('History changed a cold start')
                        ref = refs[arm].pop((seed,scenes[j],i,t,step))
                        if not np.array_equal(ref.sum(1),cms[0].sum(1)):
                            raise ValueError('Camera-visible support mismatch')
                        data.update(frames=1,cold=int(first),cold_changed=int(first)*data['changed'],
                                    cuda_cm_half_l1=int(np.abs(cms[0]-ref).sum()//2))
                        for scope in (scenes[j],'all'):
                            key = seed,arm,scope,step
                            counts[key][:3] += cms
                            counts[key][3] += ref
                            for name,value in data.items():
                                totals[key][name] += value
                        row = dict(seed=seed,arm=arm,scene=scenes[j],anchor=i,target=t,step=step,**data)
                        if writer is None:
                            writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                            writer.writeheader()
                        writer.writerow(row)
                previous = now
                labels.pop(i)
                masks.pop(i)
                strata.cache.pop(i,None)
    if any(refs.values()):
        raise ValueError('Did not replay every CUDA reference')
    rows = summarize(totals,counts)
    with out.open('x',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(device='cpu',threads=threads,seconds=time.monotonic()-tick,torch=str(torch.__version__),
                   checkpoints=digests,frames=len(ids),anchors=len(anchors),
                   cold_start='first frame per scene, verified both interventions have zero changed decisions',
                   interpretation='positive history_miss_net means more GT pedestrians blanked by history',
                   cuda_cm_half_l1='lower bound on disagreements from per-frame class counts only',
                   max_abs_cpu_minus_cuda_pp={k:max(abs(r['cpu_minus_cuda_'+k]) for r in rows if r['scene']=='all')
                                              for k in ('ped_iou','miou17','geo')})
    with info.open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(summary,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v106_history_veto.csv'))
    parser.add_argument('--threads',type=int,default=2)
    args = parser.parse_args()
    run(args.out,args.threads)
