"""Independent count-level check against the aligned lightweight student.

This compares pipelines with different initialization/capacity. It cannot
establish an advantage for any individual architectural change.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import csv
import gzip
import json
import numpy as np


def load(folder):
    report = json.loads((folder/'results.json').read_text())
    p = folder/'counts.npz'
    if report['smoke'] or report['counts']!=sha256(p.read_bytes()).hexdigest():
        raise ValueError('Expected a closed full comparison')
    with np.load(p,allow_pickle=False) as handle:
        data = dict(handle)
    cm = data.pop('cm')
    if (cm.shape!=(len(data['modes']),162,5,18,18) or (cm<0).any()
            or data['anchor'].sum()!=138 or len(set(data['tokens']))!=162
            or len(set(data['scenes']))!=4 or not np.array_equal(data['positions'],np.arange(162))
            or (cm[:,~data['anchor'],1:].sum()!=0)
            or not np.array_equal(cm.sum(-1),np.broadcast_to(cm[0].sum(-1),cm.shape[:-1]))):
        raise ValueError('Incomplete counts or inconsistent denominators')
    return {str(k):row for k,row in zip(data.pop('modes'),cm)},data,report


def reference(folder,data):
    pos = {i:j for j,i in enumerate(data['indices'])}
    rows = np.zeros((2,162,5,18,18),np.int32)
    seen = set()
    with gzip.open(folder/'counts.csv.gz','rt') as f:
        reader = csv.reader(f)
        next(reader)
        for s,scene,i,t,method,k,*parts in reader:
            j = pos[int(i)]
            key = int(s),j,int(k)
            if (key in seen or method!='fixed_flux' or int(t)!=data['indices'][j+int(k)] or
                    scene!=data['scenes'][j] or (int(k) and not data['anchor'][j])):
                raise ValueError('Duplicate, wrong frame or mismatched method')
            rows[key] = np.array(parts,dtype=np.int32).reshape(18,18)
            seen.add(key)
    if len(seen)!=1428:
        raise ValueError('Missing frame')
    return rows


def calculate(cm):
    tot = cm.astype(np.int64)
    hit = tot.diagonal(axis1=-2,axis2=-1)
    count = tot.sum(-1)+tot.sum(-2)-hit
    classes = 100.*hit[...,:17]/count[...,:17].clip(min=1)
    geometry = 100.*tot[...,:17,:17].sum((-2,-1))/(tot.sum((-2,-1))-tot[...,17,17]).clip(min=1)
    current,future = classes[0],classes[1:].mean(0)
    moving = [2,3,4,5,6,7,9,10]
    return dict(now=current.mean(),future=future.mean(),two=classes[-1].mean(),
                geo_now=geometry[0],geo_future=geometry[1:].mean(),
                dynamic_now=current[moving].mean(),dynamic_future=future[moving].mean(),
                ped_now=current[7],ped_future=future[7],car_now=current[4],car_future=future[4],
                bike_now=current[2],bike_future=future[2],road_now=current[11],road_future=future[11])


def write(path,rows):
    with path.open('x') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(root,out):
    temporal,index,meta = load(root/'v211_temporal')
    single,old,report = load(root/'v207')
    if set(index)!=set(old) or any(not np.array_equal(index[k],old[k]) for k in index):
        raise ValueError('Per-frame identities changed')
    students = reference(root/'v196/cubic_bgr',index)
    if not (meta['source']==report['checkpoint']['checkpoint'] and meta['camera_clock']=='lidar'
            and meta['train_anchors']==206 and report['anchors']==138):
        raise ValueError('Unexpected archive identity')
    all_counts = {**single,**temporal,'cubic0':students[0],'cubic1':students[1]}
    denoms = students[0].sum(-1)
    if not all(np.array_equal(x.sum(-1),denoms) for x in all_counts.values()):
        raise ValueError('Truth changed')
    # Half-L1 on prediction histograms is a lower bound on hard-label changes.
    diffs = np.abs(single['lidar'].astype(np.int64)-temporal['static']).sum((0,2,3))//2
    rows,contrasts = [],[]
    scenes = index['scenes']
    groups = [('all',np.ones(len(scenes),bool))]
    for s in dict.fromkeys(scenes.tolist()):
        groups.extend([(s,scenes==s),('except_'+s,scenes!=s)])
    for scene,mask in groups:
        values = {}
        for mode,cm in all_counts.items():
            score = calculate(cm[mask].sum(0))
            if scene=='all' and mode in single.keys()|temporal.keys():
                info = report['scores'][mode] if mode in single else meta['results'][mode]
                np.testing.assert_allclose([score['now'],score['future'],score['two']],
                    [info['now'],info['static_future_mean'],info['static_two_seconds']],rtol=0,atol=1.e-10)
            rows.append(dict(scene=scene,mode=mode,**score))
            values[mode] = score
        for s in ('0','1'):
            fit = values['fitted'+s]
            for key,r in [('history','no_image_history'+s),('calibrated','static'),
                          ('vs_cubic','cubic'+s),('refit','transfer'+s)]:
                contrasts.append(dict(scene=scene,contrast=key,seed=int(s),
                                      **{k:fit[k]-values[r][k] for k in fit}))
    out.mkdir(parents=True,exist_ok=False)
    write(out/'scores.csv',rows)
    write(out/'paired.csv',contrasts)
    doc = dict(checked=len(rows),contrast_rows=len(contrasts),counts=len(all_counts)*(162+138*4),
               camera_visible_by_step=denoms.sum((0,2)).tolist(),
               min_differences_fp32_cpu_cuda=diffs.tolist(),program=sha256(Path(__file__).read_bytes()).hexdigest(),
               inputs={key:sha256((root/key).read_bytes()).hexdigest() for key in
                        ('v207/counts.npz','v211_temporal/counts.npz','v196/cubic_bgr/counts.csv.gz')})
    (out/'audit.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    for key in ('history','calibrated','vs_cubic','refit'):
        for part in ('all','except_'):
            block = [c for c in contrasts if c['contrast']==key and c['scene'].startswith(part)]
            print(key,part,[(round(min(r[k] for r in block),4),round(max(r[k] for r in block),4))
                            for k in ('now','future','two')])


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v211_check'))
    args = p.parse_args()
    main(args.root,args.out)
