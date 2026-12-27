"""Recompute supervised diagnostics from frozen predictions and check the unmodified controls."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import architecture_v183 as lab
from tools.eval.replay_v169 import CM

NAMES = ('others','barrier','bicycle','bus','car','construction','motorcycle','pedestrian',
         'cone','trailer','truck','road','other_flat','sidewalk','terrain','manmade','vegetation')
MOVING = [2,3,4,5,6,7,9,10]


def ratio(a,b):
    return float(100*a/max(1,b))


def score(cm):
    if cm.shape!=(18,18) or cm.dtype.kind not in 'iu' or (cm<0).any():
        raise ValueError('Expect nonnegative integer confusion counts')
    true = cm.sum(1)[:17]
    predicted = cm.sum(0)[:17]
    hit = cm.diagonal()[:17]
    iou = 100*hit/np.maximum(1,true+predicted-hit)
    occupied = cm[:17,:17].sum()
    return {'mIoU':float(iou.mean()),'dynamic8':float(iou[MOVING].mean()),
            'geo':ratio(occupied,true.sum()+predicted.sum()-occupied),
            'classification_when_detected':ratio(hit.sum(),occupied),
            'correct_pct':ratio(hit.sum(),true.sum()),
            'wrong_pct':ratio(occupied-hit.sum(),true.sum()),
            'missed_pct':ratio(true.sum()-occupied,true.sum()),
            'false_occupied_pct':ratio(predicted.sum()-occupied,max(1,cm[17].sum())),
            **dict(zip(NAMES,map(float,iou)))}


def read(path):
    with gzip.open(path,'rt',newline='') as file:
        yield from csv.DictReader(file)


def save(file,data):
    if not data:
        raise ValueError('No data')
    with file.open('x',newline='') as dest:
        writer = csv.DictWriter(dest,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def verify(rows,step):
    if set(rows)!=({'actual','fix_class','fix_mask'}|({'true_pose'} if step else set())):
        raise ValueError('Missing intervention')
    orig = rows['actual']
    if not all(np.array_equal(v.sum(1),orig.sum(1)) for v in rows.values()):
        raise ValueError('Changed visible target counts')
    classes,mask = rows['fix_class'],rows['fix_mask']
    if (not np.array_equal(orig[17],classes[17]) or not np.array_equal(orig[:,17],classes[:,17])
            or classes[:17,:17].sum()!=np.trace(classes[:17,:17]) or
            mask[:17,17].sum()+mask[17,:17].sum()!=0 or
            (mask[:17,:17]<orig[:17,:17]).any()):
        raise ValueError('Unexpected change in uncorrected predictions')


def assemble(root,seed):
    folder = root/f'seed_{seed}'
    meta = json.loads((folder/'identity.json').read_text())
    if meta['seed']!=seed or meta['matched']!=714 or any(
            lab.base.digest(folder/f)!=value for f,value in meta['files'].items()):
        raise ValueError('Stale report')
    tables = defaultdict(dict)
    for row in read(folder/'diagnostics.csv.gz'):
        key = (row['scene'],int(row['anchor']),int(row['target_frame']),int(row['step']))
        name = row['intervention']
        if name in tables[key]:
            raise ValueError('Repeated frame measurement')
        tables[key][name] = np.array([int(row[k]) for k in CM]).reshape(18,18)
    if len(tables)!=714:
        raise ValueError('Missing frames')
    groups = defaultdict(lambda:np.zeros((18,18),np.int64))
    for (scene,anchor,target,step),entries in tables.items():
        verify(entries,step)
        for mode,matrix in entries.items():
            for region in ('all',scene):
                groups[region,step,mode] += matrix
    agg = [dict(seed=seed,scene=scene,step=str(k),mode=m,**score(cm))
           for (scene,k,m),cm in sorted(groups.items())]
    agg.extend(means(agg,'step','future',('seed','scene','mode'),4,lambda x:x['step']!='0'))
    outputs = [agg]
    for branch,cols in (('rays',lab.SITES),('entrants',lab.ACCESS)):
        acc = defaultdict(lambda:np.zeros(len(cols),np.int64))
        for row in read(folder/(branch+'.csv.gz')):
            counts = np.array([int(row[k]) for k in cols])
            if (counts<0).any() or (counts>counts[0]).any():
                raise ValueError('Invalid coverage count')
            c = NAMES[int(row['class'])]
            if branch=='rays' and not (counts[4]<=counts[2]<=counts[1] and
                    counts[4]<=counts[5]<=counts[6] and counts[2]<=counts[3]):
                raise ValueError('Invalid spatial inclusion')
            for region in ('all',row['scene']):
                for name in (c,'all'):
                    acc[region,int(row.get('step',0)),name] += counts
        result = []
        for (scene,k,c),counts in sorted(acc.items()):
            if branch=='rays':
                matrix = groups[scene,0,'actual'][:17]
                expected = matrix.sum() if c=='all' else matrix[NAMES.index(c)].sum()
                hits = np.trace(matrix) if c=='all' else matrix[NAMES.index(c),NAMES.index(c)]
                if counts[0]!=expected or counts[cols.index('correct')]!=hits:
                    raise ValueError('Spatial class counts do not reproduce matrix')
            if counts[0]:
                result.append(dict(seed=seed,scene=scene,step=str(k),cls=c,n=int(counts[0]),
                              **{key:ratio(value,counts[0]) for key,value in zip(cols[1:],counts[1:])}))
        outputs.append(result)
    return outputs


def means(data,field,tag,rest,size,include=lambda row:True):
    group = defaultdict(list)
    for row in data:
        if include(row):
            group[tuple(row[k] for k in rest)].append(row)
    results = []
    for key,rows in group.items():
        if len(rows)!=size or len({r[field] for r in rows})!=size:
            raise ValueError('Mismatched seeds or times')
        values = {}
        for item in rows[0]:
            if item==field:
                values[item] = tag
            elif item in rest or item=='n':
                if len({v[item] for v in rows})!=1:
                    raise ValueError('Support mismatch')
                values[item] = rows[0][item]
            else:
                values[item] = sum(float(v[item]) for v in rows)/size
        results.append(values)
    return results


def report(root,out,seeds):
    items = [assemble(root,s) for s in seeds]
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    for rows,name in zip(zip(*items),('scores','rays','entrants')):
        data = [row for frame in rows for row in frame]
        if len(seeds)==2:
            data += means(data,'seed','mean',('scene','step','mode' if name=='scores' else 'cls'),2)
        save(out/f'{name}.csv',data)
        print(name,len(data))
        if name=='scores':
            for row in data:
                if row['scene']=='all' and row['seed']==('mean' if len(seeds)>1 else seeds[0]) and (
                        row['step'] in ('0','future','4')):
                    print(row['step'],row['mode'],*(round(row[k],4) for k in ('mIoU','dynamic8','geo','car','pedestrian')))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('experiment_reports/v183'))
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--seed',type=int,choices=(0,1))
    args = cli.parse_args()
    report(args.root,args.out,(0,1) if args.seed is None else (args.seed,))
