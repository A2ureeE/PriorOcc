"""Disentangle pooled IoU gains from class and scene support effects with paired counts."""
from pathlib import Path
from argparse import ArgumentParser
import csv
import hashlib
import json
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_trial(folder):
    path = folder/'counts.npz'
    manifest = json.loads((folder/'record.json').read_text())
    outputs = manifest['outputs']
    if digest(path)!=outputs.get('counts.npz',outputs.get('counts')):
        raise ValueError('Counts file changed')
    with np.load(path,allow_pickle=False) as f:
        arms = list(f['arms'])
        cm = f['cm'].astype(np.float64)
        if cm.ndim==5:
            cm = cm[:,None]
        scenes = f['folds'] if 'folds' in f.files and len(set(f['folds']))>1 else f['scenes']
        if cm.shape!=(len(arms),cm.shape[1],len(scenes),5,18,18):
            raise ValueError('Incorrect counts shape')
        np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(cm[0,0].sum(-1),cm.shape[:-1]))
        names = np.unique(scenes)
        counts = np.stack([cm[:,:,scenes==g].sum(2) for g in names],axis=2)
    return dict(zip(arms,counts)),names,digest(path)


def ratios(cm):
    good = np.diagonal(cm,axis1=-2,axis2=-1)[...,:17]
    union = cm.sum(-1)[...,:17]+cm.sum(-2)[...,:17]-good
    return 100.*good/np.maximum(union,1.),union


def delta(new,old):
    return ratios(new.sum(1))[0]-ratios(old.sum(1))[0]


def mean_split(new,old):
    # r x g x t x c. Work separately for each trained replica and horizon.
    a,u = ratios(new)
    b,v = ratios(old)
    p = u/np.maximum(u.sum(1,keepdims=True),1.)
    q = v/np.maximum(v.sum(1,keepdims=True),1.)
    value = ((p+q)*.5*(a-b)).sum(1)
    weight = ((a+b)*.5*(p-q)).sum(1)
    all_values = delta(new,old)
    np.testing.assert_allclose(all_values,value+weight,atol=1.e-10)
    return {'pooled':all_values,'equal':(a-b).mean(1),'within':value,'weight':weight}


def compare(new,old,names):
    rows = []
    changes = mean_split(new,old)
    group = ratios(new)[0]-ratios(old)[0]
    for g,name in enumerate(names):
        changes['only_'+str(name)] = group[:,g]
        keep = np.arange(len(names))!=g
        changes['drop_'+str(name)] = delta(new[:,keep],old[:,keep])
    for when,ix in (('current',slice(0,1)),('future',slice(1,5)),('two',slice(4,5))):
        for tag,all_values in changes.items():
            values = all_values[:,ix].mean((0,1))
            row = dict(horizon=when,metric=tag,miou=values.mean(),vru=values[[2,6,7]].mean(),
                       no_trailer=np.delete(values,9).mean(),no_trailer_cone=np.delete(values,[8,9]).mean(),
                       min_leave_one_class_out=min(np.delete(values,j).mean() for j in range(17)),
                       improved_classes=int((values>0).sum()))
            row.update({f'c{k}':v for k,v in enumerate(values)})
            rows.append(row)
    return rows


def main(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    report = {}
    rows = []
    for entry in args.pairs:
        tag,plus,minus = entry.split(':')
        data,names,sha = open_trial(Path('experiment_reports')/tag)
        values = compare(data[plus],data[minus],names)
        rows.extend(dict(version=tag,new=plus,base=minus,**r) for r in values)
        report[tag] = sha
        print(entry,[(row['metric'],round(row['miou'],4)) for row in values[:4]],flush=True)
    args.out.mkdir(parents=True)
    output = args.out/'groups.csv'
    with output.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    record = dict(sources=report,pairs=args.pairs,code=digest(Path(__file__)),counts=digest(output))
    (args.out/'record.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--pairs',nargs='+',required=True)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args())
