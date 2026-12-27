"""Stack independently measured confusion matrices and audit the declared contrasts.

Replicas never vote together. Pool counts across frames per horizon first,
compute class IoUs separately for each initialization, then average the scores.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import csv
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v345 as pairing

audit = pairing.audit
require = pairing.require
ROOT = Path('experiment_reports')
SEEDS = (327,347)


def read(tag,split,seed):
    root = ROOT/tag
    _,_,sha,rows,meta,_ = pairing.read(root,split)
    for r in rows.values():
        require(r['spec']['seed']==SEEDS[seed] and r['spec']['replica']==seed,'Unexpected replica')
    file = root/split/'counts.npz'
    with np.load(file,allow_pickle=False) as f:
        arms = {str(a):c for a,c in zip(f['arms'],f['cm'])}
    return arms,rows,meta,sha


def matched(split,s):
    ours = ('v343','v343b')[s]
    theirs = ('v344_m1','v344b')[s]
    x,a,meta,h = read(ours,split,s)
    y,b,checks,k = read(theirs,split,s)
    require(set(a)==set(b),'Different folds')
    for key in a:
        pairing.equal_protocol(a[key],b[key])
    for name in meta:
        np.testing.assert_array_equal(meta[name],checks[name])
    x.update({'m1_'+name:matrix for name,matrix in y.items()})
    return x,meta,{ours:h,theirs:k}


def compare(arms,meta,pairs):
    groups = meta['folds'] if len(set(meta['folds']))>1 else meta['scenes']
    names = np.unique(groups)
    by_group = {key:np.stack([cm[:,groups==g].sum(1,dtype='i8') for g in names],1)
                for key,cm in arms.items()}
    rows = []
    for pair in pairs:
        new,old = pair.split(':')
        results = audit.compare(by_group[new],by_group[old],names)
        rows.extend(dict(new=new,base=old,**r) for r in results)
    return rows


def scores(arms):
    for label,cm in arms.items():
        totals = cm.sum(1,dtype='i8')
        ratios,union = audit.ratios(totals)
        for name,frames in [('current',[0]),('future',[1,2,3,4]),('two',[4])]:
            sample = ratios[:,frames].mean(1)
            per_class = sample.mean(0)
            a,b = sample.mean(1)
            diag = np.diagonal(totals[:,frames],axis1=-1,axis2=-2)
            # free is the 18th class, excluded from semantic mIoU.
            tp = totals[:,frames,:17,:17].sum((2,3))
            occupancy = 100.*tp/np.maximum(1,totals[:,frames].sum((2,3))-diag[:,:,17])
            yield dict(model=label,horizon=name,first=a,second=b,miou=per_class.mean(),
                       vru=per_class[[2,6,7]].mean(),geo=occupancy.mean(),
                       **{f'c{i}':v for i,v in enumerate(per_class)})


def order_check(x,meta):
    path = ROOT/'v347'
    rec = json.loads((path/'record.json').read_text())
    require(rec['config']['seed']==SEEDS[1] and rec['config']['replica']==1,'Different spatial initialization')
    names = ('counts.npz','training.jsonl')
    for key in names:
        require(audit.digest(path/key)==rec['outputs'][key],'Modified trajectory')
    with np.load(path/'counts.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(meta['tokens'],f['tokens'])
        y = f['cm'][list(f['arms']).index('update52')]
    other = x['blind'][1]
    np.testing.assert_array_equal(y.sum(-1),other.sum(-1))
    order = [json.loads(line) for line in (path/'training.jsonl').read_text().splitlines()[:52]]
    trial = json.loads((ROOT/'v343b/-1/record.json').read_text())['updates']['blind']['steps']
    require([[i for epoch,i in step['order']] for step in order]==[step['ids'] for step in trial],
            'Restart or worker count changed training order')
    per_class = audit.ratios(y.sum(0,dtype='i8'))[0]-audit.ratios(other.sum(0,dtype='i8'))[0]
    return dict(trajectory=rec['outputs']['counts.npz'],steps=len(order),
                current=float(per_class[0].mean()),future=float(per_class[1:].mean()),
                counts_l1_half=float(np.abs(y.astype('i8')-other).sum()*.5/y.sum()))


def main(args):
    require(not args.out.exists(),'New aggregate only')
    document = dict(program=audit.digest(Path(__file__)),metric=audit.digest(Path(audit.__file__)),
                    pairing=audit.digest(Path(pairing.__file__)),pairs=args.pairs,inputs={})
    summary,detail = [],[]
    for split in ('train','test'):
        observations = []
        for seed in (0,1):
            if args.trials:
                key = args.trials[seed]
                x,_,meta,sha = read(key,split,seed)
                sources = {key:sha}
            else:
                x,meta,sources = matched(split,seed)
            if observations:
                require(x.keys()==observations[0].keys(),'Different variants')
                for k in meta:
                    np.testing.assert_array_equal(meta[k],original[k])
            original = meta
            observations.append(x)
            for tag,value in sources.items():
                document['inputs'][tag+'/'+split] = value
        matrices = {k:np.stack([part[k] for part in observations]) for k in x}
        population = next(iter(matrices.values()))[0].sum(-1)
        for cm in matrices.values():
            np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(population,cm.shape[:-1]))
        if split=='test' and not args.trials:
            document['restart'] = order_check(matrices,meta)
        summary.extend(dict(split=split,**row) for row in scores(matrices))
        detail.extend(dict(version=split,**row) for row in compare(matrices,meta,args.pairs))
    args.out.mkdir(parents=True)
    for name,rows in [('scores',summary),('groups',detail)]:
        file = args.out/(name+'.csv')
        with file.open('w',newline='') as f:
            w = csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        document[name] = audit.digest(file)
    (args.out/'record.json').write_text(json.dumps(document,indent=2,allow_nan=False)+'\n')
    print('Scored',len(summary),'outcomes and',len(detail),'paired diagnostics')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trials',nargs=2)
    p.add_argument('--pairs',nargs='+',required=True)
    main(p.parse_args())
