"""Pool predictions only after checking that their log was held out."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import review_v254 as old

digest,write = old.audit.digest,old.a.write
GROUPS = ('now','future','two','geo_now','vru_now','vru_future','ped_now','ped_future','car_now',
          'trailer_now','supported_now','supported_future','first','first_three','first_vru')


def one(path,expected=None):
    record = json.loads((path/'record.json').read_text())
    filename = path/'counts.npz'
    if digest(filename)!=record['counts'] or record['arm']!=path.parent.name or record['fold']!=int(path.name):
        raise ValueError('Identity changed at '+str(path))
    for name,sha in record['inputs'].items():
        if digest(Path(name))!=sha:
            raise ValueError('Changed dependency '+name)
    with np.load(filename,allow_pickle=False) as data:
        parts = dict(data)
    cm = parts.pop('cm')
    names = parts.pop('modes').tolist()
    hold = parts['positions'].tolist()
    if (record['hold']!=hold or record['train']!=sorted(set(range(242))-set(hold)) or
            record['hold_anchors']!=parts['anchor'].sum() or len(set(names))!=len(names) or
            cm.shape!=(len(names),len(hold),5,18,18) or (cm<0).any() or
            not np.array_equal(parts['first'],np.r_[True,parts['scenes'][1:]!=parts['scenes'][:-1]])):
        raise ValueError('Unexpected positions or split at '+str(path))
    counts = {name:row for name,row in zip(names,cm)}
    den = cm[0].sum(-1)
    if (not np.array_equal(cm.sum(-1),np.broadcast_to(den,cm.shape[:-1])) or
            (den[:,0].sum(-1)<=0).any() or (den[parts['anchor'],1:].sum(-1)<=0).any()
            or den[~parts['anchor'],1:].any()):
        raise ValueError('Unmatched labels at '+str(path))
    for name,data in counts.items():
        if name.endswith('-history'):
            stem = name.rsplit('-',1)[0]
            np.testing.assert_array_equal(data[parts['first']],counts[stem+'-single'][parts['first']])
            if stem.startswith('base'):
                np.testing.assert_array_equal(data,counts[stem+'-erase'])
    fold = int(path.name)
    if expected is not None:
        refpart,refden = expected[fold]
        for key in parts:
            np.testing.assert_array_equal(parts[key],refpart[key])
        np.testing.assert_array_equal(den,refden)
    return counts,(parts,den),record


def merge(path,expected=None):
    folds,proofs,trees = {},{},[]
    for k in range(4):
        folder = path/str(k)
        group,folds[k],meta = one(folder,expected)
        trees.append(group)
        proofs[k] = dict(scores=meta['counts'],full=digest(folder/'record.json'),source=meta['source'])
    if len({x['source'] for x in proofs.values()})!=1:
        raise ValueError('Different pretrained backbone')
    parts = {name:np.concatenate([folds[k][0][name] for k in range(4)]) for name in folds[0][0]}
    parts['recording'] = np.concatenate([np.full(len(folds[k][1]),k) for k in range(4)])
    if (sorted(parts['positions'].tolist())!=list(range(242)) or len(set(parts['tokens']))!=242 or
            parts['anchor'].sum()!=206 or parts['first'].sum()!=6 or len(set(parts['scenes']))!=6):
        raise ValueError('Incomplete cross-validation')
    for scene in set(parts['scenes']):
        if len(set(parts['recording'][parts['scenes']==scene]))!=1:
            raise ValueError('Partially held scene')
    combined = {name:np.concatenate([tree[name] for tree in trees]) for name in trees[0]}
    return parts,combined,folds,proofs


def splits(parts):
    yield 'all',np.ones(len(parts['positions']),bool)
    for k in range(4):
        use = parts['recording']==k
        yield f'log{k}',use
        yield f'except{k}',~use
    for scene in sorted(set(parts['scenes'])):
        yield str(scene),parts['scenes']==scene


def stats(cm,parts,use):
    values = old.stats(cm[use].astype(np.int64).sum(0))
    first = parts['first']
    three = first|np.roll(first,1)|np.roll(first,2)
    for name,mask in [('first',first),('first_three',three)]:
        total = cm[use&mask,0].astype(np.int64).sum(0)
        if not total.sum():
            raise ValueError('Empty cold start')
        tp = total.diagonal()
        iou = 100.*tp/np.maximum(total.sum(0)+total.sum(1)-tp,1)
        values[name] = iou[:17].mean()
        if name=='first':
            values['first_vru'] = iou[[2,6,7]].mean()
    return values


def aggregate(name,parts,counts):
    final = []
    methods = sorted(set(key.split('-')[0][:-1] for key in counts))
    for method in methods:
        for view in ('history','single','erase'):
            names = [key for key in counts if key.rsplit('-',1)[0][:-1]==method and key.endswith('-'+view)]
            if not names:
                continue
            for split,use in splits(parts):
                data = [stats(counts[key],parts,use) for key in names]
                mean = old.average(data)
                final.append(dict(model=name+'_'+method,view=view,split=split,seeds=len(names),**mean,
                                  spread_now=float(np.ptp([z['now'] for z in data])),
                                  spread_future=float(np.ptp([z['future'] for z in data]))))
    return final


def difference(rows,candidate,base,view='history',control='history'):
    def series(name,branch):
        return {r['split']:r for r in rows if r['model']==name and r['view']==branch}
    left,right = series(candidate,view),series(base,control)
    result = dict(model=candidate,base=base,view=view,control=control)
    for metric in GROUPS:
        def delta(key):
            return left[key][metric]-right[key][metric]
        folds = [delta('log'+str(i)) for i in range(4)]
        result[metric] = delta('all')
        result[metric+'_mean'] = float(np.mean(folds))
        result[metric+'_gains'] = sum(x>0. for x in folds)
        result[metric+'_worst'] = min(folds)
        result[metric+'_minomit'] = min(delta('except'+str(k)) for k in range(4))
    return result


def main(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    paths = sorted(p for p in args.root.iterdir() if p.is_dir())
    if args.with_base is not None:
        paths = [*sorted(p for p in args.with_base.iterdir() if p.is_dir()),*paths]
    rows,ref,metadata = [],None,{}
    for path in paths:
        parts,counts,folds,manifest = merge(path,ref)
        if ref is None:
            ref = folds
        if path.name in metadata:
            raise ValueError('Duplicate result tag')
        metadata[path.name] = manifest
        rows.extend(aggregate(path.name,parts,counts))
    table = [r for r in rows if r['split']=='all' and r['view']=='history']
    models = [r['model'] for r in table]
    if len({r['seeds'] for r in table})!=1 or len({entry['source'] for info in metadata.values()
                                                for entry in info.values()})!=1:
        raise ValueError('Mismatched seeds or camera')
    contrasts = []
    for name in models:
        for control in ('single','erase'):
            contrasts.append(difference(rows,name,name,control=control))
        for base in models:
            if name!=base:
                contrasts.append(difference(rows,name,base))
    args.out.mkdir(parents=True)
    write(args.out/'scores.csv',rows)
    write(args.out/'differences.csv',contrasts)
    meta = dict(logs={i:sorted(set(fields['scenes'])) for i,(fields,_) in ref.items()},
                records=metadata,visible=sum(int(den.sum()) for _,den in ref.values()),
                labels=242,starts=206,source=digest(Path(__file__)),stats=digest(Path(old.__file__)),
                outputs={p.name:digest(p) for p in args.out.iterdir()})
    (args.out/'checks.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    for r in table:
        print(r['model'],*[round(r[key],4) for key in ('now','future','two','vru_now','vru_future','first')])


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports/v255'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v255_audit'))
    p.add_argument('--with-base',type=Path)
    main(p.parse_args())
