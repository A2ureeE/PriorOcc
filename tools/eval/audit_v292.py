"""Audit one-frame 3D predictions with no time classifier, partial volumes or motion."""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
import sys
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v280 as group, audit_v211 as csv

ROOT = Path('experiment_reports')


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(arm,split,matrix):
    cm = matrix.astype('i8')
    if cm.shape!=(18,18) or (cm<0).any() or cm.sum()==0:
        raise ValueError('Bad confusion matrix')
    truth = cm.sum(1)
    hit = cm.diagonal()
    false = cm.sum(0)-hit
    union = truth+false
    iou = 100.*hit[:17]/union[:17].clip(min=1)
    geo = 100.*cm[:17,:17].sum()/max(1,cm.sum()-cm[17,17])
    stat = dict(model=arm,split=split,now=iou.mean(),vru_now=iou[[2,6,7]].mean(),geo_now=geo,
                live_now=iou[union[:17]>0].mean(),no_trailer_now=np.delete(iou,9).mean(),
                occupied=int(cm[:17,:17].sum()),miss=int(cm[:17,17].sum()),ghost=int(cm[17,:17].sum()),
                mismatch=int(cm[:17,:17].sum()-hit[:17].sum()),positions=int(cm.sum()),
                union_classes=int((union[:17]>0).sum()),gt_classes=int((truth[:17]>0).sum()))
    entries = [dict(model=arm,split=split,category=category,index=j,n=truth[j],
                    tp=hit[j],fp=false[j],fn=truth[j]-hit[j],now=iou[j],
                    from_free=cm[17,j],to_free=cm[j,17])
               for j,category in enumerate(group.classes.CATEGORIES)]
    return stat,entries


def verify(root,name):
    info = json.loads((root/'record.json').read_text())
    n = {'train':242,'test':162}[name]
    if (info['name']!=name or info['smoke'] or info['frames']!=n or
            digest(root/'counts.npz')!=info['hash']):
        raise ValueError('Incomplete experiment')
    for k,v in info['inputs'].items():
        if digest(Path(k))!=v:
            raise ValueError('Source changed '+k)
    with np.load(root/'counts.npz',allow_pickle=False) as f:
        values = dict(f)
    arms = info['arms']
    cm = values['cm']
    if (arms!=list(values['arms']) or len(set(arms))!=len(arms) or arms[0]!='base'
            or cm.shape!=(len(arms),n,18,18) or (cm<0).any() or len(set(values['tokens']))!=n):
        raise ValueError('Incorrect order or missing frames')
    prev = ROOT/'v290'/name
    if digest(prev/'counts.npz')!=json.loads((prev/'record.json').read_text())['outputs']['counts']:
        raise ValueError('Prior support changed')
    with np.load(prev/'counts.npz',allow_pickle=False) as f:
        for k in ('folds','scenes','positions','tokens'):
            np.testing.assert_array_equal(values[k],f[k])
        truth = f['cm'][0,0,:,0].sum(-1)
        np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(truth,cm.shape[:-1]))
    checks = {}
    if name=='test':
        path = ROOT/'v270/blind-original-center'
        old,idx,_ = csv.load(path)
        np.testing.assert_array_equal(idx['tokens'],values['tokens'])
        other = old['static'][:,0]
        np.testing.assert_array_equal(other.sum(-1),cm[0].sum(-1))
        checks['minimum'] = int(np.abs(cm[0].astype('i8')-other).sum()//2)
        if checks['minimum']/cm[0].sum()>1.e-5:
            raise ValueError('Earlier one-frame visual predictions changed')
    if 'energy' in values:
        e = values['energy']
        if e.shape!=(n,5+len(arms)) or (e<0).any() or not np.isfinite(e).all() or e[:,5].any():
            raise ValueError('Invalid correction energy')
        s = e.sum(0)
        checks.update(sites=int(s[1]),excluded=int(s[2]),fraction=float(s[3]/s[4]),
                      relative=dict(zip(arms,np.sqrt(s[5:]/s[0]).tolist())))
    return values,checks


def run(root,name,dest):
    if dest.exists():
        raise FileExistsError(dest)
    data,checks = verify(root,name)
    rows,labels = [],[]
    for key,select in (group.splits(data) if name=='train' else group.dev.splits(data)):
        for i,tag in enumerate(data['arms']):
            row,details = summarize(tag,key,data['cm'][i,select].sum(0))
            rows.append(row)
            if not key.startswith('except'):
                labels.extend(details)
            if key=='all':
                print(name,tag,*[round(row[k],5) for k in ('now','vru_now','geo_now','no_trailer_now')])
    dest.mkdir(parents=True)
    csv.write(dest/'scores.csv',rows)
    csv.write(dest/'classes.csv',labels)
    sources = [Path(m.__file__) for m in (group,group.dev,csv,group.classes)]
    sources += [Path(__file__),root/'record.json',ROOT/'v290'/name/'record.json']
    if name=='test':
        sources += [ROOT/'v270/blind-original-center/results.json']
    report = dict(checks=checks,inputs={str(p):digest(p) for p in sources},
                  tables={p.name:digest(p) for p in dest.iterdir()})
    (dest/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--root',type=Path,default=ROOT/'v292')
    parser.add_argument('--out',type=Path,default=ROOT/'v292_audit')
    parser.add_argument('--names',nargs='+',default=['train','test'],choices=['train','test'])
    args = parser.parse_args()
    for name in args.names:
        run(args.root/name,name,args.out/name)
