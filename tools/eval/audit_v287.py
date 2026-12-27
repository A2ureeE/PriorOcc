"""Independent recount of paired scene and boundary effects, after inference."""
from pathlib import Path
import sys
import json
import numpy as np
from argparse import ArgumentParser

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v280 as a

dev = a.dev


def read(root,name):
    rpt = json.loads((root/'record.json').read_text())
    n,anchors,baseline = {'train':(242,206,'v285'),'test':(162,138,'v285dev')}[name]
    if rpt['name']!=name or rpt['frames']!=n or rpt['smoke']:
        raise ValueError('Unexpected development partition')
    for key,sha in rpt['inputs'].items():
        if dev.digest(Path(key))!=sha:
            raise ValueError('Source mismatch '+key)
    archives = {}
    for key,sha in rpt['outputs'].items():
        path = root/(key+'.npz')
        if dev.digest(path)!=sha:
            raise ValueError('Scores changed')
        with np.load(path,allow_pickle=False) as f:
            archives[key] = dict(f)
    data = archives['counts']
    arms = list(data['arms'])
    ref = Path('experiment_reports')/baseline
    if (not arms or arms!=rpt['arms'] or len(arms)!=len(set(arms)) or len(set(data['tokens']))!=n
            or int(data['anchors'].sum())!=anchors or data['cm'].shape!=(len(arms),2,n,5,18,18)):
        raise ValueError('Incomplete counts')
    if dev.digest(ref/'counts.npz')!=json.loads((ref/'record.json').read_text())['outputs']['counts']:
        raise ValueError('Reference changed')
    with np.load(ref/'counts.npz',allow_pickle=False) as f:
        for k in ['positions','scenes','tokens','anchors','folds']:
            np.testing.assert_array_equal(f[k],data[k])
        base = f['cm'][list(f['arms']).index(rpt.get('baseline','still'))]
        current = data['cm']
        np.testing.assert_array_equal(current.sum(-1),np.broadcast_to(base.sum(-1),current.shape[:-1]))
        if np.abs(current[0].astype('i8')-base).sum()/2/base.sum()>1.e-5 or (current<0).any():
            raise ValueError('Replay did not reproduce the original outputs')
    if 'boundary' in archives:
        border = archives['boundary']
        if list(border['arms'])!=arms or list(border['borders'])!=['single','same','empty_edge','class_edge','both']:
            raise ValueError('Unrecognized boundary classes')
        v = border['cm']
        np.testing.assert_array_equal(v.sum(3),current[:,:,:,0])
        np.testing.assert_array_equal(v.sum(-1),np.broadcast_to(v[0,0].sum(-1),v.shape[:-1]))
        changed,gain,error = np.moveaxis(border['change'],-1,0)
        if (changed>v.sum((-1,-2))).any() or (changed<gain+error).any() or changed[0].any():
            raise ValueError('Incorrect change population')
        right = v.diagonal(axis1=-2,axis2=-1).sum(-1)
        np.testing.assert_array_equal(right-right[0:1],gain-error)
    return archives


def border_scores(info,source):
    rows = []
    for i,model in enumerate(info['arms']):
        for k,group in enumerate(source['borders']):
            cm = source['cm'][i,:,:,k].mean(0).sum(0)
            changed,gain,error = source['change'][i,:,:,k].mean(0).sum(0)
            hit = cm.diagonal()
            fg = cm[:17,:17]
            rows.append(dict(model=model,group=group,n=int(cm.sum()),changed=changed,gain=gain,
                             error=error,net=gain-error,correct=hit.sum(),
                             occupied_hit=fg.sum(),miss=cm[:17,17].sum(),false_alarm=cm[17,:17].sum(),
                             different_class=fg.sum()-fg.trace(),vru=hit[[2,6,7]].sum(),
                             ground=hit[11:15].sum(),bus=hit[3],car=hit[4]))
    return rows


def run(root,name,out):
    data = read(root,name)
    info = data['counts']
    summary,details,seeds = [],[],[]
    if out.exists():
        raise FileExistsError(out)
    for i,arm in enumerate(info['arms']):
        for key,use in (a.splits(info) if name=='train' else dev.splits(info)):
            cm = info['cm'][i][:,use].astype('i8').sum(1)
            row,lines = a.collect(arm,key,cm)
            summary.append(row)
            if not key.startswith('except'):
                details.extend(lines)
            if key=='all':
                print(name,arm,*[round(row[k],5) for k in ('now','future','vru_now','vru_future','two')])
                for s,counts in enumerate(cm):
                    stats,_ = a.collect(arm,key,counts[None])
                    seeds.append(dict(seed=s,**stats))
    out.mkdir(parents=True)
    for file,rows in [('scores',summary),('classes',details),('seeds',seeds)]:
        dev.a.write(out/(file+'.csv'),rows)
    if 'boundary' in data:
        dev.a.write(out/'borders.csv',border_scores(info,data['boundary']))
    files = [Path(__file__),root/'record.json']+[Path(m.__file__) for m in (a,a.ref,a.classes,dev,dev.a)]
    record = dict(inputs={str(p):dev.digest(p) for p in files},tables={p.name:dev.digest(p) for p in out.iterdir()})
    (out/'checks.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('experiment_reports/v287'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v287_audit'))
    p.add_argument('--names',nargs='+',choices=['train','test'],default=['train','test'])
    args = p.parse_args()
    for k in args.names:
        run(args.root/k,k,args.out/k)
