"""Paired readout, omission and matched-training comparisons without loading any images."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import csv
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v338 as audit


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def equal_protocol(a,b):
    keys = ('seed','replica','fold','scope','train','val','batch','lr','decay')
    for name in keys:
        require(a['spec'][name]==b['spec'][name],'Unequal protocol '+name)
    for name in ('direct','blind'):
        left,right = (r['updates'][name] for r in (a,b))
        require([s['ids'] for s in left['steps']]==[s['ids'] for s in right['steps']],'Different order')
        if name=='blind':
            require(left['parameters']==right['parameters']==19820192,'Different spatial update')
    common = ('projects/priorocc31/factorization.py','projects/priorocc31/prevalence.py',
              'projects/priorocc31/paired.py','projects/priorocc31/sequence.py','tools/eval/train_v330.py')
    for name in common:
        require(a['spec']['code'][name]==b['spec']['code'][name],'Changed training method')
    return len(a['updates']['blind']['steps'])


def read(root,name):
    parent = root/name
    row = json.loads((parent/'record.json').read_text())
    fields = {}
    for k,h in row['parts'].items():
        src = root/k/'record.json'
        require(audit.digest(src)==h,'Modified fold')
        item = json.loads(src.read_text())
        require(audit.digest(src.with_name('counts.npz'))==item['outputs']['counts.npz'],'Changed fold counts')
        fields[k] = item
    arms,names,sha = audit.open_trial(parent)
    with np.load(parent/'counts.npz',allow_pickle=False) as f:
        info = {k:f[k] for k in ('tokens','scenes','folds','anchors')}
        cm = f['cm']
        for k in fields:
            with np.load(root/k/'counts.npz',allow_pickle=False) as g:
                np.testing.assert_array_equal(f['arms'],g['arms'])
                np.testing.assert_array_equal(cm[:,g['indices']],g['cm'])
                np.testing.assert_array_equal(f['tokens'][g['indices']],g['tokens'])
    return arms,names,sha,fields,info,cm[0].sum(-1)


def verify_repeat(main,repeat):
    left,right = (p/'0' for p in (main,repeat))
    a,b = (json.loads((q/'record.json').read_text()) for q in (left,right))
    require(a['spec']==b['spec'],'Unmatched repeated fold')
    rows = {}
    with np.load(left/'counts.npz',allow_pickle=False) as f,np.load(right/'counts.npz',allow_pickle=False) as g:
        for key in ('indices','tokens','arms'):
            np.testing.assert_array_equal(f[key],g[key])
        np.testing.assert_array_equal(f['cm'].sum(-1),g['cm'].sum(-1))
        for tag,c,d in zip(f['arms'],f['cm'],g['cm']):
            value = audit.ratios(c.astype('i8').sum(0))[0]-audit.ratios(d.astype('i8').sum(0))[0]
            rows[str(tag)] = dict(current=float(value[0].mean()),future=float(value[1:].mean()))
    return dict(first=audit.digest(left/'record.json'),repeat=audit.digest(right/'record.json'),changes=rows)


def main(args):
    require(not args.out.exists(),'New directory required')
    sources = dict(code=audit.digest(Path(__file__)),metric=audit.digest(Path(audit.__file__)))
    if args.repeat:
        sources['repeat'] = verify_repeat(args.prior,args.repeat)
    rows = []
    for name in ('train','test'):
        a,groups,ha,records,info,counts = read(args.prior,name)
        b,other,hb,matched,meta,population = read(args.control,name)
        np.testing.assert_array_equal(groups,other)
        np.testing.assert_array_equal(counts,population)
        for k in info:
            np.testing.assert_array_equal(info[k],meta[k])
        require(set(records)==set(matched),'Unpaired logs')
        steps = {k:equal_protocol(records[k],matched[k]) for k in records}
        sources[name] = dict(prior=ha,native=hb,steps=steps)
        for suffix in ('','_fit'):
            def add(contrast,c,d):
                for entry in audit.compare(c,d,groups):
                    rows.append(dict(version=name,new=contrast+suffix,base='paired',**entry))
            def arm(x,tag):
                return x[tag+suffix]
            for tag in ('initial','direct','blind'):
                add(tag,arm(a,tag),arm(b,tag))
            add('front',arm(a,'blind'),arm(a,'blind_raw'))
            add('without',arm(a,'blind_raw'),arm(b,'blind'))
            for network,values in [('ours',a),('m1',b)]:
                add(network+'_update',arm(values,'blind'),arm(values,'initial'))
                add(network+'_profile',arm(values,'blind'),arm(values,'direct'))
                print(name,network,suffix or 'old',np.round([r['miou'] for r in rows[-36:] if r['metric']=='pooled'],3))
    args.out.mkdir(parents=True)
    file = args.out/'groups.csv'
    with file.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources['groups'] = audit.digest(file)
    (args.out/'record.json').write_text(json.dumps(sources,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--prior',type=Path,default=Path('experiment_reports/v343'))
    p.add_argument('--control',type=Path,default=Path('experiment_reports/v344_m1'))
    p.add_argument('--repeat',type=Path)
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
