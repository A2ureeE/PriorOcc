"""Attribute class gains on old development scenes with paired count checks."""
import sys
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v223 as dev, classes_v257 as classes


def collect(path,ref=None):
    tables,index,report = dev.a.load(path)
    model = dev.label(path,None)
    rows = []
    if not {'fitted0','fitted1'}.issubset(tables):
        raise ValueError('Need both seed counts')
    for split,mask in dev.splits(index):
        cm = np.stack([tables['fitted'+str(s)][mask].sum(0,dtype=np.int64) for s in range(2)])
        iou,n,tp,fp = classes.analyze(cm)
        if ref is not None:
            item = ref[model,split]
            for col,vals in [('now',iou[0]),('future',iou[1:].mean(0))]:
                np.testing.assert_allclose(vals[:17],[float(item[col+'_c'+str(c)]) for c in range(17)],
                                           rtol=0.,atol=1.e-9)
            np.testing.assert_allclose(iou[-1,:17].mean(),float(item['two']),rtol=0.,atol=1.e-9)
        for j,label in enumerate(classes.CATEGORIES):
            rows.append(dict(model=model,split=split,category=label,index=j,
                             n=n[0,j],tp=tp[0,j],fp=fp[0,j],fn=n[0,j]-tp[0,j],
                             future_n=n[1:,j].sum(),future_tp=tp[1:,j].sum(),
                             future_fp=fp[1:,j].sum(),future_fn=(n[1:,j]-tp[1:,j]).sum(),
                             now=iou[0,j],future=iou[1:,j].mean(),two=iou[4,j],
                             h1=iou[1,j],h2=iou[2,j],h3=iou[3,j]))
    return rows


def main(args):
    checks = json.loads((args.audit/'checks.json').read_text())
    source = args.audit/'paired.csv'
    if dev.digest(source)!=checks['paired'] or args.out.exists():
        raise ValueError('Audit mismatch or existing results')
    with source.open() as stream:
        records = {(r['method'],r['split']):r for r in csv.DictReader(stream) if r['mode']=='fitted'}
    data = []
    for model in sorted({k for k,_ in records}):
        verified = checks['inputs'][model]
        path = Path(verified['folder']) if model=='reference' else args.root/model
        if dev.digest(path/'results.json')!=verified['source'] or dev.digest(path/'counts.npz')!=verified['count']:
            raise ValueError('Changed underlying results')
        data.extend(collect(path,records))
    if len(data)!=len(records)*17 or not data:
        raise ValueError('Missing scenes')
    args.out.mkdir(parents=True)
    dev.a.write(args.out/'classes.csv',data)
    deps = [Path(__file__),Path(classes.__file__),Path(dev.__file__),Path(dev.a.__file__),args.audit/'checks.json']
    meta = dict(source={str(p):dev.digest(p) for p in deps},output=dev.digest(args.out/'classes.csv'))
    (args.out/'record.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(len(data),'class comparisons verified',flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('audit',type=Path)
    p.add_argument('out',type=Path)
    main(p.parse_args())
