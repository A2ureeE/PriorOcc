"""Retrospective sensitivity to keeping only two of four development groups."""
from itertools import combinations
from pathlib import Path
import sys
import csv
import json
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v348 as source


def main(out):
    if out.exists():
        raise FileExistsError(out)
    records,signature = [],{}
    for split in ('train','test'):
        snapshots = []
        for seed,tag in enumerate(('v357','v357b')):
            arms,_,meta,sha = source.read(tag,split,seed)
            signature[tag+'/'+split] = sha
            if snapshots:
                for k in meta:
                    np.testing.assert_array_equal(meta[k],reference[k])
            reference = meta
            snapshots.append(arms)
        groups = meta['folds' if split=='train' else 'scenes']
        keys = np.unique(groups)
        source.require(len(keys)==4,'Expected four evaluation groups')
        models = ('m1_fit','off_fit','prior_fit','residual_fit')
        for i,j in combinations(keys,2):
            selected = (groups==i)|(groups==j)
            arrays = {m:np.stack([r[m][selected] for r in snapshots]) for m in models}
            values = {(r['model'],r['horizon']):r for r in source.scores(arrays)}
            for arm in models[2:]:
                for base in models[:2]:
                    for step in ('current','future'):
                        delta = {k:values[arm,step][k]-values[base,step][k]
                                 for k in ('miou','first','second','vru','c2','c6','c7','c9')}
                        records.append(dict(split=split,left=i,right=j,arm=arm,base=base,step=step,**delta))
    out.mkdir(parents=True)
    file = out/'halves.csv'
    with file.open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    meta = dict(sources=signature,code=source.audit.digest(Path(__file__)),
                outputs={file.name:source.audit.digest(file)})
    (out/'record.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(len(records),'paired scores, same observations reused across subsets')


if __name__=='__main__':
    main(source.ROOT/'v357_halves')
