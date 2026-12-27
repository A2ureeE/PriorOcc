"""Independent checks following the strict RGB replay comparison.

Keep the original tolerance and its failure in the report. A separate test
isolates the projection and compares each reader against an identical reader.
"""
from pathlib import Path
from argparse import ArgumentParser
import csv
import json
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v327 as audit

ROOT,digest,read,require = audit.ROOT,audit.digest,audit.read,audit.require


def run():
    folder,paired = ROOT/'v327',ROOT/'v327_recheck'
    cfg,training,states = audit.review(ROOT/'v327_training')
    log = read(folder/'record.json')
    repeat = read(paired/'record.json')
    require(log['states']==states and all(log[k]==cfg[k] for k in ('package','replica','source','validation')) and
            log['training']==cfg['train'],'Mismatched training and validation')
    for file in (log['inputs'],repeat['code']):
        for key,sha in file.items():
            require(digest(Path(key))==sha,'Changed source '+key)
    for key,sha in log['outputs'].items():
        require(digest(folder/key)==sha,'Changed scores '+key)
    ref = ROOT/'v321/prepared'
    original,frames,_ = audit.baseline.dev.a.load(ref)
    require(digest(ref/'counts.npz')==repeat['staged'] and digest(folder/'counts.npz')==repeat['original'] and
            digest(paired/'counts.npz')==repeat['counts'],'Different inputs between replay checks')
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        cm = f['cm'].astype('i8')
        names = f['arms'].tolist()
        for k in ('tokens','scenes','anchors'):
            np.testing.assert_array_equal(f[k],frames['anchor' if k=='anchors' else k])
    require(names==['initial','update4','update52'] and cm.shape==(3,162,5,18,18) and
            cm.min()>=0 and int(cm[0].sum())==47617421,'Incomplete replay')
    other = original['fitted0']
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(other.sum(-1),cm.shape[:-1]))
    with np.load(paired/'counts.npz',allow_pickle=False) as f:
        np.testing.assert_array_equal(f['recorded_raw'],cm[0])
        np.testing.assert_array_equal(f['recorded_staged'],other)
        np.testing.assert_array_equal(f['raw'],f['locked'])
        require(f['different'].shape==(6,162,5) and not f['different'][2].any() and
                repeat['inputs_verified']==972 and repeat['weights_verified']>0 and
                all(z['inputs']==0 for z in repeat['diagnostics'].values()),'Unexplained locked difference')
        for k in ('raw','staged','repeat'):
            np.testing.assert_array_equal(f[k].sum(-1),other.sum(-1))
        def difference(k,h):
            return int(np.abs(f[k].astype('i8')-f[h]).sum()//2)
        reruns = dict(raw=difference('raw','recorded_raw'),staged=difference('staged','recorded_staged'),
                      staged_pair=difference('staged','repeat'))
    diff = int(np.abs(cm[0]-other).sum()//2)
    require(diff==repeat['comparisons']['recorded_raw_recorded_staged']['minimum'],'Recount failed')
    values = {}
    with (folder/'scores.csv').open() as file:
        table = list(csv.DictReader(file))
    for k in ['all',*np.unique(frames['scenes'])]:
        mask = slice(None) if k=='all' else frames['scenes']==k
        for arm,c in zip(names,cm):
            want = audit.summarize(c[mask].sum(0))
            row, = [r for r in table if r['model']==arm and r['split']==k]
            np.testing.assert_allclose(list(want.values()),[float(row[t]) for t in want],rtol=0.,atol=1.e-9)
            if k=='all':
                values[arm] = want
    return dict(training=training,results=values,strict_replay_pass=bool(diff/other.sum()<1.e-5),
                strict_tolerance=1.e-5,minimum=diff,denominator=int(other.sum()),repeated_reader=reruns,
                controlled_labels=int(162*5*640000),controlled_changes=0,
                files={str(p):digest(p) for p in [Path(__file__).resolve().relative_to(Path.cwd()),folder/'record.json',
                       paired/'record.json',*(ROOT/'v327_training'/n/'report.json' for n in ('open','finish'))]})


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    report = run()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'record.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)
