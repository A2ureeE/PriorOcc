"""Reconcile a portable run with the first predeclared native trial, after scoring."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import shutil

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v348 as paired

require,digest = paired.require,paired.audit.digest


def main(args):
    root = paired.ROOT
    info = json.loads((args.fitted/'record.json').read_text())
    spatial = json.loads((args.training/'report.json').read_text())
    cfg = spatial['config']
    require(cfg==info['spatial']['config'] and cfg['model']=='m1' and cfg['batch']==4 and
            cfg['version']=='v1.0-mini' and cfg['epochs']==1 and cfg['seed']==327 and cfg['replica']==0
            and spatial['log']==digest(args.training/'training.jsonl'),'Wrong training run')
    exported = info['export']['source']
    saved = spatial['checkpoints'][-1]
    require(exported['checkpoint']==saved['sha256'] and exported['state']==saved['state'] and
            saved['step']==52 and saved['next_batch']==[],'Different checkpoint')
    for name,sha in info['outputs'].items():
        require(digest(args.fitted/name)==sha,'Portable output changed')
    original = root/'v344_m1/-1/record.json'
    reference = json.loads(original.read_text())
    archive,rows,meta,sha = paired.read('v350','test',0)
    row = next(iter(rows.values()))
    require(row['spec']['sources']['m1']['record']==digest(original) and
            all(cfg[k]==reference['spec'][k] for k in ('seed','replica','train','val','lr','decay','batch')),
            'Wrong native reference')
    order = [json.loads(r) for r in (args.training/'training.jsonl').read_text().splitlines()]
    require([[i for e,i in r['order']] for r in order]==[r['ids'] for r in reference['updates']['blind']['steps']]
            and [len(r['order']) for r in order]==[4]*51+[2] and len(order)==52,'Wrong sample order')
    require(info['temporal']['data']['counts']==row['spec']['scope']['labels'] and
            info['temporal']['fit']['size']==156 and len(info['temporal']['fit']['losses'])==6,
            'Temporal supervision changed')
    with np.load(args.fitted/'counts.npz',allow_pickle=False) as f:
        for k in ('tokens','scenes','anchors'):
            np.testing.assert_array_equal(f[k],meta[k])
        cm = f['cm'][0].astype('i8')
    matched = archive['prior_fit'].astype('i8')
    np.testing.assert_array_equal(cm.sum(-1),matched.sum(-1))
    def scores(x):
        s = paired.audit.ratios(x.sum(0))[0].mean(1)
        return np.array([s[0],s[1:].mean(),s[4]])
    original_metrics,metrics = scores(matched),scores(cm)
    delta = metrics-original_metrics
    difference = float(np.abs(cm-matched).sum()*.5/cm.sum())
    result = dict(original=original_metrics.tolist(),portable=metrics.tolist(),delta=delta.tolist(),
                  l1_half=difference,order=len(order),peak=spatial['peak'],reserved=max(p['reserved'] for p in order),
                  temporal_peak=info['peak_mib'],data=info['temporal']['data'],reference=sha,
                  reference_spatial=digest(original),inputs=digest(args.fitted/'record.json'),code=digest(Path(__file__)))
    print('difference',delta,difference,result['reserved'])
    require(abs(delta[:2]).max()<.05 and difference<.003,'Unexplained discrepancy')
    args.out.mkdir(parents=True)
    for p in ('report.json','training.jsonl'):
        shutil.copyfile(args.training/p,args.out/p)
    (args.out/'record.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--training',type=Path,default=Path('work_dirs/v355'))
    p.add_argument('--fitted',type=Path,default=paired.ROOT/'v355')
    p.add_argument('--out',type=Path,default=paired.ROOT/'v355_review')
    main(p.parse_args())
