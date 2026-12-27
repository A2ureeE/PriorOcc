"""Validate an entire mini training epoch, a fresh-process restart and an RGB replay."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import flash_v275 as baseline

ROOT = Path('experiment_reports')
digest = baseline.dev.digest


def require(ok,message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def timeline():
    p = ROOT/'v312/train'
    require(digest(p/'counts.npz')==read(p/'record.json')['outputs']['counts'],'Changed train reference')
    with np.load(p/'counts.npz',allow_pickle=False) as f:
        return np.flatnonzero(f['anchors']).tolist()


def expected(anchors,seed):
    # Independently reconstruct the full shuffled order across the restart.
    rng = np.random.default_rng(np.random.SeedSequence([327,seed,0]))
    return [[0,int(j)] for j in rng.permutation(anchors)]


def review(folder):
    a,b = [read(folder/k/'report.json') for k in ('open','finish')]
    inputs = read(ROOT/'v327_inputs/record.json')
    require(a['config']==b['config'] and a['total_steps']==b['total_steps']==52 and
            a['training_clips']==b['training_clips']==206 and a['start']==0 and
            a['end']==b['start']==4 and b['end']==52,'Unexpected training span')
    cfg = a['config']
    require(cfg['batch']==4 and cfg['epochs']==1 and cfg['version']=='v1.0-mini' and
            cfg['train']==inputs['train']['identity'] and cfg['validation']==inputs['test']['identity'],
            'Wrong split or batch')
    require(a['resumed'] is None and b['resumed']=={k:a['checkpoints'][-1][k] for k in
            ('state','step','next_batch')},'Lost checkpoint state')
    require(b['steps'][0]['order']==b['resumed']['next_batch'] and not b['checkpoints'][-1]['next_batch'],
            'Schedule and checkpoint disagree')
    for name,r in [('open',a),('finish',b)]:
        lines = [json.loads(v) for v in (folder/name/'training.jsonl').read_text().splitlines()]
        require(lines==r['steps'] and r['parameters']==r['optimized'] and
                r['weights']==44779392 and r['fixed_motion']==4,'Changed training report')
        for checkpoint in r['checkpoints']:
            require(checkpoint==read(folder/name/Path(checkpoint['file']).with_suffix('.json')),
                    'Checkpoint manifest changed')
    rows = a['steps']+b['steps']
    require([r['step'] for r in rows]==list(range(1,53)) and
            [len(r['order']) for r in rows]==[4]*51+[2],'Missing updates or partial batch')
    require([t for row in rows for t in row['order']]==expected(timeline(),cfg['seed']),'Changed sampling order')
    require(all(np.isfinite([v[k] for k in ('semantic','occupancy','gradient','allocated','update','wait')]).all()
                for v in rows),'Nonfinite training')
    checked = [r for r in rows if r['checked']]
    require([r['step'] for r in checked]==[1,4,5,52] and
            all([z['index'] for z in r['checked']]==[v[1] for v in r['order']] and
                sorted(r['groups'])==sorted(checked[0]['groups']) and min(r['groups'].values())>0.
                for r in checked),'Missing gradient or label checks')
    checks = [c for r in checked for c in r['checked']]
    normal = [r for r in rows if not r['checked']]
    delay = [r['wait']+r['update'] for r in normal]
    meta = dict(clips=206,unique=len(set(p[1] for row in rows for p in row['order'])),
                b4_steps=51,steps=len(rows),tensors=a['optimized'],gradient_groups=len(checked[0]['groups']),
                checked_sites=sum(r['sites'] for r in checks),differences=sum(r['errors'] for r in checks),
                allocated_mib=max(r['allocated'] for r in rows),reserved_mib=max(r['reserved'] for r in rows),
                seconds=a['elapsed']+b['elapsed'],regular_steps=len(normal),wait_mean=np.mean([r['wait'] for r in normal]),
                update_mean=np.mean([r['update'] for r in normal]),total_mean=np.mean(delay),
                total_median=np.median(delay),total_p90=np.quantile(delay,.9))
    return cfg,meta,{f"update{r['step']}":dict(update=r['step'],state=r['state'],checkpoint=r['sha256'])
                     for r in [a['checkpoints'][-1],b['checkpoints'][-1]]}


def summarize(cm):
    if cm.shape!=(5,18,18) or (cm<0).any():
        raise ValueError('Expected one 18-way confusion for each time')
    tp = np.diagonal(cm,axis1=-1,axis2=-2)
    union = cm.sum(1)+cm.sum(2)-tp
    x = 100.*tp/union.clip(min=1)
    vru = x[:,[2,6,7]].mean(1)
    mean = x[:,:17].mean(1)
    return dict(now=mean[0],future=mean[1:].mean(),two=mean[4],vru_now=vru[0],vru_future=vru[1:].mean())


def score(folder,cfg,states):
    meta = read(folder/'record.json')
    require(meta['states']==states and meta['source']==cfg['source'] and meta['package']==cfg['package'] and
            meta['replica']==cfg['replica'] and meta['training']==cfg['train'] and
            meta['validation']==cfg['validation'],'Evaluation used different inputs')
    for key,value in meta['outputs'].items():
        require(digest(folder/key)==value,'File mismatch '+key)
    for key,value in meta['inputs'].items():
        require(digest(Path(key))==value,'Source mismatch '+key)
    source = ROOT/'v321/prepared'
    table,idx,info = baseline.dev.a.load(source)
    ref = table['fitted'+str(cfg['replica'])]
    with np.load(folder/'counts.npz',allow_pickle=False) as f:
        for k in ('scenes','tokens','anchors'):
            np.testing.assert_array_equal(f[k],idx[k if k!='anchors' else 'anchor'])
        names,cm = list(f['arms']),f['cm'].astype('i8')
    require(names==['initial','update4','update52'] and cm.shape==(3,162,5,18,18) and
            (cm>=0).all() and ref.sum()==47617421,'Insufficient validation')
    np.testing.assert_array_equal(cm.sum(-1),np.broadcast_to(ref.sum(-1),cm.shape[:-1]))
    diff = int(np.abs(cm[0]-ref).sum()//2)
    require(diff<1.e-5*ref.sum(),'Unexpected difference in initial RGB replay')
    with (folder/'scores.csv').open() as csvfile:
        records = list(csv.DictReader(csvfile))
    recomputed = {}
    for split in ['all',*np.unique(idx['scenes'])]:
        keep = slice(None) if split=='all' else idx['scenes']==split
        for key,counts in zip(names,cm):
            stats = summarize(counts[keep].sum(0))
            row, = [v for v in records if v['model']==key and v['split']==split]
            np.testing.assert_allclose(list(stats.values()),[float(row[k]) for k in stats],rtol=0.,atol=1.e-9)
            if split=='all':
                recomputed[str(key)] = stats
    return dict(reference=digest(source/'counts.npz'),validation=digest(folder/'record.json'),
                count=int(ref.sum()),replay_difference=diff,scores=recomputed)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--train',type=Path,default=ROOT/'v327_training')
    p.add_argument('--eval',type=Path,default=ROOT/'v327')
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    cfg,report,checks = review(args.train)
    results = score(args.eval,cfg,checks)
    doc = dict(training=report,validation=results,script=digest(Path(__file__)),
               reports={name:digest(args.train/name/'report.json') for name in ('open','finish')})
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'record.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    print(report,results,flush=True)
