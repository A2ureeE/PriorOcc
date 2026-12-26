"""Full-grid label equivalence, accuracy and synchronized latency for shared voting."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp, path_kernel as simple, consensus_kernel as fused
from tools.eval import report_priorocc_joint as report
from tools.eval.cross_decision import cross
from tools.eval.mini_scores import Writer
from tools.eval.export_rgb_windows import digest


def decode(which,pair,motion,first,tables,combined):
    if which in tables:
        return simple.predict(pair,motion,tables[which],first=first)
    if which=='separate':
        ii,ci,cc = [simple.predict(pair,motion,tables[k],first=first) for k in ('ii','ci','cc')]
        return torch.where((ii==17)&(ci==cc),ci,ii)
    return fused.predict(pair,motion,combined,first=first,policy=which)


@torch.no_grad()
def replay(model,pack,val,scenes,tables,method,seed,rows):
    combined = fused.combine(tables['ii'],tables['cc'])
    raw = fp.observations(model,pack,val,'acceleration')
    age = 0
    for j,pair,motion in raw:
        first = not j or scenes[j]!=scenes[j-1]
        age = 0 if first else age+1
        order = ('ci','union','agree','skip','separate') if method=='skip' else ('union',)
        shift = (j+seed)%len(order)
        out,elapsed = {},{}
        for key in order[shift:]+order[:shift]:
            torch.cuda.synchronize()
            begin = time.perf_counter()
            out[key] = decode(key,pair,motion,first,tables,combined)
            torch.cuda.synchronize()
            elapsed[key] = (time.perf_counter()-begin)*1000.
        if method=='skip':
            ii = decode('ii',pair,motion,first,tables,combined)
            union = torch.where(ii==17,out['ci'],ii)
            diffs = {}
            for k in ('union','agree','skip'):
                expected = union if k=='union' else out['separate']
                diffs[k] = (out[k]!=expected).flatten(1).sum(1).tolist()
            rows.append(dict(seed=seed,frame=val[j],hot=age>=2,timing=elapsed,disagreements=diffs))
        answer = out[method].cpu().numpy()
        yield j,Path(pack['gt_paths'][val[j]]).parent.name,answer


def summary(rows):
    if len({(r['seed'],r['frame']) for r in rows})!=len(rows) or len(rows)!=324:
        raise ValueError('Expected both full replays')
    times = defaultdict(list)
    diffs = defaultdict(list)
    for row in rows:
        if row['hot']:
            for key,t in row['timing'].items():
                times[key].append(t)
        for key,count in row['disagreements'].items():
            diffs[key].append(count)
    if set(times)!={'ci','union','agree','skip','separate'} or any(len(v)!=308 for v in times.values()):
        raise ValueError('Missing measurements')
    return dict(n_labels=len(rows)*5*200*200*16,
                differences={key:np.sum(v,axis=0).tolist() for key,v in diffs.items()},
                ms={key:dict(n=len(v),median=np.median(v),p90=np.percentile(v,90),mean=np.mean(v))
                    for key,v in times.items()})


def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    bench = fp.tr.bench
    pack,train,val,labels,masks = bench.load_mini('work_dirs/v86_rgb.pt',5)
    scenes,_ = fp.tr.fc.chronology(pack,val)
    base = Path('experiment_reports/v116')
    args.out.mkdir(parents=True,exist_ok=False)
    rows = []
    for method in ('skip','union'):
        with Writer(args.out/method,pack,val) as writer:
            for seed in (0,1):
                file = Path('work_dirs/v109_geometry')/f'Real_v109_both_{seed}.pth'
                bench.verify_fold(file,5)
                entries = [base/key/(file.stem+'.json') for key in ('independent','coupled')]
                source = [json.loads(f.read_text()) for f in entries]
                heads = cross(*source)
                meta = dict(source[0])
                fp.check_inputs(meta,pack)
                if (meta['model']!='Real_v109_both' or meta['seed']!=seed or
                        meta['sha256']!=digest(file) or meta['ego']!='acceleration' or
                        set(meta['train_scenes'])!={pack['scenes'][i] for i in train}):
                    raise ValueError('Mismatched spatial model')
                tables = {k:simple.prepare(fp.PathHead.restore('fixed_flux',heads[k]).cuda().eval())
                          for k in ('ii','ci','cc')}
                for key in ('all_modes_train_s','training_rule_sha256','loss_history','routes'):
                    meta.pop(key,None)
                meta.update(decision=method,records={k:heads[k] for k in ('ii','cc')},
                       sources={p.parent.name:digest(p) for p in entries},kernel=digest(Path(fused.__file__)))
                model = bench.RealV7BenchModel(meta['model'],pack['depth_w'],pack['depth_b'])
                model.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                model.cuda().eval()
                iterator = replay(model,pack,val,scenes,tables,method,seed,rows)
                writer.score(meta,labels,masks,iterator,method)
    ref = base.parent/'v132'
    report.run([base/'independent',ref/'ci',ref/'agree',args.out/'skip',args.out/'union'],
               args.out/'summary',leave_one_out=True)
    output = dict(summary(rows),device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    print(output,flush=True)
    with (args.out/'timing.json').open('x') as f:
        json.dump(dict(output,records=rows),f,indent=2,allow_nan=False)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v139'))
    run(ap.parse_args())
