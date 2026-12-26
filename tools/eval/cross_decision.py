"""Test the predeclared v129 gate/class swaps on the shared development fold."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp
from tools.eval.mini_scores import Writer
from tools.eval import report_priorocc_joint as report

ARMS = ('ci','ic','agree')


def cross(independent,coupled):
    keys = ('model','seed','fold','sha256','train_scenes','calibration','ego','epochs','samples','train_anchors')
    if any(independent[k]!=coupled[k] for k in keys) or independent['decision']!='independent' or coupled['decision']!='coupled':
        raise ValueError('Expected matched readouts on the identical seed and weights')
    a,b = (data['routes']['fixed_flux'] for data in (independent,coupled))
    ci = dict(occupancy=b['occupancy'],semantic=a['semantic'])
    ic = dict(occupancy=a['occupancy'],semantic=b['semantic'])
    return dict(ii=a,cc=b,ci=ci,ic=ic)


def fill(ii,ci,cc):
    """Keep every independent occupied prediction. A new one needs agreement."""
    return np.where((ii==17)&(ci==cc),ci,ii)


@torch.no_grad()
def predictions(net,pack,val,scenes,mode,options):
    from tools.eval.path_kernel import prepare,predict
    heads = {key:prepare(fp.PathHead.restore('fixed_flux',route).cuda().eval()) for key,route in options.items()}
    for j,obs,motion in fp.observations(net,pack,val,'acceleration'):
        first = j==0 or scenes[j]!=scenes[j-1]
        values = {key:predict(obs,motion,cfg,first=first).cpu().numpy() for key,cfg in heads.items()}
        y = fill(**values) if mode=='agree' else values[mode]
        yield j,Path(pack['gt_paths'][val[j]]).parent.name,y


def run(out):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,train,val,labels,masks = fp.tr.bench.load_mini('work_dirs/v86_rgb.pt',5)
    scenes,_ = fp.tr.fc.chronology(pack,val)
    base = Path('experiment_reports/v116')
    out.mkdir(parents=True,exist_ok=False)
    for mode in ARMS:
        with Writer(out/mode,pack,val) as writer:
            for sd in (0,1):
                path = Path('work_dirs/v109_geometry')/f'Real_v109_both_{sd}.pth'
                fp.tr.bench.verify_fold(path,5)
                entries = [base/key/(path.stem+'.json') for key in ('independent','coupled')]
                both = [json.loads(f.read_text()) for f in entries]
                heads = cross(*both)
                meta = dict(both[0])
                fp.check_inputs(meta,pack)
                if (meta['model']!='Real_v109_both' or meta['seed']!=sd or meta['ego']!='acceleration' or
                       meta['sha256']!=sha256(path.read_bytes()).hexdigest() or
                       set(meta['train_scenes'])!={pack['scenes'][i] for i in train}):
                    raise ValueError('Spatial origin mismatch')
                for key in ('all_modes_train_s','training_rule_sha256','loss_history'):
                    meta.pop(key,None)
                meta.update(decision=mode,sources={p.parent.name:sha256(p.read_bytes()).hexdigest() for p in entries})
                if mode=='agree':
                    select = {k:heads[k] for k in ('ii','ci','cc')}
                    meta.pop('routes')
                    meta['analysis_only'] = select
                else:
                    select = {mode:heads[mode]}
                    meta['routes'] = dict(fixed_flux=heads[mode])
                net = fp.tr.bench.RealV7BenchModel(meta['model'],pack['depth_w'],pack['depth_b'])
                net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
                net.cuda().eval()
                writer.score(meta,labels,masks,predictions(net,pack,val,scenes,mode,select),
                             'agreement' if mode=='agree' else 'fixed_flux')
    report.run([base/'independent',base/'coupled',*(out/key for key in ARMS)],
               out/'summary',leave_one_out=True)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v132'))
    args = ap.parse_args()
    run(args.out)
