"""Exact count of the evaluated M1-based graph and both official releases.

A state dict also contains normalisation statistics. Count those as buffers
and require explicit treatment of every key. For the evaluated graph count
the actual module parameters (including the complete 6x4 evidence tensor).
"""
from argparse import ArgumentParser
from pathlib import Path
from collections import Counter
import json
import sys
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import dev_v270 as dev

require,digest = dev.require,dev.digest
PACK = Path('experiment_reports/v270/blind-original-center/results.json')
M1 = '99f08ddb759f29adb31a6dcae088f9b159a756db56e533f3d5b65d411c75021b'
M2 = '7f9da207d04ee4216cf894a2caa05755a2da9628feb630f58593661c7ed0e0f5'


def release(path,expected):
    require(digest(path)==expected,'Mismatched release')
    weights = torch.load(path,map_location='cpu',weights_only=True)['state_dict']
    params,buffers = Counter(),Counter()
    for label,tensor in weights.items():
        group = label.split('.')[0]
        if label.endswith(('.weight','.bias')):
            params[group] += tensor.numel()
        elif label.endswith(('.running_mean','.running_var','.num_batches_tracked')):
            buffers[group] += tensor.numel()
        else:
            raise ValueError('Unaccounted tensor '+label)
    return dict(checkpoint=expected,items=len(weights),parts=dict(params),total=sum(params.values()),
                bn_buffers=dict(buffers),size_bytes=path.stat().st_size)


def count(module):
    """Uses PyTorch's duplicate removal, independent of requires_grad."""
    return sum(p.numel() for p in module.parameters())


def build(source,seed):
    rec = json.loads(PACK.read_text())
    require(rec['provenance']['source']==M1 and rec['provenance']['arm']=='blind-original-center'
            and rec['counts']==digest(PACK.parent/'counts.npz'),'Changed replay')
    r = dev.x.t.cache.ref.Reference(source)
    p = dev.classifier.load('center',device='cpu')
    h,e = dev.x.v.restore(rec['training'][str(seed)]['config'],device='cpu')
    return nn.ModuleDict(dict(flash_m1=r,student=p,history=h,evidence=e))


def composition(model):
    summary = {k:count(m) for k,m in model.items()}
    total = count(model)
    require(sum(summary.values())==total,'Shared module counted twice')
    weights = model['evidence']
    active = (weights.active[:,None]*torch.ones_like(weights.weight)).bool()
    require(weights.mode=='only_prior' and not active[:4].any() and active[4:].all(),
            'Different spatial fusion')
    # The fourth output group is free. Both enabled features are exactly
    # zero for this group, by construction of Evidence.forward.
    require(not weights.role[:,3].any() and weights.group[-1]==3,'Unexpected class taxonomy')
    active[4:,3] = False
    effective = int(active.sum())
    sub = {k:count(m) for k,m in model['flash_m1'].named_children()}
    readout = {k:p.numel() for k,p in model['history'].named_parameters()}
    require(sum(sub.values())==summary['flash_m1'] and sum(readout.values())==summary['history'],
            'Absent module')
    return dict(parts=summary,total=total,core=sub,head=readout,evidence_active=effective,
                trained_student=summary['student'],trained_readout=summary['history']+summary['evidence'],
                allocated_delta=total-summary['flash_m1'],
                fp32_delta_bytes=4*(total-summary['flash_m1']))


def main(args):
    require(not args.out.exists(),'New record required')
    torch.set_num_threads(1)
    a,b = release(args.source,M1),release(args.stereo,M2)
    model = composition(build(args.source,0))
    require(model==composition(build(args.source,1)) and model['parts']['flash_m1']==a['total'],
            'Parameters depend on seed or disagree with M1')
    ratios = {name:dict(parameters=model['total']-r['total'],
                        percent=100.*(model['total']-r['total'])/r['total'])
              for name,r in [('M1',a),('M2',b)]}
    fs = [PACK,dev.classifier.OUT,Path(__file__)]
    fs += [Path(m.__file__) for m in [dev,dev.x.v,dev.x.tr,dev.x.t.fp,dev.classifier.f,dev.x.t.cache.ref]]
    meta = dict(m1=a,m2=b,model=model,delta=ratios,sources={str(p):digest(p) for p in fs})
    args.out.write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(model['parts'],model['total'],ratios)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--stereo',type=Path,default=Path('work_dirs/flashocc-r50-4d-stereo-256x704.pth'))
    p.add_argument('--out',type=Path,default=Path('experiment_reports/v275_size.json'))
    main(p.parse_args())
