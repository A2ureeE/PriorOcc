"""Measure direct effects on score gradients on the first fitting window per scene."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_matched_student as matched, protocol_v160 as policy


def check(q,task,original,protected):
    out = {'sites':len(q)}
    g = policy.rays.tangent(q,task)
    out['task_sq'] = float(g.double().square().sum())
    for name,trial in [('local',original),('protect',protected)]:
        amended = policy.rays.tangent(q,trial)
        delta = amended-g
        residual = delta-policy.allowed(delta)
        vehicle = delta[:,policy.VEHICLE]
        gap = vehicle-vehicle.mean(1,keepdim=True)
        out.update({name+'_sq':float(delta.double().square().sum()),
                    name+'_protected_sq':float(residual.double().square().sum()),
                    name+'_vehicle_sq':float(gap.double().square().sum()),
                    name+'_max_gap':float((vehicle.amax(1)-vehicle.amin(1)).amax()),
                    name+'_norm_error':float((amended.norm(dim=1)-g.norm(dim=1)).abs().max()),
                    name+'_edited':int((delta.norm(dim=1)>1.e-6*g.norm(dim=1)).sum())})
    return out


def run(output):
    torch.set_num_threads(1)
    train = matched.train
    pack,origin,data,_ = matched.load_data()
    policy.attach(data,pack)
    ids = {}
    for i in data.ids:
        ids.setdefault(pack['scenes'][i],i)
    if len(ids)!=6:
        raise ValueError('Training scenes required')
    rows = []
    for seed in (0,1):
        ck,route,config = origin[seed]
        net = policy.Student(train.BASE_MODEL,train.ar.BACKBONE,samples=train.SAMPLES)
        source = torch.load(ck,map_location='cpu',weights_only=True)
        net.head.load_state_dict(train.fp.PathHead.restore('fixed_flux',config['routes']['fixed_flux']).state_dict())
        net.encoder.requires_grad_(False)
        net.projector = data
        net.weights.copy_(data.weights)
        net.configure('protect',seed)
        net.train()
        for scene,i in sorted(ids.items()):
            net.spatial.load_state_dict(source)
            torch.manual_seed(631+seed)
            net.zero_grad(set_to_none=True)
            audit = []
            net.monitor = lambda *args:audit.append(check(*args))
            result = net.train_step(data.batch([i]))
            result['loss'].backward()
            item, = audit
            if (not all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
                    or item['sites']!=result['log_vars']['live_sites']):
                raise ValueError('Invalid observed gradients')
            rows.append(dict(seed=seed,scene=scene,frame=i,origin=train.digest(ck),
                             teacher=data.teacher_sha256,**item))
            print(seed,scene,i,item['local_sq'],item['protect_sq'],flush=True)
            del result
        del net
    matched.report.write(output,rows)


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v160_gradients.csv'))
    run(cli.parse_args().out)
