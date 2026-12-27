"""Export a local inference artifact without any training labels or optimizer state."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from projects.priorocc31 import deploy
from tools import train_priorocc34 as train

require,digest = train.require,train.digest


def raw(checkpoint):
    row = train.learn.read(checkpoint)
    cfg,body = row['config'],row['body']
    require(cfg['format']=='priorocc34-spatial-1' and cfg['model']=='prior' and cfg['policy']=='blind'
            and body['step']>0,'Expected a trained PriorOcc spatial checkpoint')
    source = dict(model=cfg['source'],replica=cfg['replica'],step=body['step'],
                  checkpoint=digest(checkpoint),state=row['hash'],time='initial')
    return deploy.restore('prior',body['parameters']),source


def select(net,weights):
    params = dict(net.clock.named_parameters())
    require(params.keys()==weights.keys(),'Unexpected temporal coefficients')
    with torch.no_grad():
        for k,v in params.items():
            value = torch.as_tensor(weights[k],dtype=v.dtype)
            require(value.shape==v.shape and value.isfinite().all(),'Invalid temporal coefficients')
            v.copy_(value)


def record(folder):
    path = folder/'record.json'
    row = json.loads(path.read_text())
    require(row['spec']['fold']==-1 and row['outputs']['counts.npz']==digest(folder/'counts.npz'),
            'Expected complete six-scene calibration')
    return row,digest(path)


def fitted(family,spatial,fit,native_fit=None,bundle=train.learn.DEFAULT):
    """Load the predeclared one-pass spatial trial and corresponding refitted clock."""
    row,sha = record(fit)
    spec = row['spec']
    desc = spec['scope']['manifest']
    seed = spec['replica']
    mode = 'prior' if family=='native' else 'blind'
    source = dict(model=desc['source'],replica=seed,record=sha,time=mode+'_fit',
                  checkpoint=digest(spatial))
    if family=='native':
        require(native_fit is not None,'Need the matched M1 record')
        parent,parent_sha = record(native_fit)
        require(parent_sha==spec['sources']['m1']['record'] and
                parent['spec']['scope']==spec['scope'] and parent['spec']['replica']==seed and
                parent['spec']['seed']==spec['seed'],'Mismatched native model')
        source['base'] = parent_sha
    else:
        require(native_fit is None,'Extraneous M1 record')
        parent = row
    spatial_record = parent['updates']['blind']
    require(spatial_record['file']==source['checkpoint'] and spatial_record['parameters']==19820192,
            'Wrong spatial state')
    params = torch.load(spatial,map_location='cpu',weights_only=True)
    source['state'] = train.learn.content_hash(params)
    require(spatial_record['state']==source['state'],'Spatial content changed')
    if family=='prior':
        net = deploy.restore(family,params)
    else:
        net = deploy.skeleton(family)
        merged = net.state_dict()
        expected = {k for k in merged if k.startswith('body.') and not k.startswith('body.projection.')}
        require(expected==params.keys(),'Expected native M1 parameters')
        merged.update(params)
        if family=='native':
            file = bundle/f'model{seed}.npz'
            require(digest(file)==desc['outputs'][str(seed)],'Changed student bundle')
            with np.load(file,allow_pickle=False) as f:
                require(set(f.files)==set(net.additional())|{'body.projection.channel'},'Wrong prior keys')
                for k in net.additional():
                    merged[k] = torch.from_numpy(f[k])
        net = deploy.restore(family,merged)
    item = row['fit']['models'][mode]
    require(item['size']==156,'Wrong readout')
    select(net,item['weights'])
    return net,source


def save(out,net,family,source):
    require(not out.exists() and not out.with_suffix('.json').exists() and out.suffix=='.pt',
            'Use a fresh .pt path')
    out.parent.mkdir(parents=True,exist_ok=True)
    state = net.state_dict()
    with out.open('xb') as f:
        torch.save(dict(format=deploy.FORMAT,family=family,state=state,source=source),f)
    sha = digest(out)
    restored,check,origin = deploy.read(out,sha)
    require(check==family and source==origin and
            all(torch.equal(v,state[k]) for k,v in restored.state_dict().items()),'Export mismatch')
    count = sum(p.numel() for p in net.parameters())+(0 if family=='m1' else net.motion.numel())
    info = dict(family=family,source=source,sha256=sha,bytes=out.stat().st_size,coefficients=count)
    out.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(out,sha,count,flush=True)
    return info


def main(args):
    torch.set_num_threads(2)
    if args.fit is None:
        require(args.family=='prior' and args.native_fit is None,'A matched readout is required')
        net,source = raw(args.spatial)
    else:
        net,source = fitted(args.family,args.spatial,args.fit,args.native_fit)
    save(args.out,net,args.family,source)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--family',choices=deploy.FAMILIES,default='prior')
    p.add_argument('--spatial',type=Path,required=True)
    p.add_argument('--fit',type=Path,help='Folder with the fitted time head for the full training split')
    p.add_argument('--native-fit',type=Path,help='Matched M1 record for the native projection experiment')
    p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
