"""Build a PriorOcc bundle solely from components fitted outside one sensor log."""
from pathlib import Path
import json
import numpy as np
import torch
from tools.eval import package_v308 as upstream
from projects.priorocc31 import model

ROOT = Path('experiment_reports')
digest,require = model.digest,upstream.require


def indices(folds,k,scenes,anchors):
    if len(folds)!=len(scenes) or set(folds)!={0,1,2,3} or k not in set(folds):
        raise ValueError('Expected exactly four log folds')
    train,hold = (np.flatnonzero(mask).tolist() for mask in (folds!=k,folds==k))
    a,b = ({scenes[i] for i in subset} for subset in (train,hold))
    require(not a.intersection(b),'Scene shared by folds')
    for i in anchors:
        require(i>=2 and i+4<len(folds) and len(set(folds[i-2:i+5]))==1
                and len(set(scenes[i-2:i+5]))==1,'Temporal leakage')
    return train,hold


def metadata(source,k,train,hold):
    folders = [ROOT/t/str(k) for t in (*upstream.RECORDS,'v312_fit/refit')]
    paths = [f/'record.json' for f in folders]
    student,update,channel,track,readout = rows = [json.loads(p.read_text()) for p in paths]
    for r in rows:
        require(r['fold']==k and r['train']==train and r['hold']==hold,'Cross-log weights required')
    require(all(r['source']==source for r in rows[1:]),'Different M1 weights')
    require(update['prior']==digest(paths[0]) and channel['prior'][paths[1].as_posix()]==digest(paths[1]),
            'Other priors used in training')
    for index in (0,2):
        f = folders[index]/'weights.npz'
        require(digest(f)==rows[index]['hash'],'Changed fold weights')
        paths.append(f)
    require(readout['arm']=='refit' and readout['size']==2048 and readout['epochs']==6,
            'Readout budget mismatch')
    return rows,paths


@torch.no_grad()
def package(source,k,train,hold,out):
    rows,paths = metadata(source,k,train,hold)
    _,observation,_,motion,head = rows
    net = model.Network().eval()
    with np.load(paths[5],allow_pickle=False) as f:
        student = upstream.module_set()['student']
        student.load_state_dict({q:torch.from_numpy(f[q]) for q in f.files},strict=True)
        net.body.projection.net.load_state_dict(student.net.state_dict(),strict=True)
    with np.load(paths[6],allow_pickle=False) as f:
        channel = f['weights']
        require(channel.shape==(17,64) and not channel[1:].any(),'Not a single channel vector')
        net.body.projection.channel.copy_(torch.from_numpy(channel[0]))
    out.mkdir(parents=True,exist_ok=True)
    hashes = {}
    for s in (0,1):
        adjust = observation['training']['only_prior'+str(s)]
        movement = motion['runs'][s]
        require(s==movement['seed']==adjust['seed'] and adjust['config']['mode']=='only_prior','Seed mismatch')
        net.observation.weight.copy_(torch.tensor(adjust['config']['weight'])[-2:,:3])
        net.motion.copy_(torch.tensor(movement['weight'],dtype=torch.double))
        weights = head['fit'][s]['weights']
        require(weights.keys()==dict(net.clock.named_parameters()).keys(),'Bad time model')
        for key,value in net.clock.named_parameters():
            value.copy_(torch.tensor(weights[key]))
        payload = {name:t.numpy() for name,t in net.additional().items()}
        require(sum(a.size for a in payload.values())==35084 and all(np.isfinite(a).all() for a in payload.values()),
                'Unexpected model size or value')
        path = out/f'model{s}.npz'
        if not path.exists():
            np.savez_compressed(path,**payload)
        with np.load(path,allow_pickle=False) as f:
            require(set(f.files)==set(payload),'Unmatched archived model')
            for key,value in payload.items():
                np.testing.assert_array_equal(value,f[key])
        hashes[str(s)] = digest(path)
    report = dict(format='priorocc31',source=source,fold=k,train=train,hold=hold,outputs=hashes,
                  inputs={str(p):digest(p) for p in paths})
    rec = out/'record.json'
    if not rec.exists():
        rec.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(json.loads(rec.read_text())==report,'Other weights or data in the working folder')
    return report,head['stats']
