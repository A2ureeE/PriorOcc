"""Package one fitted student, readout, selector and trajectory law at a time."""
from argparse import ArgumentParser
import hashlib
import sys
import json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import category_v290 as prior, forecast_paths as clock

ROOT = Path('experiment_reports/v308_model')
RECORDS = ('v290_fit/height','v291_fit/height','v299_fit/constant','v298_fit/motion')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def module_set():
    h = clock.PathHead('flux')
    h.occupancy = clock.PathHead('dual')
    return dict(student=prior.Prior('height'),observation=prior.old.Evidence('only_prior'),clock=h)


def load(seed,source,root=ROOT,device='cpu'):
    path = root/('model'+str(seed)+'.npz')
    meta = json.loads((root/'record.json').read_text())
    require(meta['source']==source and meta['outputs'][str(seed)]==digest(path),'Wrong checkpoint or package')
    modules = module_set()
    with np.load(path,allow_pickle=False) as f:
        taken = set()
        for tag,module in modules.items():
            for k,v in module.named_parameters():
                key = tag+'.'+k
                a = torch.from_numpy(f[key])
                require(a.shape==v.shape and torch.isfinite(a).all(),'Invalid model payload')
                with torch.no_grad():
                    v.copy_(a)
                taken.add(key)
            module.eval().requires_grad_(False).to(device)
        beta = torch.from_numpy(f['channel']).to(device)
        motion = f['motion'].astype(np.float64)
        require(set(f.files)==taken|{'motion','channel'} and beta.shape==(64,) and motion.shape==(4,)
                and torch.isfinite(beta).all() and np.isfinite(motion).all(),'Unexpected package')
    return modules,beta,motion


def parameters(modules,channel,motion):
    return {**{k:sum(w.numel() for w in obj.parameters()) for k,obj in modules.items()},
            'channel':int(channel.size),'motion':int(motion.size)}


def export(root):
    require(not root.exists(),'Export to a new directory')
    base = Path('experiment_reports')
    parent = [base/tag/'-1' for tag in RECORDS]
    paths = [folder/'record.json' for folder in parent]
    student,head,channel,rate = [json.loads(p.read_text()) for p in paths]
    size = base/'v275_size.json'
    budget = json.loads(size.read_text())['m1']
    key = budget['checkpoint']
    require(all(r['train']==list(range(242)) and not r['hold'] and r['fold']==-1 for r in
                (student,head,channel,rate)),'Expected the six-scene fit')
    require(head['prior']==digest(paths[0]) and channel['prior'][paths[1].as_posix()]==digest(paths[1])
            and all(r['source']==key for r in (head,channel,rate)),'Unpaired weights')
    for i,meta in ((0,student),(2,channel)):
        path = parent[i]/'weights.npz'
        require(digest(path)==meta['hash'],'Changed weights')
        paths.append(path)
    paths.extend([size,Path(__file__),Path(prior.__file__),Path(clock.__file__),Path(prior.old.__file__)])
    with np.load(parent[2]/'weights.npz',allow_pickle=False) as f:
        matrix = f['weights']
        require(matrix.shape==(17,64) and not matrix[1:].any(),'Expected a class-agnostic channel vector')
        vector = matrix[0].copy()
    outputs = {}
    root.mkdir(parents=True)
    for seed in (0,1):
        modules = module_set()
        with np.load(parent[0]/'weights.npz',allow_pickle=False) as f:
            modules['student'].load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
        raw = head['training']['only_prior'+str(seed)]
        config = raw['config']
        movement = rate['runs'][seed]
        require(raw['seed']==movement['seed']==seed and config['mode']=='only_prior','Mixed seed')
        modules['clock'] = clock.PathHead.restore('fixed_flux',config)
        with torch.no_grad():
            modules['observation'].weight.copy_(torch.tensor(config['weight']))
        motion = np.asarray(movement['weight'],dtype='f8')
        counts = parameters(modules,vector,motion)
        payload = {tag+'.'+name:v.detach().numpy() for tag,net in modules.items()
                   for name,v in net.named_parameters()}
        path = root/('model'+str(seed)+'.npz')
        np.savez_compressed(path,**payload,channel=vector,motion=motion)
        outputs[str(seed)] = digest(path)
        require(sum(counts.values())==sum(a.size for a in payload.values())+68,'Uncounted parameters')
    info = dict(source=key,outputs=outputs,parameters=counts,m1=budget['total'],
                paired_m1=budget['total']+counts['clock'],total=budget['total']+sum(counts.values()),
                inputs={str(path):digest(path) for path in paths})
    (root/'record.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for seed in (0,1):
        modules,beta,motion = load(seed,key,root)
        ref = clock.PathHead.restore('fixed_flux',head['training']['only_prior'+str(seed)]['config'])
        for k,w in ref.state_dict().items():
            torch.testing.assert_close(modules['clock'].state_dict()[k],w,atol=0.,rtol=0.)
        np.testing.assert_array_equal(beta.numpy(),vector)
        np.testing.assert_array_equal(motion,np.asarray(rate['runs'][seed]['weight']))
    print(counts,info['total'],info['paired_m1'],flush=True)


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT)
    export(parser.parse_args().out)
