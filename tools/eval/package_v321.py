"""Assemble the released M1 weights with only active PriorOcc parameters."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import json

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from projects.priorocc31 import model, camera, projection
from tools.eval import fit_v312 as fit, package_v308 as source

ROOT = Path('experiment_reports/v321_model')


@torch.no_grad()
def package(checkpoint, out):
    if out.exists():
        raise FileExistsError(out)
    signature = model.digest(checkpoint)
    base = model.Network().eval()
    heads = fit.read('refit', -1, list(range(242)), [], signature, fit.files())
    params = sum(p.numel() for p in base.parameters()) + base.motion.numel()
    additional = sum(p.numel() for p in base.additional().values())
    assert params - additional == 44744312 and additional == 35084
    paths = [Path(k.__file__) for k in (model, camera, projection, source, fit)]
    paths += [Path(__file__), source.ROOT/'record.json',fit.ROOT/'refit'/'-1'/'record.json']
    out.mkdir(parents=True)
    outputs = {}
    for seed, head in enumerate(heads):
        modules, channel, motion = source.load(seed, signature)
        base.body.projection.net.load_state_dict(modules['student'].net.state_dict(), strict=True)
        base.body.projection.channel.copy_(channel)
        base.observation.weight.copy_(modules['observation'].weight[-2:, :3])
        base.motion.copy_(torch.as_tensor(motion))
        params_by_key = dict(head.named_parameters())
        assert set(dict(base.clock.named_parameters())) == set(params_by_key)
        for k,p in base.clock.named_parameters():
            p.copy_(params_by_key[k])
        torch.testing.assert_close(base.clock.cuda().tables(), fit.t.kernel.prepare(head), rtol=0.,atol=0.)
        base.cpu()
        path = out/f'model{seed}.npz'
        np.savez_compressed(path, **{k:v.numpy() for k,v in base.additional().items()})
        outputs[str(seed)] = model.digest(path)
    info = dict(format='priorocc31', source=signature, m1=params-additional, total=params, delta=additional,
                outputs=outputs,inputs={str(p):model.digest(p) for p in paths})
    (out/'record.json').write_text(json.dumps(info,indent=2)+'\n')
    for seed, head in enumerate(heads):
        trial = model.Network().load_bundle(checkpoint,out,seed).eval()
        torch.testing.assert_close(trial.clock.cuda().tables(), fit.t.kernel.prepare(head),rtol=0.,atol=0.)
        modules, channel, motion = source.load(seed, signature)
        torch.testing.assert_close(trial.observation.weight.cpu(), modules['observation'].weight[-2:,:3])
        torch.testing.assert_close(trial.body.projection.channel.cpu(), channel)
        np.testing.assert_array_equal(trial.motion.cpu().numpy(),motion)
    print(params,additional,outputs)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    args = p.parse_args()
    package(args.source,args.out)
