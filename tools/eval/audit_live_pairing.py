"""Fixed-weight interventions on accepted image-to-BEV samples, before pooling.

Interventions never modify depth, voxel indices, support selection or visual
features. Recompute the complete observation history for each intervention.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp


def marginal(q, mass, group, count):
    """Replace class probabilities by their mass-weighted mean within a group."""
    packed = torch.cat([q*mass[:,None],mass[:,None]],1)
    total = packed.new_zeros(count,packed.size(1)).index_add_(0,group,packed)
    avg = total[:,:-1]/total[:,-1:].clamp_min(1.e-12)
    return avg.index_select(0,group)


def transform(mode,q,mass,pixel,n_pixel,column,n_column):
    if mode=='ray':
        return marginal(q,mass,pixel,n_pixel)
    if mode in ('column','column_peak','column_rows'):
        avg = marginal(q,mass,column,n_column)
        if mode=='column_peak':
            return q,avg
        if mode=='column_rows':
            return avg,q
        return avg
    if mode=='vru_road':
        x = q.clone()
        x[:,11] += q[:,2]+q[:,6]+q[:,7]
        x[:,[2,6,7]] = 0.
        return x
    if mode=='class_cycle':
        return q.roll(5,1)
    raise ValueError(mode)


@torch.no_grad()
def run(args):
    from functools import partial
    bench = fp.tr.bench
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack,train,val,labels,masks = bench.load_mini(args.cache,5)
    training,ta = fp.tr.fc.chronology(pack,train)
    scenes,va = fp.tr.fc.chronology(pack,val)
    if (set(training)&set(scenes) or (len(ta),len(va))!=(206,138) or 'segs' in pack or
            len(set(args.probes))!=len(args.probes)):
        raise ValueError('Expected RGB-only fold 5 and unique probes')
    cfg = {'clean':None,**{name:partial(transform,name) for name in args.probes}}
    args.out.mkdir(exist_ok=False,parents=True)
    for ckpt in args.checkpoints:
        bench.verify_fold(ckpt,5)
        name,seed = ckpt.stem.rsplit('_',1)
        src = args.paths/(ckpt.stem+'.json')
        meta = json.loads(src.read_text())
        if (meta['model']!=name or meta['seed']!=int(seed) or meta['fold']!=5 or
                meta['train_scenes']!=sorted(set(training)) or meta['train_anchors']!=len(ta) or
                meta['sha256']!=hashlib.sha256(ckpt.read_bytes()).hexdigest() or
                name not in bench.SURFACE_STUDENTS or meta['ego']!='acceleration'):
            raise ValueError('Expected matching frozen spatial student and routes')
        meta.update(interventions=list(cfg),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                    routes={args.method:meta['routes'][args.method]})
        with (args.out/src.name).open('x') as f:
            json.dump(meta,f,allow_nan=False)
            f.write('\n')
    fp.evaluate(args,pack,val,scenes,va,labels,masks,interventions=cfg)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints',nargs='+',type=Path)
    p.add_argument('--paths',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    p.add_argument('--method',default='fixed_flux')
    probes = ('ray','column','vru_road','class_cycle')
    p.add_argument('--probes',nargs='+',choices=probes+('column_peak','column_rows'),default=probes)
    run(p.parse_args())
