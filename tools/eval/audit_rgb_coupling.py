"""Read out semantic causality in a jointly fine-tuned RGB camera model.

All interventions are performed after geometric selection, before the two
pooling operations. Recompute the entire causal history for each condition.
"""
from argparse import ArgumentParser, Namespace
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_live_pairing import transform, marginal


MODES = ('clean','ray','rank','reverse','row','column','column_peak','class_cycle','vru_road')


def midpoint(mass,pixel,count):
    """Depth order within each pixel is inherited from nonzero(camera,d,y,x).

    Map the centre of each mass interval to [-1,1]. Each pixel's weighted
    mean is zero even with unequal masses, pruned support or tied values.
    Use a double prefix to avoid cancellation between disjoint rays.
    """
    order = torch.argsort(pixel,stable=True)
    prefix = torch.cat((mass.new_zeros(1,dtype=torch.float64),mass[order].double().cumsum(0)))
    sizes = torch.zeros(count,dtype=torch.long,device=pixel.device)
    sizes.scatter_add_(0,pixel,torch.ones_like(pixel))
    end = sizes.cumsum(0)
    start = prefix[end-sizes]
    total = prefix[end]-start
    extent = torch.empty_like(prefix[1:]).scatter_(0,order,prefix[1:])
    mid = (2*(extent-start[pixel])-mass.double())/total[pixel].clamp_min(1.e-15)-1
    return mid.to(mass.dtype).clamp(-1,1)


def projected(q,mass,pixel,count,sign):
    """Positive and negative first-order coupling around identical marginals.

    t is conditional E[u|class]. Normalize by its maximum absolute class
    value on each ray. The common divisor preserves the zero mean under qbar.
    """
    if sign not in (-1,1):
        raise ValueError('Direction must be positive or negative')
    u = midpoint(mass,pixel,count)
    joint = mass[:,None]*q
    stat = torch.cat((mass[:,None],joint,joint*u[:,None]),1)
    sums = stat.new_zeros(count,stat.size(1)).index_add_(0,pixel,stat)
    base,num = sums[:,1:].chunk(2,1)
    t = num/base.clamp_min(1.e-25)
    t = t/t.abs().amax(1,keepdim=True).clamp_min(1.e-3)
    qbar = base/sums[:,:1].clamp_min(1.e-12)
    return qbar[pixel]*(1+sign*u[:,None]*t[pixel])


def intervene(mode,q,mass,pixel,count,column,ncol):
    if mode in ('rank','reverse'):
        return projected(q,mass,pixel,count,1 if mode=='rank' else -1)
    if mode=='row':
        if count%(16*44):
            raise ValueError('Expected complete 16 x 44 camera grids')
        return marginal(q,mass,pixel//44,count//44)
    return transform(mode,q,mass,pixel,count,column,ncol)


def replay(core,pack,ids,scenes,buffer):
    from tools.eval import forecast_paths as fp, path_kernel
    config = path_kernel.prepare(core.head)
    for j,obs,motion in fp.observations(core.spatial,pack,ids,'acceleration'):
        pred = path_kernel.predict(obs,motion,config,first=j==0 or scenes[j]!=scenes[j-1])
        buffer.copy_(pred)
        yield j,Path(pack['gt_paths'][ids[j]]).parent.name,buffer.numpy()


@torch.inference_mode()
def run(args):
    from tools.eval.refit_joint_student import (train,raw,paths,reference_motion,fp,live,
        Writer,Images,CameraReader,report,digest)
    from tools.eval import decompose_priorocc_iou as decompose
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    src = train.b.input_cache(train.ar.BASE,mmap=True)
    pack = {k:src[k] for k in ('K','s2e','scenes','gt_paths','has_prev')}
    del src
    pack['prev2cur'] = reference_motion(pack)
    records = raw.seg.source.build_index()
    if [r['gt_path'] for r in records]!=pack['gt_paths']:
        raise ValueError('Camera ordering')
    training,ids = train.b.scene_split(pack['scenes'],5)
    fit,ta = fp.tr.fc.chronology(pack,training)
    scenes,va = fp.tr.fc.chronology(pack,ids)
    if len(ta)!=206 or len(va)!=138 or set(fit)&set(scenes):
        raise ValueError('Unexpected split')
    held,visible = train.score_targets(pack,ids)
    buffer = torch.empty(5,200,200,16,dtype=torch.uint8,pin_memory=True)
    args.out.mkdir(parents=True)
    dirs = [args.out/m for m in MODES]
    with CameraReader() as reader, ExitStack() as stack:
        writers = {m:stack.enter_context(Writer(args.out/m,pack,ids)) for m in MODES}
        for seed in (0,1):
            file = args.work/f'student_{seed}.pt'
            meta = json.loads(file.with_suffix('.json').read_text())
            if (meta['mode']!='open' or meta['model']!=train.BASE_MODEL or meta['seed']!=seed or
                meta['fold']!=5 or set(meta['train_scenes'])!=set(fit) or
                meta['windows']!=digest(train.ar.MANIFEST)):
                raise ValueError('Wrong student')
            core = live.load_core(file,meta).cuda()
            if core.spatial.requires_prior:
                raise ValueError('External prior')
            images = Images(core.encoder,reader,{i:paths(records[i]) for i in ids})
            pack['feats'] = {i:images[i] for i in ids}
            for mode,w in writers.items():
                core.spatial.live_transform = None if mode=='clean' else partial(intervene,mode)
                info = dict(meta,intervention=mode,probe_sha256=digest(Path(__file__)))
                w.score(info,held,visible,replay(core,pack,ids,scenes,buffer))
            del core,images,pack['feats']
            torch.cuda.empty_cache()
    report.run(dirs,args.out/'summary',leave_one_out=True)
    decompose.main(Namespace(base=dirs[0]/'fixed_flux',candidates=[p/'fixed_flux' for p in dirs[1:]],
                             seeds=(0,1),out=args.out/'iou.csv'))


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v145'))
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v131_finetune/open'))
    run(ap.parse_args())
