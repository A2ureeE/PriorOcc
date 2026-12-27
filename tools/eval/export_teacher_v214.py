"""Export only the six training scenes for depth-assignment supervision.

This standalone stage never loads a student, occupancy label or development
image. Each included frame is verified against v196's train token sequence.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import archive_v211 as cache, space_v211 as space

ref = cache.ref
ar = ref.ar
table = cache.table
require = cache.require
digest = cache.digest
SHAPE = (206,200,200,16,18)


def order(geom,pack):
    ids,_ = ar.b.scene_split(pack['scenes'],5)
    scenes,positions = ar.fp.tr.fc.chronology(pack,ids)
    require(len(positions)==206 and len(ids)==242 and len(set(scenes))==6 and
            tuple(scenes)==tuple(geom['scenes']) and
            [Path(pack['gt_paths'][i]).parent.name for i in ids]==list(geom['tokens']),
            'Missing training frames or camera order change')
    selected = [int(ids[t]) for t in positions]
    tokens = [str(geom['tokens'][t]) for t in positions]
    require(tokens==table.cam.read_meta()['train']['anchors'] and len(set(tokens))==206,
            'Only the designated 206 training windows are allowed')
    return selected,tokens,positions


def centered(logits):
    if logits.shape!=SHAPE[1:] or logits.dtype!=torch.float32:
        raise ValueError('Wrong teacher result')
    result = (logits-logits.amax(-1,keepdim=True)).half().contiguous()
    if not bool(torch.isfinite(result).all()):
        raise ValueError('Unrepresentable teacher logit')
    return result


@torch.inference_mode()
def main(args):
    if args.out.exists() or args.report.exists():
        raise FileExistsError('Refuse to overwrite a supervision archive')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    teacher = ref.Reference(args.source).cuda().eval()
    geom,features = cache.load('train')
    pack = ar.b.input_cache(ar.BASE,mmap=True)
    ids,tokens,indices = order(geom,pack)
    del pack
    pixels = table.images('train')
    args.out.mkdir(parents=True)
    target = args.out/'public.npy'
    values = np.lib.format.open_memmap(target,mode='w+',dtype=np.float16,shape=SHAPE)
    checks = []
    for j,t in enumerate(indices):
        fpn = features[t].cuda()
        k,e = (torch.as_tensor(geom[m][t:t+1],device='cuda') for m in ('K','public'))
        xyz = space.frustum(k,e)
        depth,ctx = space.distributions(teacher,fpn)
        bev = ref.pool(xyz,depth,ctx,truncate=True)
        logits = teacher.spatial(bev)[0]
        out = centered(logits)
        if j in (0,40,80,120,160,205):
            d,x = teacher.image(pixels[t].flip(-1))
            torch.testing.assert_close(d,depth,rtol=0,atol=0)
            torch.testing.assert_close(x,ctx,rtol=0,atol=0)
            direct = space.predict(teacher,fpn,k,e)[0]
            err = float((direct-logits).abs().max())
            # The two scatter orders can differ in fp32. Archive the v207 sum.
            require(err<.01,'Batched and original teacher disagree')
            diff = float((out.float().softmax(-1)-logits.softmax(-1)).abs().max())
            require(diff<.001,'Excessive conversion error')
            checks.append(dict(row=j,index=ids[j],max_prob_error=diff,batched_max_logit_error=err))
            print(j,checks[-1],flush=True)
        values[j] = out.cpu().numpy()
    values.flush()
    del values
    meta = dict(mode='public',split='train',ids=ids,tokens=tokens,sha256=digest(target),
                dtype='float16',shape=list(SHAPE),order='XYZC',value='logits_minus_voxel_max',
                checkpoint=teacher.signature['checkpoint'],reference=digest(Path(ref.__file__)),
                raster=digest(table.cam.CACHE/'train_image_cubic.npy'),windows=digest(ar.MANIFEST),
                trunk=digest(cache.REPORT),checks=checks,device=torch.cuda.get_device_name(),
                code=digest(Path(__file__)),space=digest(Path(space.__file__)))
    text = json.dumps(meta,indent=2,allow_nan=False)+'\n'
    (args.out/'manifest.json').write_text(text)
    args.report.write_text(text)
    print(meta['sha256'],flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--out',type=Path,default=Path('work_dirs/v214_teacher'))
    cli.add_argument('--report',type=Path,default=Path('experiment_reports/v214_teacher.json'))
    main(cli.parse_args())
