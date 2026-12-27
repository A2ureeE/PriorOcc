"""A reusable FP32 feature export from the same six-view encoder for all controls.

No occupancy, depth or teacher predictions and no non-camera targets are
written. Hold each input pipeline fixed for training-only diagnostics.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import tables_v211 as table, reference_v207 as ref
from tools.eval.eval_real_nuscenes_mini import FrozenFlashOccBackbone

require = table.require
digest = table.digest
ROOT = table.ROOT
REPORT = Path('experiment_reports/v211_trunk.json')
DIMS = (6,256,16,44)


def features(model,x):
    obs = ref.ar.adapter.normalize_views(x[None].flip(-1),model.depth.weight.device)
    return model.encoder.encode(obs,return_scales=False)


def version(root):
    return dict(geometry=digest(root/'geometry.json'),camera=digest(table.CAMERA_META),
                exports=digest(ref.ar.BACKBONE),code=digest(Path(__file__)),sources={
                    Path(p).name:digest(Path(p)) for p in (
                       ref.__file__,ref.ar.adapter.__file__,table.__file__,
                       sys.modules[FrozenFlashOccBackbone.__module__].__file__)})


def load(name,root=ROOT,report=REPORT,*,check=True):
    meta = json.loads(report.read_text())
    array = root/(name+'_fpn.npy')
    require(meta['version']==version(root) and meta['dtype']=='float32'
            and meta['order']=='cubic_bgr' and (not check or meta['sha'][name]==digest(array)),
            'Incompatible camera archive')
    geometry = table.open_geometry(name,root)
    f = np.load(array,mmap_mode='c',allow_pickle=False)
    require(f.shape==(table.TOTAL[name],*DIMS) and f.dtype==np.float32,'Bad feature tensor')
    return geometry,torch.from_numpy(f)


@torch.inference_mode()
def main(source,root,report):
    if report.exists() or any((root/(s+'_fpn.npy')).exists() for s in table.TOTAL):
        raise FileExistsError('A feature cache already exists')
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    model = ref.Reference(source).cuda()
    proofs = []
    hashes = {}
    for name,n in table.TOTAL.items():
        x = table.images(name)
        geom = table.open_geometry(name,root)
        file = root/(name+'_fpn.npy')
        bank = np.lib.format.open_memmap(file,mode='w+',dtype=np.float32,shape=(n,*DIMS))
        start = time.perf_counter()
        for i in range(n):
            fmap = features(model,x[i])
            if tuple(fmap.shape)!=DIMS or fmap.dtype!=torch.float32:
                raise ValueError('Wrong scale or precision')
            if i in (0,n//2,n-1):
                depth,visual = model.image(x[i].flip(-1))
                original = model.depth(fmap)
                torch.testing.assert_close(original[:,:88].softmax(1),depth,atol=0,rtol=0)
                torch.testing.assert_close(original[:,88:],visual,atol=0,rtol=0)
                proofs.append(dict(index=i,split=name,token=str(geom['tokens'][i]),norm=float(fmap.norm())))
            bank[i] = fmap.cpu().numpy()
            require(np.isfinite(bank[i]).all(),'Nonfinite FPN output')
            if i%64==0:
                print(name,i,round(time.perf_counter()-start,2),flush=True)
        bank.flush()
        del bank,x
        hashes[name] = digest(file)
    info = dict(version=version(root),sha=hashes,shape=list(DIMS),dtype='float32',
                frames=table.TOTAL,order='cubic_bgr',proofs=proofs,
                checkpoint=model.signature['checkpoint'],torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name())
    report.parent.mkdir(parents=True,exist_ok=True)
    with report.open('x') as f:
        f.write(json.dumps(info,indent=2,allow_nan=False)+'\n')
    for name in table.TOTAL:
        load(name,root,report,check=False)
    print(hashes)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--root',type=Path,default=ROOT)
    cli.add_argument('--report',type=Path,default=REPORT)
    opt = cli.parse_args()
    main(opt.source,opt.root,opt.report)
