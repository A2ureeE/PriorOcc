"""Get the earlier shared pyramid layer from the original development RGB."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import cross_v262 as c
old,x,digest,require = c.taps.taps,c.x,c.digest,c.require
FILE = Path('work_dirs/v270_pyramid.npy')
OUT = Path('experiment_reports/v270_pyramid.json')


def files():
    items = [Path(old.__file__),Path(__file__),old.cache.REPORT]
    return {str(p):digest(p) for p in items}


class Shared(c.Combined):
    def __init__(self,fpn,layer):
        self.fpn = fpn
        self.prior = layer
        require(fpn.shape==layer.shape and fpn.dtype==layer.dtype,'Mismatched views')


def attach(data,path=FILE,report=OUT):
    if data.name=='train':
        return c.select(data,'pyramid')
    meta = json.loads(report.read_text())
    require(data.name=='test' and meta['tokens']==list(data.geometry['tokens'])
            and meta['inputs']==files() and meta['hash']==digest(path),'Wrong intermediate views')
    layer = torch.from_numpy(np.load(path,mmap_mode='c',allow_pickle=False))
    return SimpleNamespace(**{**vars(data),'features':Shared(data.features,layer)})


@torch.inference_mode()
def main(args):
    require(not args.file.exists() and not args.out.exists(),'Fresh image archive required')
    model = x.backbone(args.source)
    require(model.signature['checkpoint']==json.loads(old.cache.REPORT.read_text())['checkpoint'],
            'Different R50')
    images = old.cache.table.images('test')
    geometry,fpn = old.cache.load('test')
    require(len(images)==len(fpn)==162,'Wrong number of development frames')
    layer = np.lib.format.open_memmap(args.file,mode='w+',dtype=np.float32,shape=tuple(fpn.shape))
    start = time.monotonic()
    for j,views in enumerate(images):
        top,other = old.features(model,views,['pyramid'])
        require(torch.equal(top.cpu(),fpn[j]) and torch.isfinite(other['pyramid']).all(),
                'Different shared forward')
        layer[j] = other['pyramid'].cpu().numpy()
        if j%60==0:
            print(j,round(time.monotonic()-start,2),flush=True)
    layer.flush()
    del layer
    info = dict(inputs=files(),tokens=list(geometry['tokens']),hash=digest(args.file),exact=True)
    args.out.write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--file',type=Path,default=FILE)
    main(p.parse_args())
