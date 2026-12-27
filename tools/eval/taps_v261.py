"""Access existing R50 features at the image ray coordinates, one shared pass.

All alternatives use 256 channels. Nothing in the export depends on labels,
supervision, history, identities of cameras or scene-wise feature means.
"""
from argparse import ArgumentParser
from pathlib import Path
import sys
import time
import json
import torch
import torch.nn.functional as F
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import archive_v211 as cache, cross_v255 as x
require,digest = x.require,x.digest
ROOT = Path('work_dirs/v261_taps')
OUT = Path('experiment_reports/v261_taps.json')
LAYERS = ('coarse','lateral','fine','finegrid','pyramid','topgrid')


def registered(source,stride):
    """Read strided ResNet centers at the endpoints used to construct the rays."""
    n,c,h,w = source.shape
    if h*stride!=256 or w*stride!=704 or c!=256:
        raise ValueError('Invalid shared feature scale')
    v,u = torch.meshgrid(torch.linspace(0.,255.,16,device=source.device),
                         torch.linspace(0.,703.,44,device=source.device),indexing='ij')
    grid = torch.stack([u*(2./((w-1)*stride))-1.,v*(2./((h-1)*stride))-1.],-1)
    return F.grid_sample(source,grid[None].expand(n,-1,-1,-1),padding_mode='border',align_corners=True)


def features(model,x,layers=LAYERS):
    """Extract only requested layers without changing the pretrained FPN."""
    net = model.encoder
    image = cache.ref.ar.adapter.normalize_views(x[None].flip(-1),model.depth.weight.device)
    c3 = net.layer2(net.layer1(net.stem(image)))
    if 'fine' in layers or 'finegrid' in layers:
        c4,fine = net._tapped(net.layer3,c3)
    else:
        c4 = net.layer3(c3)
    l4 = net.lat0(c4)
    l5 = F.interpolate(net.lat1(net.layer4(c4)),size=l4.shape[-2:],mode='nearest')
    mixed = l4+l5
    top = net.fpn0(mixed)
    choices = dict(coarse=lambda:l5,lateral=lambda:l4,pyramid=lambda:mixed,
                   fine=lambda:F.avg_pool2d(fine,2,2),finegrid=lambda:registered(fine,8),
                   topgrid=lambda:registered(top,16))
    return top,{layer:choices[layer]() for layer in layers}


def read(layer,root=ROOT,out=OUT):
    path = root/(layer+'.npy')
    record = json.loads(out.read_text())
    require(record['archive']==digest(cache.REPORT) and record['program']==digest(Path(__file__))
            and layer in LAYERS and record['hashes'][layer]==digest(path),'Wrong RGB cache')
    tensor = np.load(path,mmap_mode='c',allow_pickle=False)
    require(tensor.dtype==np.float32 and tensor.shape==(242,*cache.DIMS),'Changed feature dimensions')
    return torch.from_numpy(tensor)


@torch.inference_mode()
def main(args):
    require(not args.root.exists() and not args.out.exists(),'Use a new feature cache')
    model = x.backbone(args.source)
    rgb = cache.table.images('train')
    geom,expected = cache.load('train')
    require(len(rgb)==242 and model.signature['checkpoint']==json.loads(cache.REPORT.read_text())['checkpoint'],
            'Expected original training images and pretrained source')
    args.root.mkdir(parents=True)
    stores = {k:np.lib.format.open_memmap(args.root/(k+'.npy'),mode='w+',dtype=np.float32,
                                        shape=(242,*cache.DIMS)) for k in args.layers}
    start = time.monotonic()
    max_error = 0.
    for i,views in enumerate(rgb):
        main,alternatives = features(model,views,args.layers)
        err = (main.cpu()-expected[i]).abs().max().item()
        require(err==0.,'R50 replay differs')
        max_error = max(max_error,err)
        for key,z in alternatives.items():
            require(tuple(z.shape)==cache.DIMS and z.dtype==torch.float32 and torch.isfinite(z).all(),
                    'Invalid activation')
            stores[key][i] = z.cpu().numpy()
        if i%60==0:
            print(i,round(time.monotonic()-start,1),flush=True)
    hashes = {}
    for key,z in stores.items():
        z.flush()
        hashes[key] = digest(args.root/(key+'.npy'))
    report = dict(program=digest(Path(__file__)),archive=digest(cache.REPORT),hashes=hashes,
                  frames=list(geom['tokens']),original_error=max_error,order='cubic_bgr',
                  source=model.signature['checkpoint'],dtype='float32',shape=[242,*cache.DIMS])
    args.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(list(hashes),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--layers',nargs='+',choices=LAYERS,default=LAYERS)
    main(p.parse_args())
