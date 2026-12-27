"""Recalibrate geometric and projection mass controls selected only on v217 train scenes."""
from argparse import ArgumentParser
from pathlib import Path
import sys
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import compare_v223 as c

space,quick = c.t.space,c.quick
MODES = ('all_restore','row_other','row_trim')


def pool(xyz,p,v,mode,row):
    if mode=='all_restore':
        # Normalize within each six-view window, never across the batch.
        native = space.locations(xyz)
        thin = quick.sites(xyz,p,'top2')
        def mass(sites):
            w = p.flatten()[sites.depth]
            return w.new_zeros((sites.batches,)).index_add_(0,sites.column//40000,w)
        a,b = mass(native),mass(thin)
        scale = torch.where(b>0,a/b.clamp_min(1.e-20),torch.ones_like(b))
        return space.pool(thin,p,v)*scale[:,None,None,None]
    if mode not in ('row_other','row_trim') or row.shape!=(6,16,1):
        raise ValueError('Unexpected baseline')
    ground = row.repeat(len(p)//6,1,44)
    return quick.project(xyz,p,v,'other' if mode=='row_other' else 'trim_ground',ground)


class Front:
    def __init__(self,model,mode,row):
        self.model,self.mode,self.row = model,mode,row

    def __call__(self,x,k,pose):
        xyz = space.frustum(k,pose)
        p,v = space.distributions(self.model,x)
        return self.model.spatial(pool(xyz,p,v,self.mode,self.row))[0]


def main(args):
    c.require(not args.out.exists(),'Use a fresh folder')
    model,heads = c.models(args.source)
    data,gt = c.observations()
    path = quick.prior.OUTPUT/'summary.json'
    meta = json.loads(path.read_text())['identity']
    _,rows = quick.prior.read(meta)
    row = rows.mean(0).reshape(6,16,1).cuda()
    for name in MODES:
        source = dict(arm=name,code=c.digest(Path(__file__)),ground=c.digest(path),
                      source=model.signature['checkpoint'],geometry='lidar')
        c.run(args.out/name,Front(model,name,row),data,gt,heads,args.smoke,source)


if __name__=='__main__':
    a = ArgumentParser()
    a.add_argument('--source',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--smoke',action='store_true')
    main(a.parse_args())
