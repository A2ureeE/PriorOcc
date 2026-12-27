"""Registered raw images for a nonuniform camera experiment."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, __version__ as pillow
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import raster_v200 as rays, windows_v173 as raw

ar,ensure = rays.base.ar,rays.ensure
CACHE = Path('work_dirs/v200_inputs')
GRIDS = ('principal','horizon','below','bands')


def decode(item):
    path,edges = item
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        return dict(full=rays.base.render(rgb,'stretch'),
                    **{key:rays.render(rgb,value) for key,value in edges.items()})


def create(root,ds,name,workers):
    original = rays.base.read_meta()[name]
    n = len(ds.infos)
    training = name=='train'
    ids = {i:j for j,i in enumerate(ds.indices)}
    ensure(ds.training==training and len(ds)==len(ids) and ds.identity==original['raw_identity']
           and [r['token'] for r in ds.infos]==original['tokens']
           and [r['scene_name'] for r in ds.infos]==original['scenes']
           and list(ds.tokens)==original['anchors'],'Input geometry and source order must match v196')
    def open_array(key,shape,dtype):
        path = root/(name+'_'+key+'.npy')
        return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
    k,s2e = np.array(ds._k),np.array(ds._s2e)
    edges = {g:rays.cuts(k,s2e,g) for g in GRIDS}
    arrays = {'rgb_'+g:open_array('rgb_'+g,(n,6,256,704,3),np.uint8) for g in GRIDS}
    if training:
        for g in GRIDS:
            arrays['depth_'+g] = open_array('depth_'+g,(len(ds),6,16,44),np.float32)
    sha = sha256()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t in range(n):
            items = [(path,{g:edges[g][t,c] for g in GRIDS}) for c,path in enumerate(ds._images[t])]
            results = list(pool.map(decode,items))
            sha.update(np.stack([p['full'] for p in results]))
            if training and t in ids:
                lidar = np.fromfile(ds._lidar[t],np.float32).reshape(-1,5)[:,:3]
            for g in GRIDS:
                arrays['rgb_'+g][t] = np.stack([p[g] for p in results])
                if training and t in ids:
                    arrays['depth_'+g][ids[t]] = rays.returns(lidar,ds._lidar_pose[t],
                                                              s2e[t],ds._raw_k[t],edges[g][t])
            if (t+1)%48==0:
                print(name,t+1,'of',n,flush=True)
    ensure(sha.hexdigest()==original['full_rgb_sha256'],'JPEG observations have changed')
    for a in arrays.values():
        a.flush()
    return dict(full_rgb_sha256=sha.hexdigest(),raw_identity=ds.identity,frames=n,anchors=len(ids),
                edge_hash={g:sha256(e).hexdigest() for g,e in edges.items()},
                hashes={key:ar.digest(Path(a.filename)) for key,a in arrays.items()})


def signature():
    return dict(version='200.1',grids=list(GRIDS),sampling='linear',pillow=pillow,
                camera_manifest=ar.digest(rays.base.CACHE/'inputs.json'),
                code=ar.digest(Path(rays.__file__)))


def files(root=CACHE,*,verify=False):
    data = json.loads((root/'inputs.json').read_text())
    ensure(all(data.get(key)==value for key,value in signature().items()),'Registration changed')
    for name in ('train','test'):
        keys = {'rgb_'+g for g in GRIDS}
        if name=='train':
            keys |= {'depth_'+g for g in GRIDS}
        rec = data[name]
        ensure(set(rec['hashes'])==keys,'Unexpected raster content')
        if verify:
            for key,value in rec['hashes'].items():
                ensure(ar.digest(root/(name+'_'+key+'.npy'))==value,'Changed input data')
    return data,ar.digest(root/'inputs.json')


class Windows(ar.Windows):
    """Store original full K. Construct rays from the original K plus the arm, at runtime."""
    def __init__(self,pack,split,grid,reverse,*,root=CACHE,verify=True):
        ensure(grid in GRIDS and split in ('train','test') and type(reverse)==bool,'Unknown camera input')
        self.grid = grid
        self.reverse = reverse
        self.policy = grid+('_bgr' if reverse else '_rgb')
        data,self.input_sha = files(root,verify=verify)
        rec = data[split]
        master = rays.base.read_meta()[split]
        super().__init__(pack,split,verify=verify)
        tokens = master['tokens']
        lut = {t:j for j,t in enumerate(tokens)}
        ensure(rec['frames']==len(lut)==len(tokens) and rec['anchors']==len(self.ids)
               and [self.rows[j]['token'] for j in self.ids]==master['anchors']
               and rec['full_rgb_sha256']==master['full_rgb_sha256'],'Broken correspondence')
        # Exact registration for all frames, including history-only frames.
        by_token = {Path(p).parent.name:j for j,p in enumerate(pack['gt_paths'])}
        keys = [by_token[t] for t in tokens]
        e = rays.cuts(pack['K'][keys].numpy(),pack['s2e'][keys].numpy(),grid)
        ensure(sha256(e).hexdigest()==rec['edge_hash'][grid],'Camera edges differ between build and lift')
        def load(label,shape,dtype):
            path = root/(split+'_'+label+'_'+grid+'.npy')
            a = np.load(path,mmap_mode='c',allow_pickle=False)
            ensure(a.dtype==dtype and a.shape==shape,'Malformed array')
            return torch.from_numpy(a)
        frames = load('rgb',(len(lut),6,256,704,3),np.uint8)
        depth = load('depth',(len(self.ids),6,16,44),np.float32) if split=='train' else None
        for j,i in enumerate(self.ids):
            obs = self.rows[i]
            token = obs['token']
            q = lut[token]
            warm = bool(obs['image_valid'][0])
            ensure(keys[q]==i and warm==(q>0 and master['scenes'][q-1]==master['scenes'][q])
                   and (not warm or keys[q-1]==i-1),'Wrong history')
            obs['rgb'] = frames[q-1:q+1] if warm else torch.stack((torch.zeros_like(frames[q]),frames[q]))
            for back in range(int(warm)+1):
                for name in ('K','s2e'):
                    ensure(torch.equal(obs[name][1-back],pack[name][i-back]),'Registration mismatch')
            if split=='train':
                self.depth[token] = obs,depth[j]
            else:
                ensure(not self.depth and set(obs)==ar.adapter.INPUT_KEYS,'Evaluation leakage')

    def batch(self,ids):
        data = super().batch(ids)
        if self.reverse:
            data['rgb'] = data['rgb'].flip(-1)
        return data


def main(args):
    ensure(not torch.cuda.is_available() and not args.out.exists() and not args.report.exists(),
           'Require CPU and fresh paths')
    torch.set_num_threads(1)
    train,test = raw.build_datasets(args.root,'v1.0-mini')
    args.out.mkdir(parents=True,exist_ok=False)
    data = dict(**signature(),builder=ar.digest(Path(__file__)))
    for name,ds in (('train',train),('test',test)):
        data[name] = create(args.out,ds,name,args.workers)
    (args.out/'inputs.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    record,sha = files(args.out,verify=True)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as f:
        json.dump(dict(**record,input_sha256=sha),f,indent=2,allow_nan=False)
        f.write('\n')
    print('Prepared',sha,flush=True)


if __name__=='__main__':
    cli = ArgumentParser()
    cli.add_argument('--root',type=Path,required=True)
    cli.add_argument('--workers',type=int,default=3,choices=range(1,7))
    cli.add_argument('--out',type=Path,default=CACHE)
    cli.add_argument('--report',type=Path,default=Path('experiment_reports/v200_inputs.json'))
    main(cli.parse_args())
