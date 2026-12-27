"""Build alternative camera crops without changing scene membership or any target grids."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json
import sys
import numpy as np
from PIL import Image, __version__ as pillow
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as c, windows_v173 as raw

ar,ensure = c.ar,c.ensure


def decode(path):
    with Image.open(path) as im:
        rgb = im.convert('RGB')
        return {k:c.render(rgb,k) for k in c.GRIDS}


def build(root,pack,ds,name,workers):
    legacy = ar.Windows(pack,name)
    training = name=='train'
    anchors = {i:j for j,i in enumerate(ds.indices)}
    n = len(ds.infos)
    scenes = [r['scene_name'] for r in ds.infos]
    tokens = [r['token'] for r in ds.infos]
    ensure(ds.training==training and len(legacy.ids)==len(ds) and len(anchors)==len(ds)
           and (ds._size==np.array([900,1600])).all() and len(set(tokens))==n,
           'Nonstandard split, sensor size or training support')
    ensure(tuple(legacy.rows[i]['token'] for i in legacy.ids)==ds.tokens,'Window order changed')
    def new(key,dims,dtype):
        path = root/(name+'_'+key+'.npy')
        return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=dims)
    modes = [x for x in c.GRIDS if x!='stretch']
    targets = {'image_'+k:new('image_'+k,(n,6,256,704,3),np.uint8) for k in modes}
    if training:
        targets.update({'range_'+k:new('range_'+k,(len(ds),6,16,44),np.float32) for k in modes})
    fingerprint = sha256()
    previous = None
    verified = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(n):
            pixels = list(pool.map(decode,ds._images[i]))
            original = np.stack([p['stretch'] for p in pixels])
            fingerprint.update(original)
            for grid in modes:
                targets['image_'+grid][i] = np.stack([p[grid] for p in pixels])
            if i in anchors:
                j = anchors[i]
                row = legacy.rows[legacy.ids[j]]
                warm = bool(i and scenes[i-1]==scenes[i])
                check_prev = previous if warm else np.zeros_like(original)
                ensure(bool(row['image_valid'][0])==warm and np.array_equal(row['rgb'][1].numpy(),original)
                       and np.array_equal(row['rgb'][0].numpy(),check_prev)
                       and np.array_equal(row['K'][1].numpy(),ds._k[i])
                       and np.array_equal(row['s2e'][1].numpy(),ds._s2e[i]),
                       'Original frame differs from registered RGB inputs')
                if training:
                    ensure(ds._lidar[i]==row['lidar_path'],'Wrong LiDAR return source')
                    points = np.fromfile(ds._lidar[i],np.float32).reshape(-1,5)[:,:3]
                    args = (points,ds._lidar_pose[i],ds._s2e[i],ds._raw_k[i])
                    z = c.returns(*args,'stretch')
                    old = legacy.depth[tokens[i]][1]
                    ensure(np.array_equal(z,old.numpy()),'Original range bins differ')
                    for grid in modes:
                        targets['range_'+grid][j] = c.returns(*args,grid)
                verified += 1
            previous = original
            if (i+1)%36==0:
                print(name,'rendered',i+1,'of',n,flush=True)
    ensure(verified==len(ds),'Did not verify all windows')
    hashes = {}
    for key,array in targets.items():
        array.flush()
        hashes[key] = ar.digest(Path(array.filename))
    print('Verified',name,len(ds),flush=True)
    return dict(tokens=tokens,scenes=scenes,anchors=list(ds.tokens),raw_identity=ds.identity,
                full_rgb_sha256=fingerprint.hexdigest(),hashes=hashes)


def main(args):
    ensure(not torch.cuda.is_available() and not args.out.exists(),'Require CPU and a new destination')
    torch.set_num_threads(1)
    train,test = raw.build_datasets(args.root,'v1.0-mini')
    pack = ar.b.input_cache(ar.BASE,mmap=True)
    args.out.mkdir(parents=True,exist_ok=False)
    result = dict(format='v196.1',archive=ar.digest(ar.MANIFEST),grids=c.GRIDS,pillow=pillow,
                  camera=ar.digest(Path(c.__file__)),builder=ar.digest(Path(__file__)))
    for ds,name in ((train,'train'),(test,'test')):
        result[name] = build(args.out,pack,ds,name,args.workers)
    ensure(not set(result['train']['tokens'])&set(result['test']['tokens']),'Overlapping scenes')
    (args.out/'inputs.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    args.report.parent.mkdir(parents=True,exist_ok=True)
    public = {k:v for k,v in result.items() if k not in ('train','test')}
    for name in ('train','test'):
        rec = result[name]
        public[name] = dict(anchors=len(rec['anchors']),frames=len(rec['tokens']),
                            scenes=sorted(set(rec['scenes'])),hashes=rec['hashes'],
                            raw_identity=rec['raw_identity'],full_rgb_sha256=rec['full_rgb_sha256'])
    public['input_sha256'] = ar.digest(args.out/'inputs.json')
    with args.report.open('x') as f:
        json.dump(public,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3,choices=range(1,7))
    p.add_argument('--out',type=Path,default=c.CACHE)
    p.add_argument('--report',type=Path,default=Path('experiment_reports/v196_inputs.json'))
    main(p.parse_args())
