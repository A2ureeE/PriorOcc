"""Prepare all chronological RGB frames, calibration and causal egomotion.

A split stores camera observations only. Labels and future information are
out of scope. The scoring side must use the same mini frame identities.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v196 as cam, registration_v197 as reg, windows_v173 as windows
from tools.eval import reference_v207 as ref

require = reg.require
digest = reg.digest
ROOT = Path('work_dirs/v211_trunk_fp32')
CAMERA_META = cam.CACHE/'inputs.json'
TOTAL = dict(train=242,test=162)
SAMPLES = dict(train=206,test=138)
KEYS = ('tokens','scenes','K','public','lidar','prev2cur','gaps')


def bind(ds,raw,rec,name):
    tokens = tuple(r['token'] for r in ds.infos)
    scenes = tuple(r['scene_name'] for r in ds.infos)
    require(tokens==tuple(rec['tokens']) and scenes==tuple(rec['scenes'])
            and ds.tokens==tuple(rec['anchors']) and len(tokens)==TOTAL[name]
            and len(set(tokens))==len(tokens),'Raster identity mismatch')
    poses = []
    calibration = []
    for i,token in enumerate(tokens):
        row = raw.frame(token)
        require(np.allclose(row['s2e'],ds._s2e[i],rtol=1e-5,atol=1e-5) and
                np.array_equal(row['hw'],ds._size[i]) and tuple(row['paths'][:6])==tuple(ds._images[i]),
                'Wrong optical calibration')
        # The original detector receives float32 world poses before a
        # double-precision relative transform. Reuse v207 exactly at this boundary.
        _,public = ref.calibration(row,'public','cpu')
        poses.append(public.numpy())
        calibration.append(row['K'])
    frame = dict(tokens=np.array(tokens),scenes=np.array(scenes),K=np.array(calibration,dtype=np.float32),
                 public=np.array(poses,dtype=np.float32),lidar=ds._s2e,prev2cur=ds._motion,gaps=ds._gaps)
    check(frame,name)
    return frame


def check(frame,name):
    n = TOTAL[name]
    shapes = [(n,),(n,),(n,6,3,3),(n,6,4,4),(n,6,4,4),(n,2,4,4),(n,2)]
    require(set(frame)==set(KEYS),'Unexpected frame data')
    for k,shape in zip(KEYS,shapes):
        x = frame[k]
        require(x.shape==shape and (x.dtype.kind=='U' if k in KEYS[:2] else np.isfinite(x).all()),
                'Frame shape, identifiers or numeric range')
    require(len(set(frame['tokens']))==n and len(set(frame['scenes']))==(6 if name=='train' else 4),
            'Unexpected scene count')
    for i,scene in enumerate(frame['scenes']):
        for j in (0,1):
            warm = i>=2-j and scene==frame['scenes'][i-2+j]
            gap = frame['gaps'][i,j]
            require((gap>0)==warm and (warm or gap==0.),'Gap not causal')
    require((frame['K'][:, :, [0,1],[0,1]]>0).all(),'Invalid focal length')


def open_geometry(name,root=ROOT):
    report = json.loads((root/'geometry.json').read_text())
    path = root/(name+'_geometry.npz')
    require(report['camera']==digest(CAMERA_META) and report['code']==digest(Path(__file__))
            and report['files'][name]==digest(path),'Unmatched geometry cache')
    with np.load(path,allow_pickle=False) as f:
        data = dict(f)
    check(data,name)
    return data


def images(name):
    meta = cam.read_meta()
    path = cam.CACHE/(name+'_image_cubic.npy')
    require(digest(path)==meta[name]['hashes']['image_cubic'],'Raster changed')
    array = np.load(path,mmap_mode='c',allow_pickle=False)
    require(array.shape==(TOTAL[name],6,256,704,3) and array.dtype==np.uint8,'Bad RGB array')
    return torch.from_numpy(array)


def main(source,root):
    training,development = windows.build_datasets(source,'v1.0-mini')
    meta = cam.read_meta()
    require(not set(meta['train']['tokens'])&set(meta['test']['tokens']),'Overlapping scenes')
    payload = {}
    for ds,name in ((training,'train'),(development,'test')):
        raw = reg.Raw(source,ds)
        data = bind(ds,raw,meta[name],name)
        require(images(name).size(0)==len(data['tokens']),'Camera count')
        payload[name] = data
    root.mkdir(parents=True,exist_ok=False)
    files = {}
    for name,data in payload.items():
        table = root/(name+'_geometry.npz')
        np.savez_compressed(table,**data)
        files[name] = digest(table)
    report = dict(files=files,camera=digest(CAMERA_META),code=digest(Path(__file__)),
                  labels=False,frames=TOTAL,cameras=windows.CAMERAS,
                  input_files={Path(k).name:digest(Path(k)) for k in (
                      windows.__file__,cam.__file__,reg.__file__,ref.__file__)})
    (root/'geometry.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    for name in TOTAL:
        open_geometry(name,root)
    print(files)


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT)
    args = p.parse_args()
    main(args.source,args.out)
