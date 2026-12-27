"""Past-only sparse tracking in the original six cropped RGB images."""
from pathlib import Path
from argparse import ArgumentParser
import sys
import time
import json
import cv2
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_v268 as motion, rays_v272 as ray, train_v265 as prior
x,cache,require,digest = motion.x,motion.camera.cache,motion.require,motion.digest
WORK = Path('work_dirs/v272_camera')
OUT = Path('experiment_reports/v272_camera.json')


def seed(packet,forecast,meta):
    n = meta['arms'].index('pair')
    v = forecast[n,0,meta['decisions'].index('mean')]
    return np.pad(v,((0,1),(0,0)))[packet['index']]


def signatures():
    files = [Path(__file__),Path(ray.__file__),Path(prior.__file__),prior.OUT/'summary.json',
             motion.OUT/'record.json',motion.camera.OUT,cache.OUT,prior.taps.taps.OUT,x.t.cache.REPORT]
    return {str(p):digest(p) for p in files}


def read(report=OUT):
    info = json.loads(report.read_text())
    require(info['inputs']==signatures(),'Different observation setup')
    return info['frames']


def load(frames,j,work=WORK):
    path = work/f'{j}.npz'
    require(digest(path)==frames[str(j)]['sha'],'Corrupt bearing measurements')
    with np.load(path,allow_pickle=False) as result:
        return dict(result)


def observation(rgb,d,j,prior):
    image,k,e = x.c.frame(d,j,'cpu')
    xyz = x.t.space.frustum(k,e)
    z = prior(image,xyz)[0]
    q = z.softmax(1).permute(0,2,3,1).numpy()
    gray = np.stack([cv2.cvtColor(v,cv2.COLOR_RGB2GRAY) for v in rgb[j].numpy()])
    return gray,k[0].numpy().astype(float),e[0].numpy().astype(float),q


@torch.inference_mode()
def main(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    require(not args.out.exists() and not args.work.exists(),'New observation only')
    d,_ = x.f.labels.open_train()
    folds = x.outer.grouping(d)
    rgb = x.t.cache.table.images('train')
    d.features = prior.taps.taps.read('pyramid')
    models = {f:prior.load('center',f,*x.outer.split(d,folds,f),6,'cpu') for f in range(4)}
    packets,layout = motion.camera.read()
    forecast,meta = motion.read()
    current = cache.read('train')
    folder = args.work
    folder.mkdir(parents=True)
    frames = {}
    tic = time.monotonic()
    for j in range(len(rgb)):
        now = observation(rgb,d,j,models[int(folds[j])])
        if j in d.anchors:
            require(d.scenes[j]==d.scenes[j-1] and folds[j]==folds[j-1] and
                    layout['stream'][str(j)]['fold']==folds[j],'Crossed image history')
            inputs = ray.support(cache.load('train',j,current))
            velocity = seed(packets[j],forecast[j],meta)
            pose = d.geometry['prev2cur'][j,-1].astype(float)
            dt = float(d.geometry['gaps'][j,-1])
            guess = velocity.reshape(-1,2)[inputs[0]]
            start = time.monotonic()
            cold = ray.observe(inputs,now,previous,pose,dt,np.zeros_like(guess))
            warm = ray.observe(inputs,now,previous,pose,dt,guess)
            elapsed = time.monotonic()-start
            for matches in [cold,warm]:
                require(np.isfinite(matches).all() and (matches[:,0]>=0.).all() and
                        (matches[:,0]<40000).all(),'Invalid optical observation')
            path = folder/f'{j}.npz'
            np.savez_compressed(path,cold=cold,warm=warm,seed=velocity)
            frames[j] = dict(sha=digest(path),columns=len(guess),cold=len(cold),warm=len(warm),ms=1000.*elapsed)
        previous = now
        if j%25==0:
            print(j,round(time.monotonic()-tic,2),flush=True)
    require(set(frames)==d.anchors,'Incomplete tracking')
    rec = dict(inputs=signatures(),frames=frames,opencv=cv2.__version__)
    args.out.write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    p = ArgumentParser()
    p.add_argument('--work',type=Path,default=WORK)
    p.add_argument('--out',type=Path,default=OUT)
    main(p.parse_args())
