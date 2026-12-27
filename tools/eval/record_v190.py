"""Record causal v150/reflect and v174 outputs for independent ground scoring.

The only model inputs are camera images, calibration and observed odometry.
Each current-view support map is formed before selecting any scoring voxel.
Trajectory and event annotations are never loaded in this program.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import ground_v190 as truth
from tools.eval import reflect_v174 as prior

base,stats,ar = prior.replay.base,prior.stats,prior.ar
LEVELS = ('surface_class','surface_z','ring_class','ring_z','has_car')
OUTPUTS = ('still','forward')


def surface_map(labels):
    """Highest predicted surface and a 5x5 perimeter majority at every XY.

    Ignore the scoring visibility mask. This is a fixed readout of the
    current spatial student only. Other classes cannot cast surface votes.
    """
    if labels.shape!=truth.GRID or not np.issubdtype(labels.dtype,np.integer):
        raise ValueError('Unexpected spatial output')
    height = np.arange(truth.NZ)
    ground = (labels>=11)&(labels<=14)
    z = np.where(ground,height,-1).max(-1)
    c = np.take_along_axis(labels.astype(np.int16),z.clip(min=0)[...,None],axis=2)[...,0]
    c[z<0] = -1
    code = np.where(c>=0,c*truth.NZ+z,-1)
    padded = np.pad(code,2,mode='constant',constant_values=-1)
    vote = np.stack([padded[i:i+200,j:j+200].ravel() for i in range(5) for j in range(5)
                     if i in (0,4) or j in (0,4)],1)
    rc,rz = truth.majority(vote)
    car = (labels==4).any(2)
    return np.stack([c.ravel(),z.ravel(),rc,rz,car.ravel()],1).astype(np.int8)


def source_counts(folder,seed,checkpoint):
    source = folder/f'seed_{seed}'
    record = json.loads((source/'run.json').read_text())
    path = source/'counts.csv.gz'
    if stats.digest(path)!=record['outputs'][path.name] or record['checkpoint']!=checkpoint:
        raise ValueError('Unmatched v174 replay')
    cm = {}
    for r in stats.read(path):
        if r['method'] not in OUTPUTS:
            continue
        key = r['scene'],int(r['anchor']),int(r['target_frame']),int(r['step']),r['method']
        if key in cm:
            raise ValueError('Duplicate confusion')
        cm[key] = np.array([int(r[v]) for v in stats.CM]).reshape(18,18)
    return cm,record['support'],(source/'run.json',path)


@torch.inference_mode()
def run(root,cache,reference,seed,producer=None):
    folder,archive = root/f'seed_{seed}',cache/f'seed_{seed}'
    if folder.exists() or archive.exists()!=(producer is not None):
        raise FileExistsError((folder,archive))
    tic = monotonic()
    pack,groups,ids,files,entries = base.load_split()
    manifest = json.loads(base.MANIFEST.read_text())
    for record in manifest['shards']:
        if record['phase']=='test' and base.digest(ar.ROOT/record['name'])!=record['sha256']:
            raise ValueError('Invalid image shard')
    state,meta = prior.replay.checkpoint('reflect',seed)
    cm,expected,sources = source_counts(reference,seed,meta['sha256'])
    model = ar.core.CameraStudentCore(meta['model'],state)
    model.load_state_dict(state,strict=True)
    del state
    model.eval()
    code = (__file__,truth.__file__,prior.__file__,prior.sparse.__file__,prior.full.__file__,
            prior.full.change.__file__,prior.full.shape.__file__,prior.full.m.tp.__file__,ar.__file__,ar.fp.__file__,ar.core.__file__,
            prior.replay.__file__,base.__file__,stats.__file__)
    inputs = {str(p):stats.digest(Path(p)) for p in (*code,*sources,base.MANIFEST)}
    support = sha256()
    rows = []
    ticks = Counter()
    if producer is None:
        archive.mkdir(parents=True)
    elif len(producer)!=64 or set(archive.glob('*.npz'))!={archive/f'{i}.npz' for i in ids}:
        raise ValueError('Incomplete producer identity or archived frames')
    for duo in groups:
        for seq in duo:
            previous = None
            scene = pack['scenes'][seq[0]]
            labels,masks = {},{}
            for j,i in enumerate(seq):
                targets = base.targets(seq,j)
                sample = base.window(i,entries,files)
                out = archive/f'{i}.npz'
                if producer is None:
                    current,odom,plans,_ = prior.infer(model,sample,previous,j,len(targets)>1)
                    predicted = current[0].float().argmax(-1).numpy()
                    contents = dict(surface=surface_map(predicted))
                    old = previous[0] if previous is not None else torch.zeros_like(current[0])
                    pair = old,current[0]
                else:
                    with np.load(out,allow_pickle=False) as saved:
                        contents = {name:saved[name] for name in saved.files}
                    if contents['surface'].shape!=(40000,len(LEVELS)):
                        raise ValueError('Incomplete surface map')
                    odom = (ar.fp.ego_motion.extrapolate(sample['prev2cur'].numpy(),
                            sample['gaps'].numpy(),'acceleration') if j>=2
                            else sample['prev2cur'][-1].numpy())
                del sample
                # Full-frame predictions and motions have been fixed. Only
                # now choose the sites at which to audit the pointwise head.
                actual = base.load_targets(files,targets,labels,masks)
                total = 0
                for k,(t,gt,visible) in enumerate(actual):
                    key = (scene,i,t,k)
                    valid = np.flatnonzero(visible&(gt<18))
                    support.update(str(key).encode())
                    support.update(valid.astype('<i8',copy=False).tobytes())
                    support.update(gt[valid].tobytes())
                    table = ar.fp.indices(odom,k,200,200,'cpu')
                    if producer is None:
                        interventions = {'forward':plans[k]['forward']} if k else {}
                        scores = prior.predict(model.head,pair,table,torch.from_numpy(valid),k,interventions)
                        forecast = np.stack([scores[m] for m in OUTPUTS])
                        contents[f'labels_{k}'] = forecast.astype(np.uint8)
                        contents[f'world_{k}'] = table[:,0].numpy().astype(np.int32)
                    else:
                        forecast = contents[f'labels_{k}'].astype(np.int64)
                        if (forecast.shape!=(2,len(valid)) or forecast.max()>17
                            or not np.array_equal(table[:,0].numpy(),contents[f'world_{k}'])):
                            raise ValueError('Changed support or world path')
                    result = prior.full.m.tp.confusion(gt[valid],forecast)
                    if any(not np.array_equal(cm.pop((*key,m)),h) for m,h in zip(OUTPUTS,result)):
                        raise ValueError('Mismatch against the frozen v174 controls')
                    ticks[k] += 1
                    total += len(valid)
                if producer is None:
                    np.savez_compressed(out,**contents)
                    previous = current
                    del old,pair,plans
                rows.append((scene,i,len(targets),total,stats.digest(out)))
                del contents,actual
                labels.pop(i)
                masks.pop(i)
                if (j+1)%8==0:
                    base.release_memory()
                if (j+1)%10==0:
                    print('ground',seed,scene,j+1,round(monotonic()-tic,1),round(base.memory_mib(),1),flush=True)
    if cm or ticks!=stats.COVERAGE or len(rows)!=len(ids):
        raise ValueError('Mismatched voxel support')
    folder.mkdir(parents=True)
    stats.write(folder/'frames.csv',('scene','anchor','windows','visible','archive'),rows)
    # The v169 digest also includes track membership. score_v190 verifies
    # both hashes independently after loading its annotation-side strata.
    info = dict(seed=seed,checkpoint=meta['sha256'],support=expected,inputs=inputs,
          visible_support=support.hexdigest(),archive_producer=producer or inputs[str(Path(__file__))],
          verified_existing=bool(producer),
          levels=LEVELS,outputs=OUTPUTS,frames=stats.digest(folder/'frames.csv'),windows=sum(ticks.values()),
          seconds=monotonic()-tic,threads=torch.get_num_threads(),peak_mib=base.memory_mib())
    (folder/'run.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print('checked',seed,sum(ticks.values()),round(info['seconds'],1),flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('experiment_reports/v190/replay'))
    parser.add_argument('--cache',type=Path,default=Path('work_dirs/v190_replay'))
    parser.add_argument('--reference',type=Path,default=Path('experiment_reports/v174/reflect'))
    parser.add_argument('--seeds',type=int,nargs='+',choices=(0,1),default=(0,1))
    parser.add_argument('--verify-existing',help='Producer code digest for a complete existing cache')
    args = parser.parse_args()
    truth.m.initialize(0)
    torch.set_num_interop_threads(1)
    for seed in args.seeds:
        run(args.root,args.cache,args.reference,seed,args.verify_existing)
