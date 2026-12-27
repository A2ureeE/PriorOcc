"""One frozen M1 camera observer, two v211 time heads, and a CPU replay check.

The only imagery input is v211's FP32 six-view archive, for the same
unchanged encoder. This file has no alternate calibration or fitting path.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import camera_v216 as camera
from tools.eval import temporal_v211 as ref
from tools.eval import transport_probe_v119 as tp

stats,fp = camera.stats,ref.fp
SOURCE = Path('/mnt/d/数据/flashocc-r50-256x704.pth')
REFERENCE = Path('experiment_reports/v211_temporal')
SEEDS = (0,1)


def load(source):
    path = REFERENCE/'results.json'
    record = json.loads(path.read_text())
    modules = (ref,ref.cache,ref.space,ref.w,ref.score,ref.fp,ref.kernel,ref.ego_motion)
    hashes = {Path(m.__file__).name:ref.cache.digest(Path(m.__file__)) for m in modules}
    if (record['smoke'] or record['camera_clock']!='lidar' or record['train_anchors']!=206
        or record['teacher'] is not None or hashes!=record['program'] or
        record['archive']!=stats.digest(ref.cache.REPORT) or
        record['counts']!=stats.digest(REFERENCE/'counts.npz')):
        raise ValueError('Different spatial or temporal reference')
    model = ref.cache.ref.Reference(source).eval()
    if model.signature['checkpoint']!=record['source'] or model.depth.weight.device.type!='cpu':
        raise ValueError('Unexpected M1 model or device')
    pack = ref.train.b.input_cache(ref.train.ar.BASE,mmap=True)
    pack = {k:pack[k] for k in ('gt_paths','scenes','has_prev')}
    data = ref.split_data('test',pack)
    if len(data.ids)!=162 or len(data.anchors)!=138:
        raise ValueError('Wrong evaluation coverage')
    heads = []
    for seed in SEEDS:
        item = record['training'][str(seed)]
        if item['seed']!=seed or len(item['losses'])!=6:
            raise ValueError('Unfitted temporal head')
        restored = fp.PathHead.restore('fixed_flux',item['config']).eval()
        heads.append(restored)
    with np.load(REFERENCE/'counts.npz',allow_pickle=False) as z:
        expected = np.array([j in data.anchors for j in range(162)])
        if (tuple(z['modes'])!=ref.MODES or not np.array_equal(z['positions'],np.arange(162)) or
            not np.array_equal(z['indices'],data.ids) or not np.array_equal(z['anchor'],expected) or
            not np.array_equal(z['scenes'],data.scenes) or
            not np.array_equal(z['tokens'],data.geometry['tokens'])):
            raise ValueError('Changed token, horizon or scene')
        controls = dict(zip(ref.MODES,z['cm']))
    return model,heads,pack,data,controls


def infer(model,data,j):
    """No future image, extrinsic, label or time sample is read."""
    raw = ref.observation(model,data,j)
    if tuple(raw.shape)!=(200,200,16,18) or not torch.isfinite(raw).all():
        raise ValueError('Invalid single-frame logits')
    # v211 stored half probabilities for path_kernel; it re-normalizes at lookup.
    p = raw.softmax(-1).half().contiguous()
    return raw,p,tp.normalized(p),ref.get_pose(data.geometry,j)


def gather(now,old,table,selected):
    i,j = table[selected//16,:2].T.long()
    z = selected%16
    def take(volume,q):
        if volume is None:
            return now.new_zeros((len(selected),18))
        return volume.reshape(-1,18)[q.clamp_min(0)*16+z]*(q>=0)[:,None]
    local = now.reshape(-1,18)[selected]
    previous = torch.zeros_like(local) if old is None else old.reshape(-1,18)[selected]
    return (take(now,i),take(old,j),local,previous),(i,j,z)


def direct(head,a,b,c,d,k):
    """PathHead's normalized dual occupancy gate then its flux class decision."""
    return tp.fixed(a,b,c,d,head,k)


@torch.inference_mode()
def probe(source,out):
    if out.exists():
        raise FileExistsError(out)
    tic = monotonic()
    model,heads,pack,data,controls = load(source)
    rows = []
    previous = None
    for j,i in enumerate(data.ids[:3]):
        raw,current,now,odom = infer(model,data,j)
        old = previous[1] if previous is not None else None
        prior = previous[0] if previous is not None else torch.zeros_like(current)
        static = ref.static_labels(raw,odom)
        for k in range(5 if j in data.anchors else 1):
            indices,truth = camera.visible(pack,i+k)
            table = fp.indices(odom,k,200,200,'cpu')
            predictions = {'static':static[k].ravel()[indices]}
            differences = {'static':0}
            for seed,head in enumerate(heads):
                for arm in ('fitted','no_image_history'):
                    use = arm=='fitted'
                    name = arm+str(seed)
                    pair = (prior if use else torch.zeros_like(current),current)
                    parts = []
                    mismatches = 0
                    for ids in torch.from_numpy(indices).split(16384):
                        expected = head.decide(fp.query(pair,table,ids),k)
                        x,_ = gather(now,old if use else None,table,ids)
                        labels = direct(head,*x,k)
                        mismatches += int((labels!=expected).sum())
                        parts.append(labels.numpy())
                    predictions[name] = np.concatenate(parts)
                    differences[name] = mismatches
            for name,pred in predictions.items():
                actual = camera.counts(truth,pred)
                archive = controls[name][j,k]
                if not np.array_equal(actual.sum(1),archive.sum(1)):
                    raise ValueError('Different visible support')
                rows.append((i,k,name,len(indices),differences[name],int(abs(actual-archive).sum()//2)))
        previous = current,now
        print('probe',i,len(rows),round(monotonic()-tic,1),flush=True)
    if any(r[4] for r in rows):
        raise ValueError('CPU readout disagrees with direct PathHead '+str(sum(r[4] for r in rows)))
    out.mkdir(parents=True)
    stats.write(out/'parity.csv',('anchor','step','method','visible','direct_mismatch','cuda_count_distance'),rows)
    files = (__file__,tp.__file__,fp.__file__,camera.__file__,REFERENCE/'results.json',
             REFERENCE/'counts.npz',ref.cache.REPORT,source)
    meta = dict(inputs={str(q):stats.digest(Path(q)) for q in files},table=stats.digest(out/'parity.csv'),
                threads=torch.get_num_threads(),seconds=monotonic()-tic)
    (out/'run.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print('pairs',len(rows),'direct mismatch',sum(r[4] for r in rows),'GPU distance',sum(r[5] for r in rows))


if __name__=='__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=SOURCE)
    cli.add_argument('--out',type=Path,default=Path('experiment_reports/v220/probe'))
    opt = cli.parse_args()
    camera.initialize()
    probe(opt.source,opt.out)
