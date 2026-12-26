"""Separate host conversion, posterior streaming, and evaluation memory."""
from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval.stream_trained_camera import host_usage,load_stream
from tools.eval import stream_priorocc as inference
from tools.eval.camera_ingest import CameraReader
from tools.eval.bench_camera_ingest import paths,live


def compare(old,new,out):
    """Compare *counts*, not exact label flips, on identical frame lists."""
    def load(root):
        with gzip.open(root/'counts.csv.gz','rt') as stream:
            rows = list(csv.reader(stream))[1:]
        keys = np.array([r[:6] for r in rows])
        counts = np.array([r[6:] for r in rows],dtype=np.int64).reshape(-1,18,18)
        stats = []
        for seed in (0,1):
            data = json.loads((root/f'times_{seed}.json').read_text())
            rows = data['rows']
            first,last = rows[19]['host_mib'],rows[-1]['host_mib']
            stats.append(dict(seed=seed,from20_mib=first['RssAnon'],end_mib=last['RssAnon'],
                change_mib=last['RssAnon']-first['RssAnon'],ms=data['median_ms'],fps=data['fps'],
                peak_cuda_mib=data['peak_mib']))
        return keys,counts,stats
    a,x,before = load(old)
    b,y,after = load(new)
    if (len(a)!=1428 or not np.array_equal(a,b) or not np.array_equal(x.sum(2),y.sum(2))):
        raise ValueError('Unexpected frame, support or temporal alignment')
    l1 = np.abs(x-y).sum((1,2))
    data = dict(reference=before,reuse=after,visible=int(x.sum()),groups=len(a),
                changed_groups=int((l1>0).sum()),half_l1=int(l1.sum()//2),
                per_step=[int(l1[a[:,5]==str(k)].sum()//2) for k in range(5)])
    with out.open('x') as f:
        json.dump(data,f,indent=2,allow_nan=False)


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.out.exists() or args.steps<20:
        raise ValueError('Use a fresh path and at least twenty frames')
    source = live.seg.source.build_index()
    files = paths(source[0])
    base = live.bench.input_cache(Path('work_dirs/v86_rgb.pt'),mmap=True)
    s2e,k = base['s2e'][0],base['K'][0]
    delta = np.eye(4,dtype=np.float32)
    rows = []
    with CameraReader() as reader:
        views = reader(files)
        def prep(x,staged):
            return inference.normalized(x.to('cuda') if staged else x,'cuda')
        a,b = prep(views,False),prep(views,True)
        if a.stride()!=b.stride() or not torch.equal(a,b):
            raise ValueError('Staging changed normalization')
        model = load_stream(args.checkpoint)
        means = {}
        for test in args.tests:
            model.reset()
            times = []
            data = a
            for i in range(args.steps):
                torch.cuda.synchronize()
                t = time.perf_counter()
                if test in ('host','staged','reader','reader_staged'):
                    data = prep(reader(files) if test.startswith('reader') else views,test.endswith('staged'))
                elif test=='pixels':
                    data = model.push_pixels(views,s2e,k,delta if i else None,elapsed=.5 if i else None)
                else:
                    rgb = a if test=='model' else prep(views,True)
                    points = inference.tr.bench.make_frustum_ego(s2e,k,'cuda')
                    data = model.push(rgb,points,delta if i else None,elapsed=.5 if i else None)
                    if test=='copy':
                        array = data.cpu().numpy()
                        assert array.shape==(5,200,200,16)
                torch.cuda.synchronize()
                times.append(1000.*(time.perf_counter()-t))
                if i in (0,9,args.steps-1) or (i+1)%40==0:
                    rows.append(dict(test=test,frame=i+1,**host_usage()))
            r = [x for x in rows if x['test']==test]
            means[test] = dict(median_ms=np.median(times[10:]),
                               anonymous_growth_mib=r[-1]['RssAnon']-r[1]['RssAnon'])
            print(test,means[test],flush=True)
            if r[-1]['RssAnon']>6000:
                raise RuntimeError('Stop before reaching host memory limit')
    with args.out.open('x') as f:
        json.dump(dict(summary=means,snapshots=rows,steps=args.steps,same_values_and_strides=True),
                  f,indent=2,allow_nan=False)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,default=Path('work_dirs/v131_finetune/open/student_0.pt'))
    ap.add_argument('--steps',type=int,default=80)
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v142_memory.json'))
    tests = ('host','staged','model','pixels','upload','copy','reader','reader_staged')
    ap.add_argument('--tests',nargs='+',choices=tests,default=tests)
    ap.add_argument('--compare',nargs=2,type=Path)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare,args.out)
    else:
        run(args)
