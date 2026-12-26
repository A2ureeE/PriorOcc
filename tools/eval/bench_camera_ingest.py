"""Compare the legacy threaded OpenCV->PIL path to single-pass PIL per view.

Running this CPU-only checks actual bytes and time on 48 frames. File-system
cache and CPU load can affect results. It is not a detector FPS measurement.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import bench_live_prior as live, camera_ingest as fast


def reference(pool,paths):
    original = list(pool.map(live.seg.read_rgb,[(p,) for p in paths]))
    return torch.from_numpy(np.stack(list(pool.map(live.resize_rgb,original))))


def paths(rec):
    if tuple(c['name'] for c in rec['cams'])!=tuple(live.seg.source.CAM_ORDER):
        raise ValueError('Unexpected camera order')
    return [c['img_path'] for c in rec['cams']]


def clips(records,count):
    scenes = [s['scene'] for s in records]
    ids,_ = live.bench.scene_split(scenes,5)
    return list(live.clips(scenes,ids,count))


def timed(reader,files):
    start = time.perf_counter()
    data = reader(files)
    return data,1000*(time.perf_counter()-start)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    live.seg.cv2.setNumThreads(1)
    records = live.seg.source.build_index()
    groups = clips(records,6)
    rows = []
    digest = hashlib.sha256()
    with fast.CameraReader() as reader, ThreadPoolExecutor(max_workers=6) as pool:
        funcs = {'opencv':lambda files:reference(pool,files),'pillow':reader}
        for k,group in enumerate(groups):
            for j,i in enumerate(group):
                start = (k+j)%2
                files = paths(records[i])
                order = list(funcs)[::1-2*start]
                result = {m:timed(funcs[m],files) for m in order}
                a,c = [result[m][0] for m in funcs]
                if not torch.equal(a,c):
                    raise ValueError(f'Changed {(a!=c).sum().item()} RGB values in frame {i}')
                digest.update(memoryview(c.numpy()))
                rows.append(dict(frame=i,measured=j>=2,first=order[0],
                                 **{m:v[1] for m,v in result.items()}))
    summary = dict(frames=len(rows),images=len(rows)*6,pixel_mismatches=0,
                   sha256=digest.hexdigest(),measured=sum(r['measured'] for r in rows),
                   protocol='CPU read+RGB resize; six workers each, alternating order. Fold 5 train only.')
    for m in funcs:
        summary[m] = live.seg.latency([r[m] for r in rows if r['measured']])
    with out.open('x') as f:
        json.dump(dict(**summary,raw=rows),f,indent=2,allow_nan=False)
        f.write('\n')
    print(summary)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v114_ingest.json'))
    run(parser.parse_args().out)
