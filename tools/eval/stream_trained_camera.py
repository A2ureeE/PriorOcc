"""Run fine-tuned joint checkpoints directly on one new set of six JPEGs.

For deployment use load_stream() with a .pt file and its JSON metadata.
The CLI additionally loads registered calibration, RGB reference bytes and
occupancy labels to audit this streaming path against the two-frame scorer.
"""
from argparse import ArgumentParser
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train
from tools.eval.stream_priorocc import Stream
from tools.eval.camera_ingest import CameraReader
from tools.eval.mini_scores import Writer
from tools.eval import report_priorocc_joint as report
from tools.eval.export_rgb_windows import digest


def load_core(file,meta):
    """No teacher, original backbone file, feature cache or optimizer required."""
    if (digest(file)!=meta['sha256'] or meta['ego']!='acceleration' or
            meta['model'] not in (train.BASE_MODEL,'Real_v109_both')):
        raise ValueError('Unexpected checkpoint or motion policy')
    state = torch.load(file,map_location='cpu',weights_only=True)
    core = train.ar.core.CameraStudentCore(meta['model'],state)
    core.use_history = meta.get('use_history',True)
    core.load_state_dict(state,strict=True)
    train.restore_inference(core,meta)
    return core.eval()


def load_stream(file, *, fused=False):
    """Load a single stream. The optional fused lift is CUDA inference only."""
    file = Path(file)
    meta = json.loads(file.with_suffix('.json').read_text())
    stream = Stream.from_student(load_core(file,meta).cuda())
    if fused:
        from tools.eval.lift_inference_v152 import FusedSpatial
        stream.model = FusedSpatial(stream.model)
    return stream


def host_usage():
    status = Path('/proc/self/status')
    if not status.exists():
        return {}
    return {r.split(':')[0]:int(r.split()[1])/1024. for r in status.read_text().splitlines()
            if r.startswith(('VmRSS:','VmHWM:','RssAnon:','RssFile:'))}


def summary(rows):
    times = np.array([row['elapsed_ms'] for row in rows if row['hot']])
    if (len(rows)!=162 or len(times)!=154 or len({row['id'] for row in rows})!=162
            or not np.all(np.isfinite(times)&(times>0))):
        raise ValueError('Need a complete fold with two warmup frames per scene')
    return dict(n=len(times),median_ms=np.median(times),p90_ms=np.percentile(times,90),
                mean_ms=times.mean(),fps=1000./times.mean())


class ReusableFrames:
    """Synchronous streaming only. Views of the CPU result expire on next copy."""
    def __init__(self):
        self.host = torch.empty((6,256,704,3),dtype=torch.uint8,pin_memory=True)
        self.device = torch.empty_like(self.host,device='cuda')
        self.labels = torch.empty((5,200,200,16),dtype=torch.uint8,pin_memory=True)

    def read(self,reader,files):
        reader.collect_into(reader.submit(files),self.host)
        return self.device.copy_(self.host)

    def copy(self,result):
        return self.labels.copy_(result).numpy()


def predictions(model,test,files,reader,rows,stage=None):
    length = 0
    for j,i in enumerate(test.ids):
        row = test.rows[i]
        delta = gap = None
        if row['image_valid'][0]:
            delta = row['prev2cur'][1].numpy()
            gap = float(row['gaps'][1])
        else:
            length = 0
        if bool(length)!=bool(row['image_valid'][0]):
            raise ValueError('Bad scene boundary')
        s2e,k = row['s2e'][1],row['K'][1]
        torch.cuda.synchronize()
        t = time.perf_counter()
        views = reader(files[i]) if stage is None else stage.read(reader,files[i])
        out = model.push_pixels(views,s2e,k,delta,elapsed=gap)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter()-t)*1000.
        if not torch.equal(views if stage is None else stage.host,row['rgb'][1]):
            raise ValueError('JPEG reader and training pixels differ')
        if out.dtype!=torch.uint8 or out.shape!=(5,200,200,16):
            raise ValueError('Wrong 3D or 4D output')
        rows.append(dict(id=i,elapsed_ms=elapsed,hot=length>=2))
        if (j+1)%20==0 or j==len(test.ids)-1:
            rows[-1]['host_mib'] = host_usage()
            print('Frame',j+1,rows[-1]['host_mib'],flush=True)
        length += 1
        pred = out.cpu().numpy() if stage is None else stage.copy(out)
        del out
        yield j,row['token'],pred


@torch.inference_mode()
def run(args):
    from tools.eval.bench_camera_ingest import paths,live
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    records = live.seg.source.build_index()
    scenes = [r['scene'] for r in records]
    pack = dict(scenes=scenes,gt_paths=[r['gt_path'] for r in records],
                has_prev=[j>0 and scene==scenes[j-1] for j,scene in enumerate(scenes)])
    test = train.ar.Windows(pack,'test')
    files = {i:paths(records[i]) for i in test.ids}
    labels,masks = train.score_targets(pack,test.ids)
    fused = getattr(args,'fused',False)
    deployment = {}
    if fused:
        from tools.eval import lift_inference_v152 as fast
        deployment = dict(implementation='fused',kernel_hash=digest(Path(fast.__file__)))
    args.out.mkdir(parents=True,exist_ok=False)
    results,folders = [],[]
    for mode in args.modes:
        root = args.out/(mode+('_reuse' if args.reuse else '_jpeg')+('_fused' if fused else ''))
        with CameraReader() as reader,Writer(root,pack,test.ids) as writer:
            stage = ReusableFrames() if args.reuse else None
            for seed in (0,1):
                file = args.work/mode/f'student_{seed}.pt'
                meta = json.loads(file.with_suffix('.json').read_text())
                if (meta['mode']!=mode or meta['seed']!=seed or meta['fold']!=5 or
                        meta['windows']!=digest(train.ar.MANIFEST)):
                    raise ValueError('Expected matching recipe and calibration')
                model = load_stream(file,fused=fused)
                rows = []
                torch.cuda.reset_peak_memory_stats()
                writer.score(dict(meta,stream='current JPEG and one cached posterior',reuse=args.reuse,
                                  **deployment),
                             labels,masks,predictions(model,test,files,reader,rows,stage))
                peak = torch.cuda.max_memory_allocated()/2**20
                result = dict(mode=mode,seed=seed,peak_mib=peak,**deployment,**summary(rows))
                print(result,flush=True)
                results.append(dict(result,rows=rows))
                with (root/f'times_{seed}.json').open('x') as f:
                    json.dump(results[-1],f,indent=2,allow_nan=False)
                del model
                gc.collect()
                torch.cuda.empty_cache()
        folders += [args.reference/mode,root]
    report.run(folders,args.out/'summary',leave_one_out=True)
    with (args.out/'timing.json').open('x') as f:
        json.dump(results,f,indent=2,allow_nan=False)


if __name__=='__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--work',type=Path,default=Path('work_dirs/v131_finetune'))
    ap.add_argument('--reference',type=Path,default=Path('experiment_reports/v131'))
    ap.add_argument('--out',type=Path,default=Path('experiment_reports/v137'))
    ap.add_argument('--modes',choices=train.MODES+('winner','now','joint','longer','reflect',
                    'local','ray','shift','cover','mirror','mentor','group','row','soft','stop',
                    'guard','project','protect','paired','unpaired','raymean','nopair','mean_nopair'),
                    nargs='+',default=train.MODES)
    ap.add_argument('--reuse',action='store_true')
    ap.add_argument('--fused',action='store_true',help='Opt in to the v152 CUDA inference lift')
    args = ap.parse_args()
    run(args)
