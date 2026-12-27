"""CPU DataLoader profile with current student dependencies in every spawned worker.

This diagnostic reads actual windows and projects training-only LiDAR. There is
no model, pinning, GPU transfer, prediction or output-grid archive. A strided
fingerprint confirms that sampled contents and order match across loaders.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import windows_v173 as windows, audit_windows_v173 as audit
# Import the same camera-training dependency tree in spawned workers as the
# single-GPU entry point. No training or CUDA call is made here.
from tools.eval import train_camera_mini as training
from tools.eval.tables_v173 import check


class CounterSink:
    """Count serialized bytes without keeping a second copy of the split."""
    def __init__(self):
        self.size = 0

    def write(self, value):
        n = memoryview(value).nbytes
        self.size += n
        return n


def serialized(obj):
    sink = CounterSink()
    pickle.Pickler(sink, protocol=pickle.DEFAULT_PROTOCOL).dump(obj)
    return sink.size


def memory():
    with open('/proc/self/smaps_rollup') as f:
        data = {line.split(':')[0]: int(line.split()[1]) for line in f
                if line.startswith(('Pss:', 'Rss:', 'Private_Clean:', 'Private_Dirty:'))}
    return dict(pid=os.getpid(), pss_mib=data['Pss']/1024, rss_mib=data['Rss']/1024,
                private_mib=(data['Private_Clean']+data['Private_Dirty'])/1024,
                hwm_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


def process():
    cv2 = sys.modules.get('cv2')
    try:
        from threadpoolctl import threadpool_info
        blas = [dict(api=t['internal_api'], threads=t['num_threads'])
                for t in threadpool_info() if t['user_api'] == 'blas']
    except ImportError:
        blas = None
    return dict(torch=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                opencv=cv2.getNumThreads() if cv2 else None, blas=blas,
                cuda=torch.cuda.is_initialized())


PROCESS = None


def measured(samples):
    global PROCESS
    if PROCESS is None:
        PROCESS = process()
    batch = windows.collate(samples)
    return batch, memory(), PROCESS


def shm():
    snapshot = os.statvfs('/dev/shm')
    return snapshot.f_blocks*snapshot.f_frsize, snapshot.f_bavail*snapshot.f_frsize


def fingerprint(batch):
    h = sha256()
    for key in sorted(batch):
        value = batch[key]
        h.update(key.encode())
        if isinstance(value, torch.Tensor):
            x = value.numpy()
            h.update(str((x.dtype, x.shape)).encode())
            stride = 4096 if key in ('rgb','gt','mask') else 1
            h.update(np.ascontiguousarray(x.reshape(-1)[::stride]))
        else:
            h.update(json.dumps(value, separators=(',', ':')).encode())
    return h.hexdigest()


def subset(ds, count, size, seed):
    if ds.training:
        order = training.batches(list(ds.ids), seed, 0, size)
    else:
        order = [list(range(i, min(i+size, len(ds)))) for i in range(0, len(ds), size)]
    check(5 <= count <= len(order), 'Use at least five batches within the split')
    return order[:count-1]+[order[-1]]


def profile(ds, order, workers, seed):
    total, free = shm()
    slot = max(map(len, order))*(6489410+(6400000 if ds.training else 0))
    if workers:
        check(free >= (2*workers+1)*slot, 'Insufficient /dev/shm for the prefetched and active batches')
    start = perf_counter()
    loader = DataLoader(ds, batch_sampler=order, num_workers=workers, collate_fn=measured,
            generator=torch.Generator().manual_seed(seed), pin_memory=False,
            **(dict(prefetch_factor=2, multiprocessing_context='spawn',
                    worker_init_fn=windows.worker_init) if workers else {}))
    stream = iter(loader)
    ready = perf_counter()
    threads, peak, rows = {}, defaultdict(float), []
    for b, ids in enumerate(order):
        before = perf_counter()
        batch, status, info = next(stream)
        decoded = perf_counter()
        pid = status['pid']
        threads[pid] = info
        check(not info['cuda'] and info['torch'] == 1 and info['interop'] == 1,
              'Worker threading or device drift')
        check(batch['token'] == [ds.tokens[j] for j in ids], 'Reordered batch')
        if ds.training:
            batch['depth'] = windows.adapter['prepare_targets'](batch, ds, 'cpu').lidar_depth
        else:
            # The rolling evaluation cache reads each GT once. Match the total
            # read count for these selected frames, no future GT in the batch.
            check(set(batch) == windows.adapter['INPUT_KEYS'], 'Unexpected supervision')
            for i in ids:
                ds.targets(i)
        side = perf_counter()
        signature = fingerprint(batch)
        parent = memory()
        _, now = shm()
        peak[pid] = max(peak[pid], status['pss_mib'])
        peak[parent['pid']] = max(peak[parent['pid']], parent['pss_mib'])
        row = dict(split=ds.split, workers=workers, batch=b, n=len(ids), pid=pid,
                   worker_private_mib=status['private_mib'], worker_pss_mib=status['pss_mib'],
                   worker_hwm_mib=status['hwm_mib'], parent_pss_mib=parent['pss_mib'],
                   parent_hwm_mib=parent['hwm_mib'], shm_growth_mib=(free-now)/2**20,
                   blocked_s=decoded-before, target_s=side-decoded,
                   fingerprint=signature, start=before-start, end=perf_counter()-start)
        rows.append(row)
        del batch
    stop = perf_counter()
    check(next(stream, None) is None, 'Excess loader results')
    finished = perf_counter()
    check(len(threads) == max(1, workers), 'Unobserved worker')
    # Two warmup batches. Hold the last batch out even when it is full, to
    # avoid a partial-batch or shutdown advantage in the throughput report.
    steady = rows[2:-1]
    n = sum(r['n'] for r in steady)
    elapsed = steady[-1]['end']-steady[0]['start']
    result = dict(split=ds.split, workers=workers, first_batch_s=rows[0]['end'],
                  iterator_setup_s=ready-start, shutdown_s=finished-stop,
                  samples=sum(map(len, order)), last_batch=len(order[-1]),
                  wall_s=finished-start, steady_windows=n, steady_s=elapsed, windows_per_s=n/elapsed,
                  steady_wait_s=sum(r['blocked_s'] for r in steady),
                  steady_target_s=sum(r['target_s'] for r in steady),
                  peak_pss_sum_mib=sum(peak.values()), peak_parent_mib=max(r['parent_hwm_mib'] for r in rows),
                  peak_shm_growth_mib=max(r['shm_growth_mib'] for r in rows),
                  initial_shm_free_mib=free/2**20, shm_size_mib=total/2**20)
    return result, rows, threads


def run(args):
    check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        check(os.environ.get(name) == '1', 'Launch with '+name+'=1')
    check(not args.out.exists(), 'Use a fresh output directory')
    windows.worker_init(0)
    train, val = windows.build_datasets(args.root, args.version, check_files=False)
    info = dict(train=train.identity, val=val.identity, version=args.version, torch=str(torch.__version__),
                serialized_bytes={d.split: serialized(d) for d in (train, val)}, parent=process(),
                method='spawn, CPU, no pinning, prefetch 2, synchronous target-side reads, sample hashes',
                seed=args.seed, batch_size=args.batch, trial_batches=args.batches)
    all_rows, summaries = [], []
    for ds, order_workers in ((train, [0,2]), (val, [2,0])):
        order = subset(ds, args.batches, args.batch, args.seed)
        support = None
        for workers in order_workers:
            report, rows, settings = profile(ds, order, workers, args.seed)
            keys = [(r['batch'],r['n'],r['fingerprint']) for r in rows]
            check(keys == (support if support is not None else keys), 'Input drift across workers')
            support = keys
            all_rows.extend(rows)
            summaries.append(report)
            info[f'{ds.split}_{workers}'] = dict(settings)
            print(report, flush=True)
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    args.out.mkdir(exist_ok=False, parents=True)
    audit.save(args.out/'timing.csv', all_rows)
    audit.save(args.out/'throughput.csv', summaries)
    (args.out/'processes.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--version', default='v1.0-trainval')
    p.add_argument('--out', type=Path, default=Path('experiment_reports/v173_loader'))
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--batches', type=int, default=14)
    p.add_argument('--seed', type=int, default=0)
    run(p.parse_args())
