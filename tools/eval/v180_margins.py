"""Directly test the margins delivered to a matched height filter on real cameras.

Use 6 training scenes, 2 v96 spatial starts and their shared FlashOcc image
encoder. No training, GT, point-cloud or validation observation is needed.
"""
from argparse import ArgumentParser
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.eval import train_camera_mini as train, windows_v173 as windows, vertical_v180 as vertical
from tools.eval.audit_windows_v173 import save, file_hash
from tools.eval.tables_v173 import check


CONTROLS = ('coarse_z','product_z')
STAGES = ('raw','element_log','linear')
METRICS = ('total_pct','class_l1_pct','height_l1_pct','table_l1_pct')


def impulse(dtype,device):
    """Copy the exact prefilter table through the real zero-lag semantic kernel."""
    head = vertical.HeightReadout().to(device=device,dtype=dtype)
    with torch.no_grad():
        head.kernel[:,0,4] = 1.
    return head


def transform(m,mode,head):
    """The old elementwise log was applied AFTER the raw independence intervention."""
    raw = vertical.replace_coupling(m,mode)
    previous = torch.log1p(17*raw/(.25+raw.sum((1,2),keepdim=True)))
    actual, free = head.offsets(m,mode)
    expected = vertical.replace_coupling(4*m/(.25+m.sum((1,2),keepdim=True)),mode)
    check(torch.equal(actual,expected) and not free.count_nonzero(), 'Unexpected production filter input')
    return dict(raw=raw,element_log=previous,linear=actual)


def drift(reference,other):
    """L1 discrepancies are summed per pillar, never allowed to cancel spatially."""
    check(reference.shape == other.shape and reference.ndim == 3
          and reference.shape[1:] == (16,17) and torch.isfinite(reference).all()
          and torch.isfinite(other).all() and reference.min() >= 0 and other.min() >= 0,
          'Need matching nonnegative [N,16,17] tables')
    total = reference.sum(dtype=torch.float64)
    check(total > 0, 'No camera support')
    def pct(x):
        return float(100*x/total)
    def margin(dim):
        a = reference.sum(dim,dtype=torch.float64)
        b = other.sum(dim,dtype=torch.float64)
        return pct((a-b).abs().sum())
    return dict(total_pct=pct(other.sum(dtype=torch.float64)-total),
                class_l1_pct=margin(1),height_l1_pct=margin(2),
                table_l1_pct=pct((reference-other).abs().sum(dtype=torch.float64)))


@torch.inference_mode()
def measure(m):
    head = impulse(m.dtype,m.device)
    ref = transform(m,'joint_z',head)
    result = []
    for name in CONTROLS:
        changed = transform(m,name,head)
        for stage in STAGES:
            values = drift(ref[stage],changed[stage])
            if stage != 'element_log':
                check(max(values['class_l1_pct'],values['height_l1_pct']) < 1.e-4,
                      'Unexpected raw or linear margin discrepancy')
            result.append(dict(mode=name,stage=stage,**values))
    return result


def anchors(dataset):
    check(dataset.training and len(dataset.ordered_scenes) == 6, 'Expected the mini training partition')
    chosen = []
    for scene in dataset.ordered_scenes:
        group = [i for i in dataset.ids if dataset.scenes[i] == scene]
        check(group, 'A training scene has no valid starting point')
        chosen.append(group[len(group)//2])
    return chosen


def current(ds,i):
    """Decode only current views. Use the native student normalization and frustum."""
    g = ds.geometry(i)
    raw = windows.window['load_rgb'](dict(g,image_valid=(False,True)))[1]
    adapter = train.ar.adapter
    cam = [torch.from_numpy(g[key][1:]) for key in ('s2e','K')]
    frame = adapter.SpatialFrame(adapter.normalize_views(torch.from_numpy(raw)[None],'cpu'),
                                 adapter.frustum(*cam,'cpu'),None)
    return frame,sha256(raw).hexdigest()


@torch.inference_mode()
def run(args):
    check(not args.out.exists() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1',
          'Choose a fresh CPU-only run')
    start = perf_counter()
    windows.worker_init(0)
    ds,_ = windows.build_datasets(args.root,'v1.0-mini',check_files=False)
    ids = anchors(ds)
    sources = [Path(__file__),Path(vertical.__file__),Path(windows.__file__),
               Path(windows.window['__file__']),Path(train.ar.adapter.__file__),
               Path(train.ar.core.__file__),Path(train.b.__file__),
               Path(train.b.pv6.__file__),Path(train.b.pv7.__file__)]
    metadata = dict(training_partition=ds.identity,torch=str(torch.__version__),
                    code={p.name:file_hash(p) for p in sources},
                    backbone=file_hash(train.ar.BACKBONE),spatial={},inputs={})
    rows = []
    for seed in (0,1):
        torch.manual_seed(seed)
        student = f'{train.BASE_MODEL}_{seed}'
        source = train.TRAIN/(student+'.pth')
        old = json.loads((Path('experiment_reports/v150/reflect')/(student+'.json')).read_text())
        metadata['spatial'][seed] = file_hash(source)
        check(old['model'] == train.BASE_MODEL and old['seed'] == seed and old['fold'] == 5
              and old['spatial_origin'] == metadata['spatial'][seed]
              and old['backbone_origin'] == metadata['backbone']
              and sorted(old['train_scenes']) == sorted(ds.ordered_scenes),
              'Unmatched camera or spatial initialization')
        core = train.new_model(train.BASE_MODEL).eval()
        core.spatial.load_state_dict(torch.load(source,map_location='cpu',weights_only=True),strict=True)
        check(core.projector is None and not core.spatial.requires_prior, 'Unexpected supervision or prior')
        for i in ids:
            frame,digest = current(ds,i)
            token = ds.tokens[i]
            check(metadata['inputs'].setdefault(token,digest) == digest, 'Changed RGB between seeds')
            sites = vertical.Sites()
            core.spatial.live_transform = sites
            try:
                core._frame(frame,False)
            finally:
                del core.spatial.live_transform
            check(sites.data is not None, 'No surviving camera sites')
            _, m = sites.data
            many = int((m.sum(2)>0).sum(1).gt(1).sum())
            for entry in measure(m):
                rows.append(dict(seed=seed,scene=ds.scenes[i],token=token,anchor=i,
                                 pillars=len(m),multiple_heights=many,**entry))
            print(seed,ds.scenes[i],len(m),many,flush=True)
            del frame,m,sites
        del core
        gc.collect()
    summary = []
    for mode in CONTROLS:
        for stage in STAGES:
            selected = [r for r in rows if r['mode'] == mode and r['stage'] == stage]
            check(len(selected) == 12, 'Missing camera observation')
            table = dict(mode=mode,stage=stage,n=len(selected),
                         mean_pillars=float(np.mean([r['pillars'] for r in selected])),
                         mean_multilevel_pct=float(np.mean([100*r['multiple_heights']/r['pillars']
                                                           for r in selected])))
            for key in METRICS:
                values = [r[key] for r in selected]
                table.update({key+'_mean':float(np.mean(values)),key+'_min':min(values),
                              key+'_max':max(values)})
            print(mode,stage,[table[k+'_mean'] for k in METRICS],flush=True)
            summary.append(table)
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA access')
    metadata.update(seconds=perf_counter()-start,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'frames.csv',rows)
    save(args.out/'summary.csv',summary)
    (args.out/'sources.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=Path('experiment_reports/v180_margins'))
    run(parser.parse_args())
