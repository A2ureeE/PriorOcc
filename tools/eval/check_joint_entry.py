"""Replay a student into the real nuScenes dataset evaluator across two environments.

The GPU exporter never loads occupancy GT. The CPU side rebuilds sorted mini
infos from raw metadata and consumes label maps keyed by sample token.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.create_4d_forecast_infos import build_forecast

SCENES = ('scene-0103','scene-0553','scene-0796','scene-0916')
SHAPE = (5,200,200,16)
HORIZONS = (.5,1.,1.5,2.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(args):
    import torch
    from tools.eval import forecast_paths as fp, path_kernel
    bench = fp.tr.bench
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads(args.routes.read_text())
    pack = torch.load(args.cache,map_location='cpu',weights_only=True,mmap=True)
    fp.check_inputs(meta,pack)
    bench.verify_fold(args.checkpoint,5)
    if (meta['sha256']!=digest(args.checkpoint) or meta['fold']!=5 or
            meta['model'] not in bench.SURFACE_STUDENTS or 'segs' in pack or
            args.checkpoint.stem!=f"{meta['model']}_{meta['seed']}" or
            tuple(bench.FULL_VAL_MINI)!=SCENES or 'interventions' in meta):
        raise ValueError('Expected a matching RGB student and unmodified routes')
    _,ids = bench.scene_split(pack['scenes'],5)
    student = bench.RealV7BenchModel(meta['model'],pack['depth_w'],pack['depth_b'])
    student.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    head = fp.PathHead.restore(args.method,meta['routes'][args.method]).cuda().eval()
    cfg = path_kernel.prepare(head)
    args.predictions.mkdir(parents=True,exist_ok=False)
    tokens = []
    with torch.no_grad():
        stream = fp.observations(student.cuda().eval(),pack,ids,meta['ego'])
        for j,obs,delta in stream:
            i = ids[j]
            first = j==0 or pack['scenes'][i]!=pack['scenes'][ids[j-1]]
            pred = path_kernel.predict(obs,delta,cfg,first).cpu().numpy()
            token = Path(pack['gt_paths'][i]).parent.name
            if pred.shape!=SHAPE or pred.dtype!=np.uint8 or token in tokens:
                raise ValueError('Unexpected prediction or repeated frame')
            with (args.predictions/(token+'.npy')).open('xb') as f:
                np.save(f,pred,allow_pickle=False)
            tokens.append(token)
    data = dict(tokens=tokens,routes=digest(args.routes),method=args.method,horizons=HORIZONS)
    (args.predictions/'index.json').write_text(json.dumps(data,indent=2))
    print('Wrote label maps',len(tokens))


def build_infos(root):
    table = root/'v1.0-mini'
    names = {s['token']:s['name'] for s in json.loads((table/'scene.json').read_text())
             if s['name'] in SCENES}
    rows = sorted((s for s in json.loads((table/'sample.json').read_text())
                   if s['scene_token'] in names),key=lambda s:s['timestamp'])
    infos = []
    for i,s in enumerate(rows):
        if (s['prev'] and (not i or rows[i-1]['token']!=s['prev']) or
                s['next'] and (i+1==len(rows) or rows[i+1]['token']!=s['next'])):
            raise ValueError('Unsorted or incomplete scene')
        path = root/'gts'/names[s['scene_token']]/s['token']
        infos.append(dict(token=s['token'],scene_token=s['scene_token'],timestamp=s['timestamp'],
                          occ_path=str(path)))
    errors = Counter()
    for i,info in enumerate(infos):
        info['forecast'] = build_forecast(infos,i,str(root),errors)
    if len(infos)!=162 or sum(x['forecast'] is not None for x in infos)!=138:
        raise ValueError(f'Unexpected dataset split {errors}')
    return infos


def check(args):
    import mmcv
    import mmdet
    import mmdet3d
    from projects.mmdet3d_plugin.datasets.nuscenes_4d_forecast_dataset import NuScenes4DOccForecastDataset
    infos = build_infos(args.root)
    index = None
    if not args.echo:
        index = json.loads((args.predictions/'index.json').read_text())
        if (len(index['tokens'])!=len(infos) or set(index['tokens'])!={i['token'] for i in infos}
                or index['routes']!=digest(args.routes) or tuple(index['horizons'])!=HORIZONS or
                index['method']!=args.method):
            raise ValueError('Map identity or timeline mismatch')
    def results():
        for item in infos:
            token = item['token']
            if args.echo:
                keys = [item['occ_path']] + (item['forecast'] or {}).get('future_occ_paths',[])
                arr = []
                for folder in keys:
                    with np.load(Path(folder)/'labels.npz',allow_pickle=False) as z:
                        arr.append(np.minimum(z['semantics'],17))
            else:
                arr = np.load(args.predictions/(token+'.npy'),allow_pickle=False)
                if arr.shape!=SHAPE or arr.dtype!=np.uint8:
                    raise ValueError('Mismatched exported predictions')
            yield dict(sample_token=token,occ_current=[arr[0]],occ_future=[[x] for x in arr[1:]],
                       horizons_sec=HORIZONS)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        p = Path(tmp)/'mini.pkl'
        with p.open('xb') as f:
            pickle.dump(dict(infos=infos,metadata=dict(version='v1.0-mini')),f)
        ds = NuScenes4DOccForecastDataset(ann_file=str(p),pipeline=[],data_root=str(args.root),
                test_mode=True,filter_invalid_forecast=False,expected_horizons=HORIZONS)
        stats = ds.evaluate(results(),metric='joint_fixed17')
    if (stats['frames_3d'],stats['anchors_4d'])!=(162,138):
        raise ValueError('Missing boundaries or future anchors')
    summary = dict(mmcv=mmcv.__version__,mmdet=mmdet.__version__,mmdet3d=mmdet3d.__version__,
                   evaluation='gt_echo' if args.echo else 'deployed',metrics=stats)
    if args.echo:
        if stats['geo_3d']!=100 or stats['geo_avg']!=100:
            raise ValueError('Mask/ID self-check failed')
    else:
        meta = json.loads(args.routes.read_text())
        with (args.routes.parent/'metrics.csv').open() as f:
            rows = [r for r in csv.DictReader(f) if int(r['seed'])==meta['seed'] and
                    r['method']==args.method and (r['scene']=='full_3d' or
                    r['scene']=='all' and float(r['seconds'])>0)]
        if (len(rows)!=5 or any(r['checkpoint_sha256']!=meta['sha256'] for r in rows) or
                {float(r['seconds']) for r in rows}!={0.,*HORIZONS}):
            raise ValueError('Incomplete archived reference')
        diffs = {}
        for r in rows:
            suffix = '3d' if r['scene']=='full_3d' else r['seconds']+'s'
            for key in ('mIoU','geo','dynamic8','car','truck','ped','road'):
                field = key+'_'+suffix
                ref = float(r['miou17' if key=='mIoU' else key])
                diffs[field] = stats[field]-ref
        summary.update(routes=index['routes'],model=meta['model'],seed=meta['seed'],method=args.method,
                       deltas=diffs,max_abs=max(map(abs,diffs.values())))
    with args.out.open('x') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')
    print(summary['evaluation'],stats['mIoU_3d'],stats['mIoU_avg'],summary.get('max_abs'))
    if summary.get('max_abs',0)>.005:
        raise ValueError('Inspect disagreement with frozen evaluation')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=Path('/mnt/d/数据/nuscenes_upload/nuscenes'))
    cli.add_argument('--routes',type=Path,default=Path('experiment_reports/v90_early/Real_v90_early_0.json'))
    cli.add_argument('--checkpoint',type=Path,default=Path('work_dirs/v90_spatial/Real_v90_early_0.pth'))
    cli.add_argument('--cache',type=Path,default=Path('work_dirs/v86_rgb.pt'))
    cli.add_argument('--method',default='fixed_flux')
    cli.add_argument('--predictions',type=Path,default=Path('work_dirs/v93_eval_maps'))
    cli.add_argument('--out',type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--echo',action='store_true')
    group.add_argument('--export',action='store_true')
    args = cli.parse_args()
    if not args.export and not args.out:
        cli.error('Evaluation needs --out')
    (export if args.export else check)(args)
