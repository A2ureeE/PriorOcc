import os, sys, argparse, time, json, hashlib, numpy as np, torch
from pathlib import Path
from functools import partial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from torch.utils.data import DataLoader, Subset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.models.model_utils.image_cache import ImageWindow
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.core.evaluation.occ_metrics import Metric_mIoU
ap=argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--cfg',default='projects/configs/priorocc/priorocc-4d-r50-smp-sdp-holefill-nodepth.py')
ap.add_argument('--forecast-history', action='store_true',
                help='Use pre-filter history tokens for legacy baselines too')
ap.add_argument('--profile', action='store_true',
                help='Time synchronized batch-1 inference, excluding data loading and scoring')
ap.add_argument('--warmup', type=int, default=10)
ap.add_argument('--no-direct-prior', action='store_true',
                help='Disable only the explicit semantic inputs to Lite forecasting')
ap.add_argument('--height-control', choices=['off', 'pooled'],
                help='Disable height calibration or pool static classes into one')
ap.add_argument('--anonymous-history', action='store_true',
                help='Remove historical class identity from trajectory matching only')
ap.add_argument('--no-tracks', action='store_true',
                help='Disable only class motion proposals on a track checkpoint')
ap.add_argument('--shift-prior', action='store_true',
                help='Roll all front-end semantic logits by half a view before fusion and lifting')
ap.add_argument('--ego-only', action='store_true',
                help='Zero learned corrections for the Lite rigid motion baseline')
ap.add_argument('--reuse', action='store_true',
                help='Time streaming on consecutive samples, after verifying reuse')
ap.add_argument('--verify-reuse', action='store_true',
                help='On consecutive anchors, compare every voxel with uncached inference')
ap.add_argument('--surface-metrics', action='store_true')
ap.add_argument('--report', help='Write unrounded IoUs and the evaluated anchor digest')
a=ap.parse_args()
if a.reuse and a.verify_reuse:
    ap.error('Verify reuse separately from streaming inference')
cfg=Config.fromfile(a.cfg); cfg.data.test.test_mode=True
if a.forecast_history:
    cfg.data.test.use_forecast_history = True
if a.height_control:
    vt = cfg.model.img_view_transformer
    if not vt.get('height_strength', 0.):
        ap.error('Requires the height or combined config')
    if a.height_control == 'off':
        vt.height_strength = 0.
    else:
        vt.anonymous_height = True
if a.anonymous_history:
    if not cfg.model.get('track_gain', 0.) or a.no_tracks or a.no_direct_prior or a.ego_only or a.shift_prior:
        ap.error('Compare anonymous-history alone on the full track configuration')
    cfg.model.class_history = False
if a.no_tracks and not cfg.model.get('track_gain', 0.):
    ap.error('--no-tracks requires a track config')
if (a.no_tracks or a.no_direct_prior or a.ego_only) and cfg.model.get('track_gain', 0.):
    cfg.model.track_gain = 0.
if a.no_direct_prior or a.ego_only:
    if cfg.model.type != 'PriorOcc4DLite':
        ap.error('The two forecasting ablations require a Lite config')
    cfg.model.direct_prior = False
    cfg.model.hole_weight = cfg.model.free_weight = 0.
    cfg.model.align_weight = cfg.model.transport_weight = cfg.model.static_weight = 0.
if a.shift_prior and (a.no_direct_prior or a.ego_only or cfg.model.type != 'PriorOcc4DLite'):
    ap.error('Shift the intact Lite model separately from other ablations')
ds=build_dataset(cfg.data.test)
model=build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, a.ckpt, map_location='cpu', strict=bool(a.report or a.verify_reuse or a.reuse))
if a.shift_prior:
    def shift_logits(module, inputs, logits):
        return logits.roll(logits.size(-1) // 2, dims=-1)
    model.semantic_injector.seg_head.register_forward_hook(shift_logits)
if a.ego_only:
    with torch.no_grad():
        model.forecaster.trunk[-1].weight.zero_()
        model.forecaster.trunk[-1].bias.zero_()
print('CONFIG', a.cfg, 'PARAMS', sum(p.numel() for p in model.parameters()),
      'HISTORY', cfg.data.test.get('use_forecast_history', False),
      'DIRECT_PRIOR', cfg.model.get('direct_prior'), 'EGO_ONLY', a.ego_only, 'SHIFT_PRIOR', a.shift_prior)
if a.profile:
    print('DEVICE', torch.cuda.get_device_name(0), 'TORCH', torch.__version__)
model=MMDataParallel(model.cuda(),device_ids=[0]); model.eval()
N=len(ds); limit=a.limit if a.limit>0 else N
step=max(1,N//limit) if limit<N else 1
window = ImageWindow() if (a.verify_reuse or a.reuse) else None
if window is not None:
    step = 1
idxs=list(range(0,N,step))[:limit]
print(f'SELECTED {len(idxs)}/{N} stride={step}')
dl=DataLoader(Subset(ds,idxs),batch_size=1,shuffle=False,num_workers=4,
              collate_fn=partial(collate,samples_per_gpu=1))
def unwrap(x):
    if isinstance(x,(list,tuple)): x=x[0]
    if isinstance(x,torch.Tensor): x=x.cpu().numpy()
    return np.asarray(x)
M=lambda: Metric_mIoU(num_classes=18,use_lidar_mask=False,use_image_mask=True)
if a.surface_metrics:
    from tools.eval.check_4d import surface_counts
    counts = np.zeros(6, dtype=np.int64)
cur_m=M(); fut_m=[M() for _ in range(3)]; b_m=[M() for _ in range(3)]
n=0
elapsed = []
if a.profile and not 0 <= a.warmup < len(idxs):
    ap.error('warmup must be non-negative and smaller than the sample count')
with torch.no_grad():
    for j,data in enumerate(dl):
        if a.profile and j >= a.warmup:
            torch.cuda.synchronize()
            if j == a.warmup:
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        res=model(return_loss=False,rescale=True,**data,
                  **({'image_window': window} if a.reuse else {}))
        if a.profile and j >= a.warmup:
            torch.cuda.synchronize()
            elapsed.append(1000 * (time.perf_counter() - start))
        if a.verify_reuse:
            reused = model(return_loss=False, rescale=True, image_window=window, **data)
            for t, (expected, actual) in enumerate(zip(
                    [res['occ_current'], *res['occ_future']],
                    [reused['occ_current'], *reused['occ_future']])):
                if not np.array_equal(unwrap(expected), unwrap(actual)):
                    raise RuntimeError(f'Image reuse changed sample {idxs[j]} at {t}s')
        info=ds.data_infos[idxs[j]]
        cur=unwrap(res['occ_current']).astype(np.uint8)
        gt=np.load(os.path.join(info['occ_path'],'labels.npz'))
        cur_m.add_batch(cur,gt['semantics'],gt['mask_lidar'].astype(bool),gt['mask_camera'].astype(bool))
        if a.surface_metrics:
            counts += surface_counts(cur, gt['semantics'], gt['mask_camera'])
        fc=info.get('forecast',None)
        if isinstance(res,dict) and 'occ_future' in res and fc is not None:
            for k in range(3):
                fp=unwrap(res['occ_future'][k]).astype(np.uint8)
                fg=np.load(os.path.join(fc['future_occ_paths'][k],'labels.npz'))
                fs=fg['semantics']; ml=fg['mask_lidar'].astype(bool); mc=fg['mask_camera'].astype(bool)
                fut_m[k].add_batch(fp,fs,ml,mc)
                b_m[k].add_batch(cur,fs,ml,mc)
            n+=1
print(f'\n==== B-baseline eval on {n} samples ckpt={os.path.basename(a.ckpt)} ====')
print('=== CURRENT-frame (model) ==='); cur_m.count_miou()
for k in range(3):
    print(f'=== FUTURE {k+1}s (MODEL) ==='); fut_m[k].count_miou()
for k in range(3):
    print(f'=== FUTURE {k+1}s (B-freeze-model-current) ==='); b_m[k].count_miou()

def summary(metrics):
    return np.stack([m.per_class_iu(m.hist)[:17] for m in metrics]) * 100

if n != len(idxs) or not n:
    raise RuntimeError(f'Only {n}/{len(idxs)} examples have forecasts')
future, frozen = summary(fut_m), summary(b_m)
print('FUTURE_MEAN', round(np.nanmean(np.nanmean(future, axis=1)), 3))
# Report the original grouping and the eight mobile categories separately.
for group, ids in [('DYN10', list(range(1, 11))), ('MOBILE8', [2,3,4,5,6,7,9,10])]:
    print(group, 'IoU', np.nanmean(future[:, ids], axis=1).round(3),
          'DELTA_VS_COPY', np.nanmean((future - frozen)[:, ids], axis=1).round(3))
static = summary([cur_m, *fut_m])[:, 11:17]
print('STATIC6 t/1/2/3s', np.nanmean(static, axis=1).round(3))
print('CURRENT road/flat/sidewalk/terrain/manmade/vegetation', static[0].round(3))
if elapsed:
    print('PROFILE n=%d p50_ms=%.2f p95_ms=%.2f fps=%.2f peak_alloc_MiB=%.1f peak_reserved_MiB=%.1f'
          % (len(elapsed), *np.percentile(elapsed, [50, 95]), 1000 / np.mean(elapsed),
             torch.cuda.max_memory_allocated() / 2**20,
             torch.cuda.max_memory_reserved() / 2**20))

if window is not None:
    if not window.hits:
        raise RuntimeError('No history frames reused, cannot verify equivalence')
    print(f'REUSE samples={n} verified={a.verify_reuse} hits={window.hits}/{window.lookups}')
if a.report:
    tokens = '\n'.join(ds.data_infos[i]['token'] for i in idxs)
    report = dict(samples=n, no_tracks=a.no_tracks, config=a.cfg, checkpoint=a.ckpt,
                  anonymous_history=a.anonymous_history, height_control=a.height_control,
                  peak_mib=torch.cuda.max_memory_allocated() / 2**20 if elapsed else None,
                  p95_ms=float(np.percentile(elapsed, 95)) if elapsed else None,
                  shifted=a.shift_prior, no_direct=a.no_direct_prior, ego_only=a.ego_only, anchors=hashlib.sha256(tokens.encode()).hexdigest(),
                  forecast_history=cfg.data.test.get('use_forecast_history', False),
                  scores=summary([cur_m, *fut_m]).tolist(),
                  params=sum(p.numel() for p in model.parameters()),
                  p50_ms=float(np.median(elapsed)) if elapsed else None)
    if a.surface_metrics:
        report['surface_counts'] = counts.tolist()
    Path(a.report).write_text(json.dumps(report))
