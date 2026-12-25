import os, sys, argparse, time, json, hashlib, numpy as np, torch
from pathlib import Path
from functools import partial
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.check_4d import forecast_slots, surface_counts, VoxelAudit, VRU, current_report, interface_histograms
from tools.eval.check_4d import pedestrian_ranges
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from torch.utils.data import DataLoader, Subset
import projects.mmdet3d_plugin
from projects.mmdet3d_plugin.models.model_utils.image_cache import ImageWindow, SemanticBEVWindow
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
from projects.mmdet3d_plugin.core.evaluation.occ_metrics import Metric_mIoU
ap=argparse.ArgumentParser(); ap.add_argument('ckpt'); ap.add_argument('--limit',type=int,default=0)
ap.add_argument('--cfg',default='projects/configs/priorocc/priorocc-4d-r50-smp-sdp-holefill-nodepth.py')
ap.add_argument('--current-only', action='store_true',
                help='Next on every original validation frame without reading future labels')
ap.add_argument('--ray-control', choices=['independent', 'reverse', 'local', 'subcell', 'center',
                                         'ordered', 'directional'],
                help='Fixed-weight depth/class association intervention for 3D evaluation')
ap.add_argument('--sgdm-control', choices=['off', 'shift'],
                help='Bypass SGDM or shift only its semantic input after loading Next')
ap.add_argument('--forecast-history', action='store_true',
                help='Use pre-filter history tokens for legacy baselines too')
ap.add_argument('--legacy-on-2s', action='store_true',
                help='Score ep10 at 1 and 2 s on the new anchors, without inventing half steps')
ap.add_argument('--profile', action='store_true',
                help='Time synchronized batch-1 inference, excluding data loading and scoring')
ap.add_argument('--warmup', type=int, default=10)
ap.add_argument('--no-direct-prior', action='store_true',
                help='Disable only the explicit semantic inputs to Lite forecasting')
ap.add_argument('--height-control', choices=['off', 'pooled'],
                help='Disable height calibration or pool static classes into one')
ap.add_argument('--voxel-audit', action='store_true',
                help='Score current XYZ contrast, off and swapped from a single pass')
ap.add_argument('--voxel-control', choices=['off', 'swap'],
                help='Disable XYZ contrast or permute its evidence within the same column')
ap.add_argument('--anonymous-history', action='store_true',
                help='Remove historical class identity from trajectory matching only')
ap.add_argument('--no-tracks', action='store_true',
                help='Disable only class motion proposals on a track checkpoint')
ap.add_argument('--shift-prior', action='store_true',
                help='Roll all front-end semantic logits by half a view before fusion and lifting')
ap.add_argument('--flat-prior', action='store_true',
                help='Replace each view’s spatial semantic logits with their channel-wise spatial means')
ap.add_argument('--row-control', choices=['flat', 'flip', 'sharp'],
                help='Erase or flip subrow contrast, or switch to the sharp projection at fixed weights')
ap.add_argument('--registration-control', choices=['off', 'align', 'sharpen', 'spatial', 'regional'],
                help='Isolate per-camera semantic registration at fixed weights')
ap.add_argument('--passage-control', choices=['off', 'distance', 'front'],
                help='Remove side evidence, keep only signed geometry or keep only the visible side')
ap.add_argument('--prior-recovery', choices=['scene', 'local', 'source'],
                help='Test class transfer at fixed current column mass using the preceding frame')
ap.add_argument('--pool-policy', choices=['dense', 'compact', 'joint', 'bounded'],
                help='Profile shared projection ranks alone or with sparse semantic pooling')
ap.add_argument('--ground-policy', choices=['base', 'along', 'across', 'context', 'local', 'reverse'],
                help='Compare road and sidewalk winners using current projected priors')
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
is_compact = cfg.model.type in ('PriorOcc4DLite', 'PriorOcc4DNext')
if a.current_only:
    if cfg.model.type != 'PriorOcc4DNext' or any((a.legacy_on_2s, a.verify_reuse, a.reuse)):
        ap.error('Full current-frame evaluation requires Next and no streaming controls')
    cfg.model.current_only = True
    cfg.data.test.ann_file = cfg.data.test.ann_file.replace('_forecast_2s.pkl', '.pkl')
    cfg.data.test.filter_invalid_forecast = False
    cfg.data.test.use_forecast_history = False
    cfg.data.test.expected_horizons = None
    a.forecast_history = False
if a.row_control and (cfg.model.get('ground_lift') not in ('rows', 'clipped', 'bregman', 'coherent') or any((
        a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
        a.ego_only, a.no_tracks, a.sgdm_control, a.reuse, a.verify_reuse, a.flat_prior,
        a.registration_control, a.anonymous_history, a.voxel_audit, a.legacy_on_2s,
        a.passage_control, a.prior_recovery, a.pool_policy, a.ground_policy))):
    ap.error('Run a row control alone with depth-rows, footprint-clipped, footprint-bregman or footprint-coherent')
if a.ray_control and (not a.current_only or a.no_direct_prior or a.ego_only):
    ap.error('Ray interventions require full current-frame evaluation with semantics')
if a.pool_policy or a.ground_policy:
    if a.ground_policy and (a.pool_policy or cfg.model.get('surface_readout') != 'balanced'):
        ap.error('Use a balanced checkpoint and only one ground policy')
    if (cfg.model.type != 'PriorOcc4DNext' or not cfg.model.get('direct_prior')
            or cfg.model.get('passage') != 'signed' or cfg.model.get('use_height_contrast', True)
            or any((a.shift_prior, a.ray_control, a.height_control, a.voxel_control,
                    a.no_direct_prior, a.ego_only, a.no_tracks, a.sgdm_control, a.reuse,
                    a.verify_reuse, a.flat_prior, a.registration_control, a.anonymous_history,
                    a.passage_control, a.prior_recovery, a.voxel_audit, a.legacy_on_2s))):
        ap.error('Profile one policy on an intact signed lean Next checkpoint')
    a.profile = True
if a.prior_recovery and (cfg.model.type != 'PriorOcc4DNext' or
        not cfg.model.get('with_prev') or not cfg.model.get('direct_prior') or any((
            a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
            a.ego_only, a.no_tracks, a.sgdm_control, a.reuse, a.verify_reuse, a.flat_prior,
            a.registration_control, a.anonymous_history, a.passage_control))):
    ap.error('Compare recovery alone with the same Next checkpoint and intact history')
if a.prior_recovery == 'source' and cfg.model.get('surface_readout') != 'balanced':
    ap.error('Separate class gains require a balanced surface readout')
if a.passage_control and (cfg.model.type != 'PriorOcc4DNext' or
        cfg.model.get('passage') != 'signed' or any((
            a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
            a.ego_only, a.no_tracks, a.sgdm_control, a.reuse, a.verify_reuse, a.flat_prior,
            a.registration_control, a.anonymous_history, a.voxel_audit))):
    ap.error('Measure passage alone on the passage variant')
if a.registration_control and (cfg.model.type != 'PriorOcc4DNext' or
        cfg.model.get('prior_registration') != 'adaptive' or any((
            a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
            a.ego_only, a.no_tracks, a.sgdm_control, a.reuse, a.verify_reuse, a.flat_prior))):
    ap.error('Measure registration alone on the register variant')
if a.flat_prior and (cfg.model.type != 'PriorOcc4DNext' or any((
        a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
        a.ego_only, a.no_tracks, a.sgdm_control, a.reuse, a.verify_reuse))):
    ap.error('Measure front-end spatial semantics separately on intact Next')
if a.sgdm_control and (cfg.model.type != 'PriorOcc4DNext' or any((
        a.shift_prior, a.ray_control, a.height_control, a.voxel_control, a.no_direct_prior,
        a.ego_only, a.no_tracks, a.anonymous_history, a.reuse, a.verify_reuse))):
    ap.error('Measure SGDM separately on the intact Next model')
if a.legacy_on_2s:
    if is_compact:
        ap.error('--legacy-on-2s is only for archived models')
    cfg.data.test.ann_file = cfg.data.test.ann_file.replace('_forecast.pkl', '_forecast_2s.pkl')
    cfg.data.test.expected_horizons = (0.5, 1., 1.5, 2.)
    a.forecast_history = True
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
audit = VoxelAudit() if a.voxel_audit else None
if (audit or a.voxel_control) and not cfg.model.get('use_height_contrast', True):
    ap.error('This model has no final XYZ correction to audit or modify')
if audit and (cfg.model.type != 'PriorOcc4DNext' or a.voxel_control or a.no_direct_prior
              or a.ego_only or a.verify_reuse or a.profile):
    ap.error('Audit requires unprofiled Next inference without another voxel control')
if a.voxel_control:
    if cfg.model.type != 'PriorOcc4DNext' or any((a.ego_only, a.no_tracks, a.shift_prior,
            a.no_direct_prior, a.height_control, a.anonymous_history)):
        ap.error('Use the voxel control alone with the Next config')
    cfg.model.use_height_contrast = a.voxel_control != 'off'
if a.anonymous_history:
    if cfg.model.type == 'PriorOcc4DNext':
        ap.error('Anonymous history is an archived Track-only diagnostic')
    if not cfg.model.get('track_gain', 0.) or a.no_tracks or a.no_direct_prior or a.ego_only or a.shift_prior:
        ap.error('Compare anonymous-history alone on the full track configuration')
    cfg.model.class_history = False
if a.no_tracks and not cfg.model.get('track_gain', 0.):
    ap.error('--no-tracks requires a track config')
if (a.no_tracks or a.no_direct_prior or a.ego_only) and cfg.model.get('track_gain', 0.):
    cfg.model.track_gain = 0.
if a.no_direct_prior or a.ego_only:
    if not is_compact:
        ap.error('The two forecasting ablations require a Lite or Next config')
    cfg.model.direct_prior = False
    cfg.model.hole_weight = cfg.model.free_weight = 0.
    cfg.model.align_weight = cfg.model.transport_weight = cfg.model.static_weight = 0.
if a.shift_prior and (a.no_direct_prior or a.ego_only or not is_compact):
    ap.error('Shift the intact Lite or Next model separately from other ablations')
ds=build_dataset(cfg.data.test)
model=build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
load_checkpoint(model, a.ckpt, map_location='cpu',
                strict=bool(a.report or a.verify_reuse or a.reuse or a.sgdm_control or a.ray_control
                            or a.flat_prior or a.registration_control or a.passage_control
                            or a.prior_recovery or a.pool_policy or a.ground_policy or a.row_control))
if a.ground_policy and a.ground_policy != 'base':
    model.ground_policy = a.ground_policy
if a.pool_policy and a.pool_policy != 'dense':
    model.img_view_transformer.ray_selection = a.pool_policy
if a.row_control:
    model.row_control = a.row_control
if a.prior_recovery:
    model.prior_recovery = a.prior_recovery
if a.passage_control:
    model.passage = None if a.passage_control == 'off' else a.passage_control
if a.registration_control:
    model.prior_registration = None if a.registration_control == 'off' else a.registration_control
if a.flat_prior:
    if not model.semantic_injector.spatial_prior:
        ap.error('The supplied model already averages spatial priors')
    model.semantic_injector.spatial_prior = False
    print('FLAT_PRIOR per-view mean logits before fusion and lifting')
if a.sgdm_control:
    net = model.img_view_transformer.depth_net
    if not net.use_semantic_gating or net.use_bidirectional_sgdm:
        ap.error('SGDM intervention requires a trained unidirectional gate')
    if a.sgdm_control == 'off':
        net.use_semantic_gating = False
    else:
        def shift_gate(module, inputs):
            x, sem = inputs
            return x, sem.roll(sem.size(-1) // 2, dims=-1)
        net.semantic_gating.register_forward_pre_hook(shift_gate)
    print('SGDM_CONTROL', a.sgdm_control)
view = cfg.model.get('img_view_transformer', {})
local = view.get('order_from_prior', False)
subcell = view.get('subcell', False)
ownership = view.get('ownership')
if a.ray_control in ('ordered', 'directional'):
    if not (local and subcell and ownership in ('ordered', 'directional')):
        ap.error('Compare ownership on matching ordered/directional coordinates')
    model.img_view_transformer.ownership = ownership = a.ray_control
elif a.ray_control in ('local', 'subcell', 'center'):
    if ownership:
        ap.error('Placement controls would also change ownership in this variant')
    vt = model.img_view_transformer
    if a.ray_control == 'local':
        if vt.order_from_prior:
            ap.error('This model already uses local order')
        vt.order_from_prior = vt.semantic_split = local = True
    else:
        if not local or subcell == (a.ray_control == 'subcell'):
            ap.error('Switch placement only between local and subcell variants')
        vt.subcell = subcell = a.ray_control == 'subcell'
elif a.ray_control:
    model.ray_sign = 0. if a.ray_control == 'independent' else -1.
if a.voxel_control == 'swap':
    model.swap_height_evidence = True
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
window_type = SemanticBEVWindow if cfg.model.type == 'PriorOcc4DNext' else ImageWindow
window = window_type() if (a.verify_reuse or a.reuse) else None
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
    counts = np.zeros(6, dtype=np.int64)
if a.current_only:
    horizons, slots = [], []
    interfaces = np.zeros((2, 18, 18), dtype=np.int64)
    pedestrian_bins = np.zeros((3, 18, 18), dtype=np.int64)
    scene_histograms = {}
    previous_hist = np.zeros((18, 18), dtype=np.int64)
else:
    gt_times = list(ds.data_infos[0]['forecast']['horizons_sec'])
    pred_times = list(model.module.horizons_sec)
    horizons, slots = forecast_slots(pred_times, gt_times, a.legacy_on_2s)
cur_m=M(); fut_m=[M() for _ in horizons]; b_m=[M() for _ in horizons]
n=0
elapsed = []
predictions = hashlib.sha256() if a.pool_policy or a.ground_policy else None
protected = hashlib.sha256() if a.ground_policy else None

def record_labels(labels):
    predictions.update(labels.tobytes())
    if protected is not None:
        # Merge just this pair. A different digest exposes ANY other label change.
        protected.update(np.where(labels == 13, np.uint8(11), labels).tobytes())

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
                  **({'image_window': window} if a.reuse else {}),
                  **({'voxel_audit': True} if audit else {}))
        if a.profile and j >= a.warmup:
            torch.cuda.synchronize()
            elapsed.append(1000 * (time.perf_counter() - start))
        if a.verify_reuse:
            reused = model(return_loss=False, rescale=True, image_window=window, **data)
            for t, (expected, actual) in enumerate(zip(
                    [res['occ_current'], *res['occ_future']],
                    [reused['occ_current'], *reused['occ_future']])):
                if not np.array_equal(unwrap(expected), unwrap(actual)):
                    raise RuntimeError(f'Image reuse changed sample {idxs[j]} at {([0.] + pred_times)[t]:g}s')
        info=ds.data_infos[idxs[j]]
        cur=unwrap(res['occ_current']).astype(np.uint8)
        if predictions is not None:
            record_labels(cur)
        with np.load(os.path.join(info['occ_path'],'labels.npz')) as gt:
            truth, seen = gt['semantics'], gt['mask_camera'].astype(bool)
            cur_m.add_batch(cur, truth, gt['mask_lidar'].astype(bool), seen)
        if audit:
            audit.update(truth, seen, unwrap(res['voxel_off']), cur, unwrap(res['voxel_swap']))
        if a.surface_metrics:
            counts += surface_counts(cur, truth, seen)
        if a.current_only:
            if a.report and scene_histograms is not None:
                # Count each driving scene once in the paired resampling.
                scene_id = info.get('scene_token') or next(
                    (part for part in Path(info['occ_path']).parts if part.startswith('scene-')), None)
                if scene_id is None:
                    scene_histograms = None  # Never substitute individual frames.
                else:
                    hist = np.asarray(cur_m.hist, dtype=np.int64)
                    scene_histograms.setdefault(scene_id, np.zeros_like(hist))[:] += hist - previous_hist
                    previous_hist = hist.copy()
            interfaces += interface_histograms(truth, seen, cur)
            pedestrian_bins += pedestrian_ranges(truth, seen, cur)
            if res.get('occ_future'):
                raise RuntimeError('The 3D-only path unexpectedly ran forecasting')
            n += 1
            continue
        fc=info.get('forecast',None)
        if isinstance(res,dict) and 'occ_future' in res and fc is not None:
            if (list(fc['horizons_sec']) != gt_times or list(res['horizons_sec']) != pred_times
                    or len(res['occ_future']) != len(pred_times)):
                raise ValueError(f'Unexpected horizon order at {idxs[j]}')
            for k, (pred_slot, gt_slot) in enumerate(slots):
                fp=unwrap(res['occ_future'][pred_slot]).astype(np.uint8)
                if predictions is not None:
                    record_labels(fp)
                fg=np.load(os.path.join(fc['future_occ_paths'][gt_slot],'labels.npz'))
                fs=fg['semantics']; ml=fg['mask_lidar'].astype(bool); mc=fg['mask_camera'].astype(bool)
                fut_m[k].add_batch(fp,fs,ml,mc)
                b_m[k].add_batch(cur,fs,ml,mc)
                fg.close()
            n+=1
print(f'\n==== B-baseline eval on {n} samples ckpt={os.path.basename(a.ckpt)} ====')
print('=== CURRENT-frame (model) ==='); cur_m.count_miou()
for k, horizon in enumerate(horizons):
    print(f'=== FUTURE {horizon:g}s (MODEL) ==='); fut_m[k].count_miou()
for k, horizon in enumerate(horizons):
    print(f'=== FUTURE {horizon:g}s (B-freeze-model-current) ==='); b_m[k].count_miou()

def summary(metrics):
    if not metrics:
        return np.empty((0, 17))
    return np.stack([m.per_class_iu(m.hist)[:17] for m in metrics]) * 100

if n != len(idxs) or not n:
    raise RuntimeError(f'Only {n}/{len(idxs)} examples have forecasts')
current = current_report(cur_m.hist)
print('CURRENT_3D', {k:v for k,v in current.items() if k != 'histogram'})
if a.current_only:
    current['pedestrian_by_radius_m'] = {
        key: current_report(hist)['pedestrian']
        for key, hist in zip(('under20', '20to30', '30plus'), pedestrian_bins)}
    print('PEDESTRIAN_BY_RADIUS', current['pedestrian_by_radius_m'])
    for name, hist in zip(('semantic_boundary', 'occupied_free_boundary'), interfaces):
        current[name] = current_report(hist)
        print('CURRENT_3D', name, {k:v for k,v in current[name].items() if k != 'histogram'})
future, frozen = summary(fut_m), summary(b_m)
if horizons:
    print('FUTURE_MEAN', round(np.nanmean(np.nanmean(future, axis=1)), 3))
    # Report the original grouping and the eight mobile categories separately.
    for group, ids in [('DYN10', list(range(1, 11))), ('MOBILE8', [2,3,4,5,6,7,9,10])]:
        print(group, 'IoU', np.nanmean(future[:, ids], axis=1).round(3),
              'DELTA_VS_COPY', np.nanmean((future - frozen)[:, ids], axis=1).round(3))
vru_scores = summary([cur_m, *fut_m])[:, list(VRU)]
vru_delta = (future - frozen)[:, list(VRU)]
print('VRU bicycle/motorcycle/pedestrian, times', [0.] + horizons)
print(vru_scores.round(3), 'MEAN', np.nanmean(vru_scores, axis=1).round(3))
print('VRU DELTA_VS_COPY', vru_delta.round(3))
if audit:
    voxel_report = audit.report()
    print('XYZ changed/fixed/hurt', audit.changed, audit.fixed, audit.hurt)
    for region in ('all', 'mixed_columns'):
        print('XYZ', region, 'off/full/swap', [voxel_report[region][m]['miou']
                                               for m in ('off', 'full', 'swap')])
static = summary([cur_m, *fut_m])[:, 11:17]
print('STATIC6 t +', horizons, np.nanmean(static, axis=1).round(3))
print('CURRENT road/flat/sidewalk/terrain/manmade/vegetation', static[0].round(3))
if elapsed:
    print('PROFILE n=%d p50_ms=%.2f p95_ms=%.2f fps=%.2f peak_alloc_MiB=%.1f peak_reserved_MiB=%.1f'
          % (len(elapsed), *np.percentile(elapsed, [50, 95]), 1000 / np.mean(elapsed),
             torch.cuda.max_memory_allocated() / 2**20,
             torch.cuda.max_memory_reserved() / 2**20))

if window is not None:
    if not window.hits and a.verify_reuse:
        raise RuntimeError('No history frames reused, cannot verify equivalence')
    print(f'REUSE samples={n} verified={a.verify_reuse} hits={window.hits}/{window.lookups}')
if a.report:
    tokens = '\n'.join(ds.data_infos[i]['token'] for i in idxs)
    report = dict(samples=n, reuse_hits=window.hits if window else None,
                  reuse_lookups=window.lookups if window else None, dataset_size=ds.metadata.get('forecast_valid_total', N),
                  current_3d=current, ray_control=a.ray_control, current_only=a.current_only,
                  sgdm_control=a.sgdm_control,
                  semantic_split=local or view.get('semantic_split', False),
                  order_from_prior=local, subcell=subcell, ownership=ownership,
                  flat_prior=a.flat_prior, row_control=a.row_control,
                  ground_lift=cfg.model.get('ground_lift'),
                  passage_control=a.passage_control,
                  prior_recovery=a.prior_recovery,
                  surface_readout=None if a.no_direct_prior or a.ego_only else cfg.model.get('surface_readout'),
                  passage=(None if a.passage_control == 'off' or a.no_direct_prior or a.ego_only
                           else a.passage_control or cfg.model.get('passage')),
                  registration_control=a.registration_control,
                  prior_registration=(None if a.registration_control == 'off' or a.no_direct_prior
                                      or a.ego_only else a.registration_control or cfg.model.get('prior_registration')),
                  height_contrast=(cfg.model.type == 'PriorOcc4DNext' and
                                   cfg.model.get('use_height_contrast', True) and
                                   cfg.model.get('direct_prior', True)),
                  horizons_sec=horizons, no_tracks=a.no_tracks, config=a.cfg, checkpoint=a.ckpt,
                  future_pedestrians=[current_report(m.hist)['pedestrian'] for m in fut_m],
                  anonymous_history=a.anonymous_history, height_control=a.height_control,
                  voxel_control=a.voxel_control, voxel_audit=audit.report() if audit else None,
                  vru_classes=['bicycle', 'motorcycle', 'pedestrian'],
                  vru_scores=vru_scores.tolist(), vru_delta_vs_copy=vru_delta.tolist(),
                  peak_mib=torch.cuda.max_memory_allocated() / 2**20 if elapsed else None,
                  p95_ms=float(np.percentile(elapsed, 95)) if elapsed else None,
                  shifted=a.shift_prior, no_direct=a.no_direct_prior, ego_only=a.ego_only, anchors=hashlib.sha256(tokens.encode()).hexdigest(),
                  forecast_history=cfg.data.test.get('use_forecast_history', False),
                  scores=summary([cur_m, *fut_m]).tolist(),
                  params=sum(p.numel() for p in model.parameters()),
                  p50_ms=float(np.median(elapsed)) if elapsed else None)
    if a.surface_metrics:
        report['surface_counts'] = counts.tolist()
    if a.pool_policy or a.ground_policy:
        report.update(pool_policy=a.pool_policy, prediction_digest=predictions.hexdigest(),
                      warmup=a.warmup, timed_samples=len(elapsed),
                      gpu=torch.cuda.get_device_name(0), torch_version=str(torch.__version__))
        if a.ground_policy:
            report.update(ground_policy=a.ground_policy, protected_digest=protected.hexdigest())
    if a.current_only and scene_histograms:
        report['scene_histograms'] = {k: v.tolist() for k, v in scene_histograms.items()}
    Path(a.report).write_text(json.dumps(report))
