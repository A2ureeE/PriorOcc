"""Local v7 training smoke with six RGB views, R50+FPN gradients and a real train pair.

This checks the mini model. It does not instantiate the production 4D detector.
The current image encoder is trainable. History is detached. Surface students
derive training targets from visible occupancy. No checkpoint is written.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval import eval_real_nuscenes_v7 as bench


def pixels(record):
    views = []
    for camera in record['cams']:
        with Image.open(camera['img_path']) as im:
            resized = im.convert('RGB').resize((source.IMG_W, source.IMG_H), Image.BILINEAR)
            views.append(np.asarray(resized, dtype=np.uint8))
    return torch.from_numpy(np.stack(views))


def normalized(views, device):
    t = views.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
    mean = t.new_tensor([123.675, 116.28, 103.53])[None, :, None, None]
    std = t.new_tensor([58.395, 57.12, 57.375])[None, :, None, None]
    return (t - mean) / std


def rgb(record, device):
    return normalized(pixels(record), device)


def training_targets(variant, pack, idx, pts, gt, mask):
    """Supervision only. Student inference must never receive these targets."""
    if variant in bench.SURFACE_STUDENTS + bench.PNG_STUDENTS + bench.SCALE_STUDENTS:
        return bench.surface.surface_targets(pts, gt[0], mask[0], bench.GRID_CFG)
    q = pack['segs'][idx].float().to(pts.device)
    pairs = None
    if variant in bench.PAIR_VARIANTS:
        pairs = bench.surface.surface_pairs(pts, gt[0], mask[0], bench.GRID_CFG)
    return q, pairs


def training_settings(checkpoint, cache=None, fold=None):
    meta = checkpoint.parent / 'run.json'
    settings = json.loads(meta.read_text())['args'] if meta.is_file() else {}
    if cache is None:
        recorded = settings.get('cache')
        cache = Path(recorded) if recorded else bench.CACHE_FILE
        if recorded and not cache.is_absolute():
            cache = bench.ROOT / cache
    return cache, settings.get('fold', 0) if fold is None else fold


def check(args):
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    cache, fold = training_settings(args.checkpoint, args.cache, args.fold)
    bench.verify_fold(args.checkpoint, fold)
    pack, train, _, labels, masks = bench.load_mini(cache, fold)
    records = source.build_index()
    if [r['gt_path'] for r in records] != pack['gt_paths']:
        raise RuntimeError('Sample identities or order differ from the cache')
    idx = next(i for i in train if i-1 in train and pack['has_prev'][i]
               and pack['scenes'][i-1] == pack['scenes'][i])
    encoder = source.FrozenFlashOccBackbone(args.backbone).to(device).eval()
    variant = args.checkpoint.stem.rsplit('_', 1)[0]
    if variant in bench.TRAIN_AUX:
        raise ValueError('Use eval_real_nuscenes_v7 for training with a Cityscapes teacher')
    if variant not in bench.JOINT_VARIANTS:
        raise ValueError('Expected a joint supervision checkpoint with its original filename')
    model = bench.RealV7BenchModel(variant, encoder.depth_w, encoder.depth_b)
    scales = variant in bench.SCALE_STUDENTS
    model.load_state_dict(torch.load(args.checkpoint, map_location='cpu', weights_only=True))
    model.to(device).train()
    params = list(encoder.parameters()) + list(model.parameters())
    opt = torch.optim.AdamW(params, lr=1e-5, weight_decay=1e-4)

    def frame(i):
        images = rgb(records[i], device)
        pts = bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], device)
        return images, pts

    with torch.no_grad():
        prev = pose = None
        if not model.student:
            prev_img, prev_pts = frame(idx-1)
            prev_q = pack['segs'][idx-1].float().to(device)
            prev = model.forward_frame(encoder(prev_img), prev_q, prev_pts, state_only=True)
            pose = pack['prev2cur'][idx]
            del prev_img, prev_q, prev_pts
        images, pts = frame(idx)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            features = encoder(images,return_scales=True) if scales else encoder(images)
        if scales:
            cached = bench.frame_features(pack,idx,device,variant)
            for actual,expected in zip(features[1:],cached[1:]):
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            features = features[0]
            del cached,actual,expected
        ref = pack['feats'][idx].float().to(device)
        relative_error = (features.float() - ref).norm() / ref.norm().clamp_min(1e-8)
        if not torch.isfinite(relative_error) or relative_error > .02:
            raise RuntimeError(f'Image and cache features differ: {relative_error.item()}')
    del features, ref
    gt = labels[idx].unsqueeze(0).to(device)
    mask = masks[idx].unsqueeze(0).to(device)
    weights = bench.occupied_weights(labels, masks, train).to(device)
    encoder.train()
    torch.cuda.reset_peak_memory_stats()
    if scales:
        q,pairs,hits = bench.surface.surface_targets(pts,gt,mask,bench.GRID_CFG,return_hits=True)
    else:
        q, pairs = training_targets(variant, pack, idx, pts, gt, mask)
    # Keep accumulation, ray probabilities and log-likelihoods in FP32.
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.bf16_encoder):
        feat = encoder.encode(images,return_scales=True) if scales else encoder.encode(images)
    prior = (bench.external_input(model,pack,idx,device) if variant in bench.PRIOR_INPUTS
             else None if model.student else q)
    logits, dp, aux, _ = model.forward_frame(feat, prior, pts, prev, pose, return_aux=True)
    ce = F.cross_entropy(logits[mask].float(), gt[mask].long(), weight=weights)
    joint_q,joint_gt,joint_mask = q,gt,mask
    if variant in bench.PROXY_STUDENTS[1:]:
        q,pairs,joint_q,joint_gt,joint_mask = bench.physical_surface.supervision(
            variant.rsplit('_',1)[1],pts,gt,mask,bench.GRID_CFG,q,pairs)
    joint = bench.joint_support_loss(dp, pts, aux['joint'], None if model.student else prior,
                                     joint_q,joint_gt,joint_mask,weights)
    loss = ce + .2 * joint + .5 * bench._depth_loss(dp, pack['lidar_d'][idx].to(device))
    if variant in bench.CONDITIONAL_VARIANTS:
        loss = loss + bench.conditional_log_iou(logits[mask], gt[mask])
    if variant in bench.PAIR_VARIANTS:
        loss = loss + .2 * bench.surface.pair_loss(aux['joint'], pairs, bench.D_BINS, bench.FH*bench.FW)
    loss = loss + model.net.compute_pvg_loss(aux['p_vg_log'], gt, mask)
    png = (bench.pv7.mapped_cityscapes(pack['segs'][idx].to(device))
           if variant in bench.PNG_TARGETS + bench.CAMERA_STUDENTS[1:] else None)
    loss = loss + model.lifter.vis_2d_ce_loss(aux['s_vis_log'], png if variant in bench.PNG_TARGETS else q)
    if variant in bench.CAMERA_STUDENTS:
        camera = bench.pv7.camera_target(q,png,variant.rsplit('_',1)[1])
        loss = loss + model.lifter.vis_2d_ce_loss(aux['camera_logits'],camera)
    if scales:
        labels = pack['subcell_labels'][idx].to(device) if variant in bench.SCALE_TEACHER else None
        semantic,assign = bench.subcell.supervision(*aux['subcell'],hits,labels)
        loss = loss + .25*semantic + .2*assign
    loss = loss + bench.pv6.ray_project_3d_to_2d_geo_corr_loss(
        aux['s_vis_log'], logits, dp, pts, bench.GRID_CFG)
    for key in (() if model.student else ('r_scene_logit', 'r_loc_logit')):
        logit = aux[key]
        target = torch.full_like(logit, .95)
        if key == 'r_scene_logit':
            loss = loss + .125 * F.binary_cross_entropy_with_logits(logit, target)
        else:
            loss = loss + .125 * bench.pv6._balanced_bce(logit, target, aux['w_pil_h'] > .05)
    if not torch.isfinite(loss) or joint.item() <= 0:
        raise RuntimeError('Invalid loss or empty joint support')
    loss.backward()
    if any(p.grad is None for p in params if p.requires_grad):
        raise RuntimeError('Disconnected parameters in real pair')
    norms = {name: float(p.grad.norm()) for name, p in (
        ('stem', encoder.stem[0].weight), ('fpn', encoder.fpn0.weight),
        ('depth', model.depth_conv.weight), ('sem', model.lifter.s_vis.weight),
        ('joint', model.lifter.v_head.weight), ('basis', model.vbasis.ctrs),
        ('free', model.net.head_free.weight), ('class', model.net.head_sem.weight))}
    if variant in bench.CAMERA_STUDENTS:
        norms['camera'] = float(model.camera_head.weight.grad.norm())
    if scales:
        norms['camera'] = float(model.subcell.labels.weight.grad.norm())
        norms['depth_assignment'] = float(model.subcell.depth.weight.grad.norm())
    if min(norms.values()) <= 0:
        raise RuntimeError(f'Zero gradient: {norms}')
    total = torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
    before = encoder.stem[0].weight.detach().clone()
    opt.step()
    if torch.equal(before, encoder.stem[0].weight) or not all(torch.isfinite(p).all() for p in params):
        raise RuntimeError('Invalid parameter update')
    result = dict(scene=pack['scenes'][idx], frame=int(idx), checkpoint=args.checkpoint.name, fold=fold,
                  cache=str(cache), supervision='surface' if variant in bench.SURFACE_STUDENTS + bench.PNG_STUDENTS + bench.SCALE_STUDENTS else 'offline',
                  camera_target=('quadrant_teacher' if variant in bench.SCALE_TEACHER else
                                 'quadrant_surface' if scales else
                                 variant.rsplit('_',1)[1] if variant in bench.CAMERA_STUDENTS else None),
                  external_at_inference=model.requires_prior,
                  gpu=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  bf16_encoder=args.bf16_encoder, cached_feature_relative_l2=float(relative_error),
                  loss=float(loss.detach()), joint=float(joint.detach()), grad_norm=float(total),
                  gradients=norms, parameters=sum(p.numel() for p in params),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    output = json.dumps(result, indent=2, allow_nan=False)
    print(output)
    if args.json:
        with args.json.open('x') as f:
            f.write(output + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--fold', type=int, choices=range(len(bench.VALIDATION_GROUPS)),
                        help='Defaults to the fold in run.json, otherwise 0')
    parser.add_argument('--cache', type=Path, help='Defaults to the feature cache in run.json')
    parser.add_argument('--backbone', type=Path, default=source.CKPT_PATH)
    parser.add_argument('--bf16-encoder', action='store_true')
    parser.add_argument('--json', type=Path, help='New file for the measured training step')
    check(parser.parse_args())
