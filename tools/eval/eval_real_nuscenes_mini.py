"""Stage 3 (/goal): REAL nuScenes v1.0-mini End-to-End Validation on RTX 5060 (Pure PyTorch).

Zero mmcv/mmdet3d dependency! Uses:
  - REAL 6-camera nuScenes v1.0-mini RGB images (256x704 resized, ImageNet normalized)
  - REAL pretrained FlashOcc ResNet-50 + CustomFPN + depth_net (`D:/数据/flashocc-r50-256x704.pth`)
  - REAL calibrated_sensor intrinsics & sensor2ego extrinsics (D=88 over [1.0, 45.0) m, step 0.5 m)
  - REAL `seg_2d_labels` 17-class prior maps (samples/CAM_*/*.png)
  - REAL `LIDAR_TOP` projected depth bins (.pcd.bin)
  - REAL `ego_pose` t-1 -> t 4x4 transform for ego-aligned temporal belief revision
  - REAL Occ3D 200x200x16 GT (`semantics`, `mask_camera`)

Scene-disjoint official nuScenes mini split (ZERO temporal leakage):
  - Train (8 scenes, 323 keyframes): scene-0061, 0553, 0655, 0757, 0796, 1077, 1094, 1100
  - Val   (2 scenes,  81 keyframes): scene-0103, 0916

Compares 3 models head-to-head with identical split, epochs, optimizer, seed, and loss:
  1. `Real_Baseline_LSS`:       Pretrained FlashOcc depth_net + independent LSS + 2D BEV FPN + Occ head
  2. `Real_PriorOcc_v33`:       SemanticDepthConditioner + K=4 layered lifting + PriorOccUniNet (v3.3)
  3. `Real_PriorOcc_v5_Unified`: Unified FactoredJointLifter (O(R*(D+C)) R=4 live-nucleus joint q(c|d))
                                 + K=4 layered lifting + Geo-Vis-Temporal Belief Revision (t-1 -> t)
                                 + Complexity-Adaptive PriorOccUniNet

Evaluates on held-out real val scenes (81 keyframes):
  - Clean real `seg_2d_labels` (full 17-class Occ3D mIoU, Geo IoU, key classes)
  - Local VRU failure (overwrite ped/moto/bicycle in val seg_2d_labels with road)
  - Global wrong 2D semantics (class-roll val seg_2d_labels)
  - `sem_off` (zero out val seg_2d_labels)
  - Real RTX 5060 full 200x200x16 latency (ms) and peak VRAM (MiB)
"""
import argparse
import csv
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import torchvision

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_pkg = types.ModuleType('_real_nusc')
_pkg.__path__ = [str(ROOT / 'projects/mmdet3d_plugin/models/model_utils')]
sys.modules[_pkg.__name__] = _pkg
pv4 = importlib.import_module('_real_nusc.priorocc_v4')

DATA_ROOT = Path('/mnt/d/数据/nuscenes_upload/nuscenes')
CKPT_PATH = Path('/mnt/d/数据/flashocc-r50-256x704.pth')
CACHE_DIR = Path('/mnt/c/Users/A2ure1/.gemini/antigravity/brain/80098c9c-f1d5-4c56-b5d2-5cf46c240d80/scratch/nusc_mini_cache')

CAM_ORDER = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
VAL_SCENES = {'scene-0103', 'scene-0916'}

IMG_H, IMG_W = 256, 704
FH, FW = 16, 44
DOWNSAMPLE = 16
D_MIN, D_MAX, D_STEP = 1.0, 45.0, 0.5
D_BINS = int(round((D_MAX - D_MIN) / D_STEP))  # 88
X_RANGE = (-40.0, 40.0, 0.4)
Y_RANGE = (-40.0, 40.0, 0.4)
Z_RANGE = (-1.0, 5.4, 0.4)
NX, NY, NZ = 200, 200, 16
C_SEM = 17
C_OCC = 18

CLASS_NAMES = [
    'others', 'barrier', 'bicycle', 'bus', 'car', 'const_veh', 'motorcycle',
    'pedestrian', 'traffic_cone', 'trailer', 'truck', 'driveable_surface',
    'other_flat', 'sidewalk', 'terrain', 'manmade', 'vegetation',
]


def _quat_to_rot(q):
    """Quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _se3_mat(translation, rotation_quat):
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = _quat_to_rot(rotation_quat)
    T[:3, 3] = np.array(translation, dtype=np.float32)
    return T


def build_index():
    meta = DATA_ROOT / 'v1.0-mini'
    scenes = {s['token']: s['name'] for s in json.loads((meta / 'scene.json').read_text())}
    samples = json.loads((meta / 'sample.json').read_text())
    sds = json.loads((meta / 'sample_data.json').read_text())
    cs_map = {x['token']: x for x in json.loads((meta / 'calibrated_sensor.json').read_text())}
    ep_map = {x['token']: x for x in json.loads((meta / 'ego_pose.json').read_text())}

    sd_by_sample = {}
    for sd in sds:
        if sd['is_key_frame']:
            sd_by_sample.setdefault(sd['sample_token'], []).append(sd)

    # Group samples chronologically per scene using prev/next links
    by_token = {s['token']: s for s in samples}
    records = []
    for stoken, sname in sorted(scenes.items(), key=lambda kv: kv[1]):
        sc_samples = [s for s in samples if s['scene_token'] == stoken]
        head = [s for s in sc_samples if not s['prev']][0]
        cur = head
        prev_ego2glob = None
        while cur is not None:
            kfs = sd_by_sample.get(cur['token'], [])
            cams = {}
            lidar = None
            for kf in kfs:
                fn = kf['filename']
                if 'LIDAR_TOP' in fn:
                    lidar = kf
                else:
                    for cn in CAM_ORDER:
                        if f'/{cn}/' in fn:
                            cams[cn] = kf
                            break
            if len(cams) == 6 and lidar is not None:
                eg_t = _se3_mat(ep_map[lidar['ego_pose_token']]['translation'],
                                ep_map[lidar['ego_pose_token']]['rotation'])
                if prev_ego2glob is None:
                    prev_to_cur = np.eye(4, dtype=np.float32)
                    has_prev = False
                else:
                    prev_to_cur = np.linalg.inv(eg_t) @ prev_ego2glob
                    has_prev = True
                prev_ego2glob = eg_t
                gt_path = DATA_ROOT / 'gts' / sname / cur['token'] / 'labels.npz'
                if gt_path.exists():
                    cam_infos = []
                    for cn in CAM_ORDER:
                        kf = cams[cn]
                        cs = cs_map[kf['calibrated_sensor_token']]
                        seg_rel = os.path.splitext(kf['filename'])[0] + '.png'
                        cam_infos.append(dict(
                            name=cn,
                            img_path=str(DATA_ROOT / kf['filename']),
                            seg_path=str(DATA_ROOT / 'seg_2d_labels' / seg_rel),
                            s2e=_se3_mat(cs['translation'], cs['rotation']),
                            K=np.array(cs['camera_intrinsic'], dtype=np.float32),
                        ))
                    lid_cs = cs_map[lidar['calibrated_sensor_token']]
                    records.append(dict(
                        scene=sname,
                        token=cur['token'],
                        is_val=(sname in VAL_SCENES),
                        gt_path=str(gt_path),
                        lidar_path=str(DATA_ROOT / lidar['filename']),
                        lidar_s2e=_se3_mat(lid_cs['translation'], lid_cs['rotation']),
                        prev_to_cur=prev_to_cur,
                        has_prev=has_prev,
                        cams=cam_infos,
                    ))
            nxt = cur.get('next', '')
            cur = by_token.get(nxt) if nxt else None
    return records


class FrozenFlashOccBackbone(nn.Module):
    """Exact ResNet-50 + CustomFPN matching `flashocc-r50-256x704.pth`."""

    def __init__(self, ckpt_path):
        super().__init__()
        r50 = torchvision.models.resnet50()
        self.stem = nn.Sequential(r50.conv1, r50.bn1, r50.relu, r50.maxpool)
        self.layer1 = r50.layer1
        self.layer2 = r50.layer2
        self.layer3 = r50.layer3
        self.layer4 = r50.layer4
        self.lat0 = nn.Conv2d(1024, 256, 1)
        self.lat1 = nn.Conv2d(2048, 256, 1)
        self.fpn0 = nn.Conv2d(256, 256, 3, padding=1)

        if isinstance(ckpt_path,dict):
            # Full CameraStudentCore state. Depth belongs to the spatial
            # network and the fine-tuned encoder is already in this file.
            self.depth_w = ckpt_path['spatial.depth_conv.weight']
            self.depth_b = ckpt_path['spatial.depth_conv.bias']
            state = {k[len('encoder.'):]:v for k,v in ckpt_path.items() if k.startswith('encoder.')}
            self.load_state_dict(state,strict=True)
            return
        if Path(ckpt_path).suffix=='.npz':
            # A tensor-only export for environments predating weights_only.
            with np.load(ckpt_path,allow_pickle=False) as archive:
                state = {k:torch.from_numpy(archive[k]) for k in archive.files}
            self.depth_w = state.pop('depth_w')
            self.depth_b = state.pop('depth_b')
            self.load_state_dict(state,strict=True)
            return
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=True)['state_dict']
        bb_sd = {k[13:]: v for k, v in sd.items() if k.startswith('img_backbone.')}
        missing, _ = r50.load_state_dict(bb_sd, strict=False)
        missing = [k for k in missing if not k.startswith('fc.') and not k.endswith('num_batches_tracked')]
        if missing:
            raise ValueError(f'Backbone would silently use random weights: {missing[:5]}')
        self.lat0.load_state_dict({'weight': sd['img_neck.lateral_convs.0.conv.weight'],
                                   'bias': sd['img_neck.lateral_convs.0.conv.bias']})
        self.lat1.load_state_dict({'weight': sd['img_neck.lateral_convs.1.conv.weight'],
                                   'bias': sd['img_neck.lateral_convs.1.conv.bias']})
        self.fpn0.load_state_dict({'weight': sd['img_neck.fpn_convs.0.conv.weight'],
                                   'bias': sd['img_neck.fpn_convs.0.conv.bias']})
        self.depth_w = sd['img_view_transformer.depth_net.weight'].clone()
        self.depth_b = sd['img_view_transformer.depth_net.bias'].clone()

    @torch.no_grad()
    def forward(self, imgs, *, return_scales=False):
        return self.encode(imgs,return_scales=True) if return_scales else self.encode(imgs)

    @staticmethod
    def _tapped(stage, x):
        """Read the first bottleneck before its stride-two convolution.

        Matches torchvision ResNet-50 v1.5. No hooks or replay. Return a
        distinct activation for each invocation, including checkpoint replay.
        """
        block = stage[0]
        if block.conv1.stride != (1,1) or block.conv2.stride != (2,2):
            raise ValueError('Expected torchvision v1.5 strided bottleneck')
        detail = block.relu(block.bn1(block.conv1(x)))
        y = block.relu(block.bn2(block.conv2(detail)))
        y = block.bn3(block.conv3(y))
        y = block.relu(y + block.downsample(x))
        for i in range(1,len(stage)):
            y = stage[i](y)
        return y,detail

    def encode(self, imgs, *, return_scales=False):
        """Differentiable path for image-level checks. Cache extraction remains frozen."""
        x = self.stem(imgs)
        x = self.layer1(x)
        x = self.layer2(x)
        if return_scales:
            c4, fine = self._tapped(self.layer3,x)
            c5, coarse = self._tapped(self.layer4,c4)
        else:
            c4 = self.layer3(x)
            c5 = self.layer4(c4)
        l4 = self.lat0(c4)
        l5 = F.interpolate(self.lat1(c5), size=l4.shape[-2:], mode='nearest')
        top = self.fpn0(l4 + l5)
        return (top,fine,coarse) if return_scales else top


def _project_lidar_depth(lidar_path, lidar_s2e, cam_info, orig_hw=(900, 1600), pixel_center=False):
    """Project real LIDAR_TOP .pcd.bin into downsampled [FH, FW] camera depth bins (meters, 0=invalid)."""
    pts = np.fromfile(lidar_path, dtype=np.float32).reshape(-1, 5)[:, :3]
    pts_h = np.concatenate((pts, np.ones((pts.shape[0], 1), dtype=np.float32)), axis=1)
    pts_ego = (lidar_s2e @ pts_h.T).T
    pts_cam = (np.linalg.inv(cam_info['s2e']) @ pts_ego.T).T[:, :3]
    z = pts_cam[:, 2]
    valid = (z >= D_MIN) & (z < D_MAX)
    pts_cam = pts_cam[valid]
    z = z[valid]
    if pts_cam.shape[0] == 0:
        return np.zeros((FH, FW), dtype=np.float32)
    K = cam_info['K']
    # PIL maps pixel centers to (u + .5) * scale - .5. Add .5 for bin edges.
    offset = .5 if pixel_center else 0.
    u = (K[0, 0] * pts_cam[:, 0] / z + K[0, 2] + offset) * (IMG_W / orig_hw[1])
    v = (K[1, 1] * pts_cam[:, 1] / z + K[1, 2] + offset) * (IMG_H / orig_hw[0])
    uf = np.floor(u / DOWNSAMPLE).astype(np.int32)
    vf = np.floor(v / DOWNSAMPLE).astype(np.int32)
    inside = (uf >= 0) & (uf < FW) & (vf >= 0) & (vf < FH)
    uf, vf, z = uf[inside], vf[inside], z[inside]
    depth = np.full((FH, FW), 1e5, dtype=np.float32)
    np.minimum.at(depth, (vf, uf), z)
    depth[depth > 1e4] = 0.0
    return depth


def _load_seg_prob(seg_path):
    """Load real seg_2d_labels PNG (0..16, 255=ignore) and average-pool to [17, FH, FW] probabilities."""
    if not os.path.exists(seg_path):
        return np.zeros((C_SEM, FH, FW), dtype=np.float32)
    arr = np.array(Image.open(seg_path), dtype=np.int64)
    im_s = Image.fromarray(arr.astype(np.uint8)).resize((IMG_W, IMG_H), Image.NEAREST)
    lbl = torch.from_numpy(np.array(im_s, dtype=np.int64))  # [IMG_H, IMG_W]
    valid = (lbl >= 0) & (lbl < C_SEM)
    oh = F.one_hot(lbl.clamp(0, C_SEM - 1), C_SEM).permute(2, 0, 1).float() * valid.unsqueeze(0).float()
    pooled = F.avg_pool2d(oh.unsqueeze(0), DOWNSAMPLE).squeeze(0)  # [17, FH, FW]
    denom = pooled.sum(dim=0, keepdim=True).clamp_min(1e-6)
    return (pooled / denom * (pooled.sum(dim=0, keepdim=True) > 0.01).float()).numpy().astype(np.float32)


def extract_or_load_cache(records, device='cuda', force=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_file = CACHE_DIR / 'index_v1.pt'
    if meta_file.exists() and not force:
        print(f'[real-nusc] Loading cached features from {CACHE_DIR}', flush=True)
        return torch.load(meta_file, map_location='cpu', weights_only=False)

    t0 = time.perf_counter()
    print(f'[real-nusc] Extracting {len(records)} real 6-cam keyframes via frozen FlashOcc R50+FPN...', flush=True)
    bb = FrozenFlashOccBackbone(CKPT_PATH).to(device).eval()
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device=device).view(1, 3, 1, 1)

    feats_all = []
    segs_all = []
    depths_all = []
    prev2cur_all = []
    has_prev_all = []
    s2e_all = []
    K_all = []

    for idx, rec in enumerate(records):
        imgs = []
        segs = []
        deps = []
        s2es = []
        Ks = []
        for ci in rec['cams']:
            im = Image.open(ci['img_path']).convert('RGB')
            ow, oh = im.size
            im_r = im.resize((IMG_W, IMG_H), Image.BILINEAR)
            imgs.append(np.asarray(im_r, dtype=np.float32))
            segs.append(_load_seg_prob(ci['seg_path']))
            deps.append(_project_lidar_depth(rec['lidar_path'], rec['lidar_s2e'], ci, orig_hw=(oh, ow)))
            s2es.append(ci['s2e'])
            K_sc = ci['K'].copy()
            K_sc[0, :] *= (IMG_W / ow)
            K_sc[1, :] *= (IMG_H / oh)
            Ks.append(K_sc)
        img_t = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).to(device)
        img_t = (img_t - mean) / std
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            f = bb(img_t)
        feats_all.append(f.to(torch.float16).cpu())
        segs_all.append(torch.from_numpy(np.stack(segs)).to(torch.float16))
        depths_all.append(torch.from_numpy(np.stack(deps)).to(torch.float32))
        prev2cur_all.append(torch.from_numpy(rec['prev_to_cur']))
        has_prev_all.append(bool(rec['has_prev']))
        s2e_all.append(torch.from_numpy(np.stack(s2es)))
        K_all.append(torch.from_numpy(np.stack(Ks)))
        if (idx + 1) % 80 == 0 or (idx + 1) == len(records):
            print(f'  extracted {idx+1}/{len(records)} ({time.perf_counter()-t0:.1f}s)', flush=True)

    pack = dict(
        feats=torch.stack(feats_all),           # [N, 6, 256, 16, 44] fp16
        segs=torch.stack(segs_all),             # [N, 6, 17, 16, 44] fp16
        lidar_d=torch.stack(depths_all),        # [N, 6, 16, 44] fp32
        prev2cur=torch.stack(prev2cur_all),     # [N, 4, 4] fp32
        has_prev=torch.tensor(has_prev_all),    # [N] bool
        s2e=torch.stack(s2e_all),               # [N, 6, 4, 4] fp32
        K=torch.stack(K_all),                   # [N, 6, 3, 3] fp32
        is_val=torch.tensor([r['is_val'] for r in records]),
        gt_paths=[r['gt_path'] for r in records],
        scenes=[r['scene'] for r in records],
        depth_w=bb.depth_w.cpu(),
        depth_b=bb.depth_b.cpu(),
    )
    torch.save(pack, meta_file)
    print(f'[real-nusc] Cached -> {meta_file} in {time.perf_counter()-t0:.1f}s', flush=True)
    return pack


def make_frustum_ego(s2e, K, device):
    """Compute exact 3D ego coordinates `[6, D, FH, FW, 3]` from real cam2img & sensor2ego."""
    d_vals = (torch.arange(D_BINS, device=device, dtype=torch.float32) + 0.5) * D_STEP + D_MIN
    us = (torch.arange(FW, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    vs = (torch.arange(FH, device=device, dtype=torch.float32) + 0.5) * DOWNSAMPLE - 0.5
    dd, vv, uu = torch.meshgrid(d_vals, vs, us, indexing='ij')  # [D, FH, FW]
    pts_pix = torch.stack((uu * dd, vv * dd, dd), dim=-1).view(1, -1, 3)  # [1, D*FH*FW, 3]
    K_inv = torch.linalg.inv(K.float().to(device))  # [6, 3, 3]
    R = s2e[:, :3, :3].float().to(device)
    t = s2e[:, :3, 3].float().to(device)
    comb = torch.matmul(R, K_inv)  # [6, 3, 3]
    pts_ego = torch.matmul(pts_pix, comb.transpose(1, 2)) + t[:, None, :]
    return pts_ego.view(6, D_BINS, FH, FW, 3)


def warp_bev_se3(bev, prev2cur):
    """Warp `[1, C, NY, NX]` BEV map from frame t-1 ego frame to frame t ego frame."""
    ys = torch.arange(NY, device=bev.device, dtype=torch.float32) * Y_RANGE[2] + Y_RANGE[0] + 0.5 * Y_RANGE[2]
    xs = torch.arange(NX, device=bev.device, dtype=torch.float32) * X_RANGE[2] + X_RANGE[0] + 0.5 * X_RANGE[2]
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    cur2prev = torch.linalg.inv(prev2cur.float().to(bev.device))
    xp = cur2prev[0, 0] * xx + cur2prev[0, 1] * yy + cur2prev[0, 3]
    yp = cur2prev[1, 0] * xx + cur2prev[1, 1] * yy + cur2prev[1, 3]
    gx = 2.0 * (xp - X_RANGE[0]) / (X_RANGE[1] - X_RANGE[0]) - 1.0
    gy = 2.0 * (yp - Y_RANGE[0]) / (Y_RANGE[1] - Y_RANGE[0]) - 1.0
    grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
    return F.grid_sample(bev.float(), grid, mode='bilinear', padding_mode='zeros', align_corners=True)


def gpu_lift_bev_lss(pts_ego, depth_prob, ctx_feat, sem_prob=None, q_live_fn=None, cap_p=1.0 / D_BINS):
    """Fast pure-PyTorch GPU nucleus LSS lift -> `(bev_ctx [1, 64, 200, 200], layered_k4 [1, 156, 200, 200])`."""
    n, d, h, w = depth_prob.shape
    c_ctx = ctx_feat.shape[1]
    n_bev = NY * NX
    dev = depth_prob.device

    with torch.no_grad():
        keep = depth_prob > cap_p
        keep.scatter_(1, depth_prob.argmax(1, keepdim=True), True)
        live = keep.flatten().nonzero(as_tuple=False).squeeze(-1)
        pts_l = pts_ego.reshape(-1, 3).index_select(0, live)
        ix = ((pts_l[:, 0] - X_RANGE[0]) / X_RANGE[2]).long()
        iy = ((pts_l[:, 1] - Y_RANGE[0]) / Y_RANGE[2]).long()
        z = pts_l[:, 2]
        valid = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (z >= Z_RANGE[0]) & (z < Z_RANGE[1])
        live = live[valid]
        ix, iy, z = ix[valid], iy[valid], z[valid]
        bev_idx = iy * NX + ix
        hw = h * w
        cam_id = torch.div(live, d * hw, rounding_mode='floor')
        rem = live - cam_id * (d * hw)
        d_id = torch.div(rem, hw, rounding_mode='floor')
        pix_id = cam_id * hw + (rem - d_id * hw)

    p_l = depth_prob.reshape(-1).index_select(0, live).float()
    ctx_flat = ctx_feat.permute(0, 2, 3, 1).reshape(-1, c_ctx).float()
    bev_c = torch.zeros((n_bev, c_ctx), device=dev, dtype=torch.float32)
    bev_c.index_add_(0, bev_idx, ctx_flat.index_select(0, pix_id) * p_l[:, None])
    bev_ctx = bev_c.view(NY, NX, c_ctx).permute(2, 0, 1).unsqueeze(0)

    if sem_prob is None:
        return bev_ctx, None

    # K=4 native semantic-adaptive continuous-moment lifting
    q_flat = sem_prob.permute(0, 2, 3, 1).reshape(-1, C_SEM).float()
    if q_live_fn is not None:
        q_l = q_live_fn(q_flat, cam_id, d_id, pix_id, rem - d_id * hw)
    else:
        q_l = q_flat.index_select(0, pix_id).clamp_min(0.0)

    pts_live = pts_ego.reshape(-1, 3).index_select(0, live).float()
    z_h = pts_live[:, 2]
    z_norm = ((z_h - Z_RANGE[0]) / (Z_RANGE[1] - Z_RANGE[0])).clamp(0.0, 1.0)
    ctr_t = torch.tensor(pv4.LAYER_SPECS[4][0], device=dev)[None, :]
    sig_t = torch.tensor(pv4.LAYER_SPECS[4][1], device=dev)[None, :]
    dz_c = torch.tensor(pv4._ADAPT_Z_SHIFT, device=dev)[None, :]
    sh_c = torch.tensor(pv4._ADAPT_Z_SHARP, device=dev)[None, :]
    z_eff = z_h + (q_l * dz_c).sum(dim=1)
    sharp_eff = (q_l * sh_c).sum(dim=1).clamp(0.7, 1.8)
    basis_h = (-0.5 * (((z_eff[:, None] - ctr_t) / sig_t) * sharp_eff[:, None]).square()).softmax(dim=1)

    wb = p_l[:, None] * basis_h
    w_acc = torch.zeros((n_bev, 4), device=dev)
    wz_acc = torch.zeros((n_bev, 4), device=dev)
    wz2_acc = torch.zeros((n_bev, 4), device=dev)
    sem_sum = torch.zeros((n_bev, 4 * C_SEM), device=dev)
    sem_max = torch.zeros((n_bev, 4 * C_SEM), device=dev)
    w_acc.index_add_(0, bev_idx, wb)
    wz_acc.index_add_(0, bev_idx, wb * z_norm[:, None])
    wz2_acc.index_add_(0, bev_idx, wb * z_norm.square()[:, None])
    sem_sum.index_add_(0, bev_idx, (wb[:, :, None] * q_l[:, None, :]).reshape(-1, 4 * C_SEM))
    hc = p_l / (p_l + 0.02)
    pk = ((hc[:, None] * basis_h)[:, :, None] * q_l[:, None, :]).reshape(-1, 4 * C_SEM)
    idx_e = bev_idx[:, None].expand(-1, 4 * C_SEM)
    sem_max = sem_max.scatter_reduce(0, idx_e, pk, reduce='amax', include_self=True)

    tau = 0.05
    w_tot = w_acc.sum(dim=1, keepdim=True) + tau
    den = w_acc + tau
    mass_k = w_acc / w_tot
    conf_k = w_acc / den
    zm = wz_acc / den
    zs = conf_k * ((wz2_acc / den - zm.square()).clamp_min(0.0) + 1e-6).sqrt()
    vf = torch.zeros_like(mass_k)
    vo = torch.zeros_like(mass_k)
    phys_k = torch.stack((mass_k, zm, zs, vf, vo), dim=-1)
    sem_m = sem_sum.view(n_bev, 4, C_SEM) / den.unsqueeze(-1)
    sem_p = sem_max.view(n_bev, 4, C_SEM)
    layered = torch.cat((phys_k, sem_m, sem_p), dim=-1).view(NY, NX, 4, 39).permute(2, 3, 0, 1).contiguous().view(1, 156, NY, NX)
    return bev_ctx, layered


class RealOccModel(nn.Module):
    def __init__(self, variant, depth_w, depth_b):
        super().__init__()
        self.variant = variant
        self.depth_conv = nn.Conv2d(256, D_BINS + 64, 1)
        with torch.no_grad():
            self.depth_conv.weight.copy_(depth_w)
            self.depth_conv.bias.copy_(depth_b)

        if variant == 'Real_Baseline_LSS':
            self.bev_fpn = nn.Sequential(
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
                nn.Conv2d(64, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.SiLU(),
            )
            self.head = nn.Conv2d(64, NZ * C_OCC, 1)
        else:
            self.cond = pv4.SemanticDepthConditioner(img_channels=64, sem_channels=C_SEM, depth_channels=D_BINS, prior_drop=0.15)
            self.uninet = pv4.PriorOccUniNet(
                base_dim=64, k_layers=4, c_gp=12, c=32, out_c=64,
                nz=NZ, num_classes=C_OCC, z_range=(Z_RANGE[0], Z_RANGE[1]),
                warm_start_residual=False, gate_warmup_steps=200,
            )
            if variant == 'Real_PriorOcc_v5_Unified':
                self.rank = 4
                # Lightweight 2D semantic prior adapter C (zero-init residual on [feat, seg_prob])
                # so training-time 3D->2D geometric correction actively improves C with zero inference bloat!
                self.sem_2d_adapter = nn.Conv2d(256 + C_SEM, C_SEM, 1)
                nn.init.zeros_(self.sem_2d_adapter.weight)
                nn.init.zeros_(self.sem_2d_adapter.bias)
                self.u_net = nn.Conv2d(256, self.rank * D_BINS, 1)
                self.v_net = nn.Conv2d(256 + C_SEM, self.rank * C_SEM, 1)
                nn.init.normal_(self.u_net.weight, std=0.02); nn.init.zeros_(self.u_net.bias)
                nn.init.normal_(self.v_net.weight, std=0.02); nn.init.zeros_(self.v_net.bias)
                self.j_scale = nn.Parameter(torch.tensor(1.5))
                # Lightweight closed-loop temporal belief revision gate on K=4 layered semantics
                self.temp_rev = nn.Sequential(nn.Conv2d(4, 12, 1), nn.SiLU(), nn.Conv2d(12, 1, 1))
                nn.init.zeros_(self.temp_rev[-1].weight); nn.init.constant_(self.temp_rev[-1].bias, 1.5)

    def _apply_temp_rev(self, layered, prev_layered_w):
        """Closed-loop Geo-Vis-Temporal belief revision between current & warped t-1 K=4 semantics."""
        if prev_layered_w is None:
            return layered
        lg = layered.view(1, 4, 39, NY, NX)
        pg = prev_layered_w.view(1, 4, 39, NY, NX)
        mc = lg[:, :, 5:22].sum(dim=2, keepdim=True)
        mp = pg[:, :, 5:22].sum(dim=2, keepdim=True)
        pc = lg[:, :, 5:22] / mc.clamp_min(1e-4)
        pp = pg[:, :, 5:22] / mp.clamp_min(1e-4)
        # Pillar-level semantic-temporal agreement
        pc_p = pc.mean(dim=1)  # [1, 17, Y, X]
        pp_p = pp.mean(dim=1)
        pc_n = (pc_p.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        pp_n = (pp_p.square().sum(dim=1, keepdim=True) + 1e-8).sqrt()
        cos_tp = (pc_p * pp_p).sum(dim=1, keepdim=True) / (pc_n * pp_n)
        l1_tp = (pc_p - pp_p).abs().sum(dim=1, keepdim=True)
        ent_c = -(pc_p * pc_p.clamp_min(1e-6).log()).sum(dim=1, keepdim=True) / math.log(C_SEM)
        mr = (mc.sum(1) / (mp.sum(1) + 0.05)).clamp(0.0, 2.0)
        g_t = torch.sigmoid(self.temp_rev(torch.cat((cos_tp, l1_tp, ent_c, mr), dim=1)))  # [1, 1, Y, X]
        gt_k = g_t.unsqueeze(1)
        # Only revise semantic channels (5:39); NEVER overwrite current frame physical geometry (0:5)!
        out = lg.clone()
        out[:, :, 5:39] = gt_k * lg[:, :, 5:39] + (1.0 - gt_k) * pg[:, :, 5:39]
        return out.view(1, 156, NY, NX)

    def forward_frame(self, feat, seg_prob, pts_ego, prev_layered=None, prev2cur=None, return_aux=False):
        raw_d = self.depth_conv(feat.float())
        d_log = raw_d[:, :D_BINS]
        ctx = raw_d[:, D_BINS:]
        if self.variant == 'Real_Baseline_LSS':
            d_prob = d_log.softmax(dim=1)
            bev_ctx, _ = gpu_lift_bev_lss(pts_ego, d_prob, ctx, sem_prob=None)
            logits = self.head(self.bev_fpn(bev_ctx)).view(1, NZ, C_OCC, NY, NX).permute(0, 4, 3, 1, 2)
            return logits, d_prob, None, None

        has_seg = (seg_prob.sum(dim=1, keepdim=True) > 0.01)
        sem_log = torch.where(has_seg, seg_prob.float().clamp_min(1e-5).log(), torch.zeros_like(seg_prob.float()))
        if self.variant == 'Real_PriorOcc_v5_Unified':
            sem_log = sem_log + self.sem_2d_adapter(torch.cat((feat.float(), seg_prob.float()), dim=1))
        ctx_g, q_u, c_u = self.cond.gate_features(ctx, sem_log)
        d_prob = self.cond.modulate_depth(d_log, q_u, c_u).softmax(dim=1)

        q_live_fn = None
        if self.variant == 'Real_PriorOcc_v5_Unified':
            u = torch.tanh(self.u_net(feat.float())).view(6, self.rank, D_BINS, FH, FW)
            v = torch.tanh(self.v_net(torch.cat((feat.float(), q_u.float()), dim=1))).view(6, self.rank, C_SEM, FH, FW)
            # Memory-light O(R*(D+C)) live-nucleus attribution (zero [6, 88, 17, 16, 44] volume!)
            u_flat = u.permute(0, 2, 3, 4, 1).reshape(-1, self.rank)  # [6*D*H*W, R]
            v_flat = v.permute(0, 3, 4, 1, 2).reshape(-1, self.rank, C_SEM)  # [6*H*W, R, C]
            def _q_live(q_flat, cam_id, d_id, pix_id, hw_id):
                d_idx = (cam_id * D_BINS + d_id) * (FH * FW) + hw_id
                uv = torch.bmm(u_flat.index_select(0, d_idx).unsqueeze(1), v_flat.index_select(0, pix_id)).squeeze(1)
                q0 = q_flat.index_select(0, pix_id).clamp_min(1e-6)
                return F.softmax(q0.log() + uv * self.j_scale, dim=1)
            q_live_fn = _q_live

        bev_ctx, layered = gpu_lift_bev_lss(pts_ego, d_prob, ctx_g, sem_prob=q_u, q_live_fn=q_live_fn)
        layered_in = layered
        if self.variant == 'Real_PriorOcc_v5_Unified' and prev_layered is not None and prev2cur is not None:
            pw = warp_bev_se3(prev_layered.detach(), prev2cur)
            layered_in = self._apply_temp_rev(layered, pw)

        if self.training and return_aux:
            logits, aux = self.uninet(layered_in, bev_ctx, base_logits=None, mode='moe', return_aux=True)
            if self.variant == 'Real_PriorOcc_v5_Unified':
                aux['sem_logits_2d'] = sem_log
            return logits, d_prob, aux, layered.detach()
        logits = self.uninet(layered_in, bev_ctx, base_logits=None, mode='moe', return_aux=False)
        return logits, d_prob, None, layered.detach()


def ray_project_3d_to_2d_geo_corr_loss(sem_logits_2d, occ_logits_3d, depth_prob, pts_ego, weight=0.15):
    """Training-only `I -.-> C`: project 3D occupied semantics back along camera rays to correct 2D prior.

    Zero inference overhead. Masks strictly to rays with occupied 3D mass > 0.05.
    """
    with torch.no_grad():
        n, d, h, w = depth_prob.shape
        hw = h * w
        # Select top-6 depth bins per ray for ultra-fast GPU projection
        p_top, idx_top = depth_prob.float().topk(min(6, d), dim=1)
        pts_flat = pts_ego.view(n, d, hw, 3)
        idx_e = idx_top.view(n, -1, hw, 1).expand(-1, -1, -1, 3)
        pts_s = pts_flat.gather(1, idx_e)  # [N, K, HW, 3]
        ix = ((pts_s[..., 0] - X_RANGE[0]) / X_RANGE[2]).long()
        iy = ((pts_s[..., 1] - Y_RANGE[0]) / Y_RANGE[2]).long()
        iz = ((pts_s[..., 2] - Z_RANGE[0]) / Z_RANGE[2]).long()
        valid = (ix >= 0) & (ix < NX) & (iy >= 0) & (iy < NY) & (iz >= 0) & (iz < NZ)
        ix_c = ix.clamp(0, NX - 1)
        iy_c = iy.clamp(0, NY - 1)
        iz_c = iz.clamp(0, NZ - 1)
        occ_prob = F.softmax(occ_logits_3d.detach().float().squeeze(0), dim=-1)[..., :C_SEM]  # [X, Y, Z, 17]
        sampled = occ_prob[ix_c, iy_c, iz_c]  # [N, K, HW, 17]
        w_s = (p_top.view(n, -1, hw) * valid.float()).unsqueeze(-1)
        num = (sampled * w_s).sum(dim=1)  # [N, HW, 17]
        mass = num.sum(dim=-1)  # [N, HW]
        ok = mass > 0.05
    if not bool(ok.any().item()):
        return sem_logits_2d.sum() * 0.0
    q_tgt = (num[ok] / mass[ok].unsqueeze(-1).clamp_min(1e-6)).clamp_min(1e-6)
    log_p = F.log_softmax(sem_logits_2d.permute(0, 2, 3, 1).reshape(n, hw, C_SEM)[ok].float(), dim=-1)
    return weight * F.kl_div(log_p, q_tgt, reduction='batchmean')


def _depth_loss(d_prob, lidar_d):
    """Sparse real LiDAR depth cross-entropy loss (exact FlashOcc binning)."""
    valid = (lidar_d >= D_MIN) & (lidar_d < D_MAX)
    if not bool(valid.any().item()):
        return d_prob.sum() * 0.0
    bin_idx = ((lidar_d[valid] - D_MIN) / D_STEP).long().clamp(0, D_BINS - 1)
    pred = d_prob.permute(0, 2, 3, 1)[valid]
    return F.nll_loss(pred.clamp_min(1e-6).log(), bin_idx)


def _corrupt_val_seg(seg_prob, q_mode):
    if q_mode == 'clean':
        return seg_prob
    out = seg_prob.clone()
    if q_mode == 'local_vru_miss':
        # Real nuScenes VRU classes: bicycle(2), motorcycle(6), pedestrian(7)
        vru = out[:, 2] + out[:, 6] + out[:, 7]
        m = vru > 0.15
        out[:, 2] = 0.0; out[:, 6] = 0.0; out[:, 7] = 0.0
        out[:, 11] = out[:, 11] + vru * m.float()
        return out
    if q_mode == 'global_sem_wrong':
        return torch.roll(out, shifts=5, dims=1)
    if q_mode == 'sem_off':
        return torch.zeros_like(out)
    raise ValueError(q_mode)


@torch.no_grad()
def evaluate_real(model, pack, val_ids, q_mode, device, measure_timing=False):
    model.eval()
    inter = np.zeros(C_OCC, dtype=np.int64)
    union = np.zeros(C_OCC, dtype=np.int64)
    geo_i = geo_u = 0
    times_ms = []
    prev_l = None
    prev_sc = None
    if measure_timing:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    for idx in val_ids:
        sc = pack['scenes'][idx]
        feat = pack['feats'][idx].to(device)
        seg = _corrupt_val_seg(pack['segs'][idx].float(), q_mode).to(device)
        pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
        use_prev = (prev_l is not None) and (prev_sc == sc) and bool(pack['has_prev'][idx])
        p2c = pack['prev2cur'][idx] if use_prev else None
        if measure_timing:
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
        logits, _, _, cur_l = model.forward_frame(
            feat, seg, pts, prev_layered=(prev_l if use_prev else None), prev2cur=p2c, return_aux=False)
        if measure_timing:
            torch.cuda.synchronize()
            times_ms.append((time.perf_counter_ns() - t0) * 1e-6)
        prev_l, prev_sc = cur_l, sc

        pred = logits.argmax(dim=-1).squeeze(0).cpu().numpy()
        gt_d = np.load(pack['gt_paths'][idx])
        gt = gt_d['semantics']
        mc = gt_d['mask_camera'].astype(bool)
        p_v = pred[mc]
        g_v = gt[mc]
        for c in range(C_SEM):
            inter[c] += int(((p_v == c) & (g_v == c)).sum())
            union[c] += int(((p_v == c) | (g_v == c)).sum())
        gp = p_v < C_SEM
        gg = g_v < C_SEM
        geo_i += int((gp & gg).sum())
        geo_u += int((gp | gg).sum())

    ious = np.array([100.0 * inter[c] / max(union[c], 1) for c in range(C_SEM)])
    valid_c = union[:C_SEM] > 0
    miou = float(ious[valid_c].mean())
    geo_iou = 100.0 * geo_i / max(geo_u, 1)
    med_ms = float(np.median(times_ms[5:])) if (measure_timing and len(times_ms) > 5) else float('nan')
    vram = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if measure_timing else float('nan')
    return miou, geo_iou, ious, med_ms, vram


def run(args):
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[real-nusc] device={device} epochs={args.epochs} seed={args.seed}', flush=True)

    records = build_index()
    print(f'[real-nusc] Indexed {len(records)} keyframes '
          f'(train={sum(not r["is_val"] for r in records)}, val={sum(r["is_val"] for r in records)})', flush=True)
    pack = extract_or_load_cache(records, device=device, force=args.rebuild_cache)

    # Sanity check real coordinate projection & GT masks
    tr_ids = (~pack['is_val']).nonzero(as_tuple=False).squeeze(-1).tolist()
    va_ids = pack['is_val'].nonzero(as_tuple=False).squeeze(-1).tolist()
    gt0 = np.load(pack['gt_paths'][tr_ids[0]])
    n_vis = int(gt0['mask_camera'].sum())
    pts0 = make_frustum_ego(pack['s2e'][tr_ids[0]], pack['K'][tr_ids[0]], device)
    in_box = ((pts0[..., 0].abs() < 40) & (pts0[..., 1].abs() < 40) & (pts0[..., 2] >= -1) & (pts0[..., 2] < 5.4)).float().mean().item()
    lid_cov = (pack['lidar_d'][tr_ids[0]] > 0).float().mean().item()
    print(f'[sanity] mask_camera_valid={n_vis:,}  frustum_in_occ_box={100*in_box:.1f}%  lidar_depth_cov={100*lid_cov:.1f}%', flush=True)

    # Preload small GT arrays in uint8 CPU RAM for fast training (404 * 200*200*16 * 2 bytes ≈ 517 MiB)
    gts_sem = []
    gts_msk = []
    for gp in pack['gt_paths']:
        gd = np.load(gp)
        gts_sem.append(torch.from_numpy(gd['semantics']))
        gts_msk.append(torch.from_numpy(gd['mask_camera'].astype(bool)))

    variants = ('Real_Baseline_LSS', 'Real_PriorOcc_v33', 'Real_PriorOcc_v5_Unified')
    rows = []
    for var in variants:
        tv = time.perf_counter()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        model = RealOccModel(var, pack['depth_w'], pack['depth_b']).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        total_steps = args.epochs * len(tr_ids)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
        rng = np.random.default_rng(args.seed)

        # Build sequential prev-index map inside train split
        prev_idx_of = {}
        for j in range(1, len(tr_ids)):
            if pack['scenes'][tr_ids[j]] == pack['scenes'][tr_ids[j - 1]] and bool(pack['has_prev'][tr_ids[j]]):
                prev_idx_of[tr_ids[j]] = tr_ids[j - 1]

        model.train()
        for ep in range(args.epochs):
            order = rng.permutation(tr_ids)
            ep_loss = 0.0
            for idx in order:
                feat = pack['feats'][idx].to(device)
                seg = pack['segs'][idx].float().to(device)
                lid_d = pack['lidar_d'][idx].to(device)
                pts = make_frustum_ego(pack['s2e'][idx], pack['K'][idx], device)
                gt_s = gts_sem[idx].to(device).unsqueeze(0)
                gt_m = gts_msk[idx].to(device).unsqueeze(0)

                prev_l = None
                p2c = None
                if var == 'Real_PriorOcc_v5_Unified' and idx in prev_idx_of:
                    pid = prev_idx_of[idx]
                    with torch.no_grad():
                        pf = pack['feats'][pid].to(device)
                        ps = pack['segs'][pid].float().to(device)
                        pp = make_frustum_ego(pack['s2e'][pid], pack['K'][pid], device)
                        _, _, _, prev_l = model.forward_frame(pf, ps, pp, return_aux=False)
                    p2c = pack['prev2cur'][idx]

                logits, d_prob, aux, _ = model.forward_frame(
                    feat, seg, pts, prev_layered=prev_l, prev2cur=p2c, return_aux=True)
                l_occ = F.cross_entropy(logits[gt_m].float(), gt_s[gt_m].long())
                l_dep = _depth_loss(d_prob, lid_d)
                loss = l_occ + 0.5 * l_dep
                if aux is not None:
                    sem_log_2d = aux.pop('sem_logits_2d', None)
                    aux_l = model.uninet.compute_aux_losses(aux, gt_s, gt_m)
                    loss = loss + sum(aux_l.values())
                    if sem_log_2d is not None:
                        loss = loss + ray_project_3d_to_2d_geo_corr_loss(sem_log_2d, logits, d_prob, pts, weight=0.15)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'Non-finite loss in {var} ep={ep} idx={idx}: occ={l_occ.item()} dep={l_dep.item()}')
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.item())
            print(f'[{var}] ep {ep+1}/{args.epochs} avg_loss={ep_loss/len(tr_ids):.4f} ({time.perf_counter()-tv:.1f}s)', flush=True)

        for qm in ('clean', 'local_vru_miss', 'global_sem_wrong', 'sem_off'):
            miou, geo, ious, ms, vram = evaluate_real(
                model, pack, va_ids, qm, device, measure_timing=(qm == 'clean'))
            t_str = f'  ms={ms:5.2f} vram={vram:5.0f}MiB' if not math.isnan(ms) else ''
            print(
                f'[REAL-VAL] {qm:16s} {var:24s} p={n_params:7,}  mIoU={miou:5.2f}  Geo={geo:5.2f}  '
                f'road={ious[11]:5.2f} walk={ious[13]:5.2f} car={ious[4]:5.2f} trk={ious[10]:5.2f} '
                f'ped={ious[7]:5.2f} moto={ious[6]:5.2f} bike={ious[2]:5.2f} wall={ious[15]:5.2f} veg={ious[16]:5.2f}{t_str}',
                flush=True,
            )
            rows.append([
                qm, var, n_params, f'{miou:.3f}', f'{geo:.2f}',
                f'{ious[11]:.2f}', f'{ious[13]:.2f}', f'{ious[4]:.2f}', f'{ious[10]:.2f}',
                f'{ious[7]:.2f}', f'{ious[6]:.2f}', f'{ious[2]:.2f}', f'{ious[15]:.2f}', f'{ious[16]:.2f}',
                '' if math.isnan(ms) else f'{ms:.2f}', '' if math.isnan(vram) else f'{vram:.1f}',
            ])

    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['q_mode', 'model', 'params', 'miou', 'geo_iou', 'road', 'sidewalk',
                    'car', 'truck', 'pedestrian', 'motorcycle', 'bicycle', 'wall', 'vegetation',
                    'infer_ms', 'peak_vram_mib'])
        w.writerows(rows)
    print(f'[real-nusc] Saved -> {args.csv} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--rebuild-cache', action='store_true')
    ap.add_argument('--csv', type=Path, default=Path('experiment_reports/real_nuscenes_mini_eval.csv'))
    args = ap.parse_args()
    run(args)
