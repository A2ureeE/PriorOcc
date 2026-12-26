"""Single-frame PriorOcc v8 inference from six RGB files and calibration.

The input JSON contains a "cams" array. Each item supplies img_path, K (3x3
raw-image intrinsics) and s2e (4x4 camera-to-reference transform, metres).
Image paths are relative to the manifest unless absolute. This entry point
never loads an evaluation cache, external segmentation, GT or sample index.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import eval_real_nuscenes_v7 as bench
from tools.eval.check_priorocc_v7_images import rgb, source


def camera_inputs(path):
    cams = json.loads(path.read_text(encoding='utf-8'))['cams']
    if len(cams) != 6:
        raise ValueError('Expected exactly six views')
    scaled, poses, images = [], [], []
    for c in cams:
        k, pose = torch.tensor(c['K'], dtype=torch.float32), torch.tensor(c['s2e'], dtype=torch.float32)
        if k.shape != (3, 3) or pose.shape != (4, 4) or not torch.isfinite(k).all() or not torch.isfinite(pose).all():
            raise ValueError('Invalid camera matrices')
        if k[0, 0] <= 0 or k[1, 1] <= 0 or k.det().abs() < 1e-8:
            raise ValueError('Invalid focal length or singular intrinsics')
        p = path.parent / c['img_path']
        with Image.open(p) as im:
            w, h = im.size
        # Match the original v8 training protocol, without the aligned-cache offset.
        k[0] *= source.IMG_W / w
        k[1] *= source.IMG_H / h
        images.append(dict(img_path=p))
        scaled.append(k)
        poses.append(pose)
    return dict(cams=images), torch.stack(poses), torch.stack(scaled)


@torch.inference_mode()
def predict(manifest, backbone, checkpoint, device):
    record, poses, intrinsics = camera_inputs(manifest)
    encoder = source.FrozenFlashOccBackbone(backbone).eval().to(device)
    # S and P differ only by the training loss and share the entire inference graph.
    model = bench.RealV7BenchModel('Real_v8_student', encoder.depth_w, encoder.depth_b)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.to(device).eval()
    images = rgb(record, device)
    pts = bench.make_frustum_ego(poses, intrinsics, device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        feat = encoder(images)
    logits = model(feat, pts)
    if logits.shape != (1, 200, 200, 16, 18) or not torch.isfinite(logits).all():
        raise ValueError('Invalid occupancy output')
    return logits[0].argmax(-1).byte().cpu().numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--backbone', type=Path, required=True)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    labels = predict(args.manifest, args.backbone, args.checkpoint, args.device)
    with args.out.open('xb') as f:
        np.save(f, labels, allow_pickle=False)
    print('XYZ', labels.shape, 'occupied', int((labels != 17).sum()))
