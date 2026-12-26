"""Single-frame PriorOcc v8 inference from six RGB files and calibration.

The input JSON contains a "cams" array. Each item supplies img_path, K (3x3
raw-image intrinsics) and s2e (4x4 camera-to-reference transform, metres).
For time-aligned runs each s2e must already refer to the shared reference
timestamp. Pixel-center correction only adjusts the resized intrinsics.
Image paths are relative to the manifest unless absolute. This entry point
never loads an evaluation cache, GT or sample index. Only direct-prior
variants require seg_path per camera. The v10.3 teacher is training-only.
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


def student_settings(checkpoint, pixel_center=None):
    """Read only the run metadata, never the training data it references."""
    settings = bench.checkpoint_metadata(checkpoint)
    name = checkpoint.stem.rsplit('_', 1)[0]
    if name in bench.STUDENT_VARIANTS and settings.get('variants') and name not in settings['variants']:
        raise ValueError('Student variant differs from training metadata')
    if name not in bench.STUDENT_VARIANTS:
        variants = settings.get('variants', [])
        if name in variants or name in bench.JOINT_VARIANTS:
            raise ValueError('Expected a student checkpoint')
        students = [v for v in variants if v in bench.STUDENT_VARIANTS]
        if variants and len(students) != 1:
            raise ValueError('Cannot identify the student. Keep the original checkpoint filename.')
        name = students[0] if students else 'Real_v8_student'
    if pixel_center is None:
        cache = Path(str(settings.get('cache', '')).replace('\\', '/')).name
        if cache in ('mini_aligned.pt', 'v86_rgb.pt', 'v98_inputs.json', 'v101_inputs.json','v101_rgb.json'):
            pixel_center = True
        elif cache == 'index_v1.pt':
            pixel_center = False
        elif not cache:
            pixel_center = name in (bench.SURFACE_STUDENTS + bench.PNG_STUDENTS
                                    + bench.SCALE_STUDENTS + bench.V9_TEACHER)
        else:
            raise ValueError('Unknown resize convention. Pass --pixel-center or --no-pixel-center.')
    return name, pixel_center


def camera_inputs(path, *, pixel_center=False):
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
        k[0] *= source.IMG_W / w
        k[1] *= source.IMG_H / h
        if pixel_center:
            scale = k.new_tensor([source.IMG_W / w, source.IMG_H / h])
            k[:2, 2] += (scale - 1.) * .5
        images.append(dict(img_path=p))
        scaled.append(k)
        poses.append(pose)
    return dict(cams=images), torch.stack(poses), torch.stack(scaled)


@torch.inference_mode()
def predict(manifest, backbone, checkpoint, device, *, pixel_center=None):
    variant, pixel_center = student_settings(checkpoint, pixel_center)
    record, poses, intrinsics = camera_inputs(manifest, pixel_center=pixel_center)
    encoder = source.FrozenFlashOccBackbone(backbone).eval().to(device)
    model = bench.RealV7BenchModel(variant, encoder.depth_w, encoder.depth_b)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
    model.to(device).eval()
    images = rgb(record, device)
    pts = bench.make_frustum_ego(poses, intrinsics, device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda' and torch.cuda.is_bf16_supported()):
        feat = encoder(images,return_scales=True) if variant in bench.SCALE_STUDENTS else encoder(images)
    if variant in bench.PRIOR_INPUTS:
        prior = manifest_prior(manifest, variant in bench.LAYOUT_STUDENTS).to(device)
        logits = model(feat, pts, external=prior)
    else:
        logits = model(feat, pts)
    if logits.shape != (1, 200, 200, 16, 18) or not torch.isfinite(logits).all():
        raise ValueError('Invalid occupancy output')
    return logits[0].argmax(-1).byte().cpu().numpy()


def manifest_prior(path, layout=False):
    cams = json.loads(path.read_text(encoding='utf-8'))['cams']
    if len(cams) != 6 or any(not c.get('seg_path') for c in cams):
        raise ValueError('Expected one seg_path per camera')
    names = [path.parent / c['seg_path'] for c in cams]
    for name in names:
        if not name.is_file():
            raise FileNotFoundError(name)
    if layout:
        import runpy
        code = Path(__file__).resolve().parents[2]/'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'
        read = runpy.run_path(str(code))['load_segmentation']
        q,xy = zip(*(read(name,with_layout=True) for name in names))
        return bench.pack_prior(bench.pv7.mapped_cityscapes(torch.from_numpy(np.stack(q))),
                                torch.from_numpy(np.stack(xy)))
    q = torch.from_numpy(np.stack([source._load_seg_prob(name) for name in names]))
    return bench.pv7.mapped_cityscapes(q.half())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--backbone', type=Path, required=True)
    parser.add_argument('--pixel-center', action=argparse.BooleanOptionalAction, default=None,
                        help='Apply the aligned PIL half-pixel offset. Defaults to the training cache convention.')
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    labels = predict(args.manifest, args.backbone, args.checkpoint, args.device, pixel_center=args.pixel_center)
    with args.out.open('xb') as f:
        np.save(f, labels, allow_pickle=False)
    print('XYZ', labels.shape, 'occupied', int((labels != 17).sum()))
