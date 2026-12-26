"""Compare six-view deployment with cached RGB inference on one common train frame.

The temporary manifest is rebuilt from nuScenes sensor metadata. No occupancy
or LiDAR observations are opened. Direct v9.7 variants also read six external
PNGs. Agreement is not accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import predict_priorocc_v8 as deploy
from tools.eval.audit_priorocc_mini_inputs import relative_pose

bench, source = deploy.bench, deploy.source


def train_frame(pack, checkpoints):
    """Require original student filenames and a recorded, reproducible split."""
    required = {'K', 's2e', 'feats', 'depth_w', 'depth_b', 'scenes', 'gt_paths', 'is_val'}
    allowed = required | {'lidar_d', 'has_prev', 'prev2cur'}
    if not required <= set(pack) <= allowed:
        raise ValueError('Expected an RGB feature cache without segmentation or label tensors')
    names = pack['scenes']
    train, val = bench.scene_split(names, 0)
    if pack['is_val'].shape != (len(names),) or pack['is_val'].nonzero().flatten().tolist() != val:
        raise ValueError('Incorrect base split')
    common = set(train)
    runs = []
    for ckpt in checkpoints:
        name, _, seed = ckpt.stem.rpartition('_')
        if name not in bench.STUDENT_VARIANTS or not seed.isdecimal() or ckpt.suffix != '.pth':
            raise ValueError('Expected original student checkpoint filenames')
        meta = json.loads((ckpt.parent / 'run.json').read_text())
        args = meta['args']
        fold = args.get('fold', 0)
        first = args.get('first_seed', 0)
        if name not in args['variants'] or int(seed) not in range(first, first + args['n_seeds']):
            raise ValueError('Checkpoint variant or seed differs from run.json')
        if not args.get('cache') or deploy.student_settings(ckpt) != (name, True):
            raise ValueError('Expected training with aligned camera geometry')
        train, val = bench.scene_split(names, fold)
        if meta['train'] != train or meta['val'] != val:
            raise ValueError('Checkpoint split differs from run.json')
        common.intersection_update(train)
        runs.append(dict(variant=name, seed=int(seed), fold=fold))
    if not common or not runs:
        raise ValueError('No common train frame')
    return min(common), runs


def manifest_cameras(root, pack, index):
    """Recompute the first sample of the first common training scene independently."""
    def table(key):
        return json.loads((root / 'v1.0-mini' / (key + '.json')).read_text())

    scene = pack['scenes'][index]
    token, = [s['first_sample_token'] for s in table('scene') if s['name'] == scene]
    # Cache stores its sample ID only as part of a path. Never open that path.
    identity = Path(pack['gt_paths'][index]).parent
    if identity.name != token or identity.parent.name != scene:
        raise ValueError('Training frame identity mismatch')
    poses = {p['token']: p for p in table('ego_pose')}
    sensors = {s['token']: s for s in table('calibrated_sensor')}
    rows = {}
    for row in table('sample_data'):
        if row['sample_token'] == token and row['is_key_frame']:
            channel = Path(row['filename']).parent.name
            if channel in rows:
                raise ValueError('Repeated sensor in frame')
            rows[channel] = row
    reference = poses[rows['LIDAR_TOP']['ego_pose_token']]
    cams = []
    for channel in source.CAM_ORDER:
        row = rows[channel]
        sensor = sensors[row['calibrated_sensor_token']]
        s2e = source._se3_mat(sensor['translation'], sensor['rotation'])
        aligned = relative_pose(reference, poses[row['ego_pose_token']]) @ s2e
        cams.append(dict(img_path=str((root / row['filename']).resolve()),
                         K=sensor['camera_intrinsic'], s2e=aligned.astype(np.float32).tolist()))
    return cams


def check_calibration(manifest, pack, index):
    _, poses, intrinsics = deploy.camera_inputs(manifest, pixel_center=True)
    for key, matrix in [('K', intrinsics), ('s2e', poses)]:
        if not torch.equal(matrix, pack[key][index]):
            raise ValueError(f'Camera calibration mismatch in {key}')


def cached_prediction(pack, index, variant, ckpt, device):
    model = bench.RealV7BenchModel(variant, pack['depth_w'], pack['depth_b'])
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
    model.to(device).eval()
    pts = bench.make_frustum_ego(pack['s2e'][index], pack['K'][index], device)
    external = None
    if variant in bench.PRIOR_INPUTS:
        external = bench.external_input(model, pack, index, device)
    logits = model(bench.frame_features(pack,index,device,variant), pts, external=external)
    if logits.shape != (1, 200, 200, 16, 18) or not torch.isfinite(logits).all():
        raise ValueError('Invalid cached prediction')
    return logits[0].argmax(-1).byte().cpu().numpy()


def differences(rgb, cached):
    if rgb.shape != cached.shape or rgb.shape != (200, 200, 16):
        raise ValueError('Expected matching XYZ predictions')
    different = rgb != cached
    flipped = (rgb == 17) != (cached == 17)
    return dict(voxels=rgb.size, different=int(different.sum()), free_occupied_flips=int(flipped.sum()),
                occupied_class_changes=int((different & ~flipped).sum()),
                rgb_occupied=int((rgb != 17).sum()), cached_occupied=int((cached != 17).sum()),
                agreement_percent=100. * (1. - float(different.mean())))


@torch.inference_mode()
def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack = bench.input_cache(args.cache, mmap=True)
    rgb_pack = {k:v for k,v in pack.items() if k not in ('segs','layout','scales','scale_sha256')}
    index, results = train_frame(rgb_pack, args.checkpoints)
    direct = any(r['variant'] in bench.PRIOR_INPUTS for r in results)
    if direct != ('segs' in pack):
        raise ValueError('Use the aligned segmentation cache only for a direct-prior comparison')
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'views.json'
        cameras = manifest_cameras(source.DATA_ROOT, pack, index)
        if direct:
            for c in cameras:
                rel = Path(c['img_path']).relative_to(source.DATA_ROOT)
                c['seg_path'] = str(source.DATA_ROOT / 'seg_2d_labels' / rel.with_suffix('.png'))
        path.write_text(json.dumps(dict(cams=cameras)))
        if direct:
            torch.testing.assert_close(deploy.manifest_prior(path),
                                       bench.pv7.mapped_cityscapes(pack['segs'][index]), rtol=0, atol=0)
            if 'layout' in pack:
                q = bench.pv7.mapped_cityscapes(pack['segs'][index])
                torch.testing.assert_close(deploy.manifest_prior(path, True),
                                           bench.pack_prior(q, pack['layout'][index]), rtol=0, atol=0)
        check_calibration(path, pack, index)
        for ckpt, row in zip(args.checkpoints, results):
            if direct:
                row['external_at_inference'] = row['variant'] in bench.PRIOR_INPUTS
            row['sha256'] = hashlib.sha256(ckpt.read_bytes()).hexdigest()
            cached = cached_prediction(pack, index, row['variant'], ckpt, args.device)
            rgb = deploy.predict(path, args.backbone, ckpt, args.device)
            row.update(differences(rgb, cached))
    report = dict(train_index=index, views=6, K_exact=True, s2e_exact=True, comparisons=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--backbone', type=Path, default=source.CKPT_PATH)
    parser.add_argument('--device', type=torch.device, default=torch.device('cuda'))
    parser.add_argument('--out', type=Path, required=True)
    run(parser.parse_args())
