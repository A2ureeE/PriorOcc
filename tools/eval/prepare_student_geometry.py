"""Prepare aligned RGB training geometry without any teacher, features or segmentation files."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval.audit_priorocc_mini_inputs import relative_pose, source


def geometry(records, root):
    meta = root/'v1.0-mini'
    poses = {p['token']:p for p in json.loads((meta/'ego_pose.json').read_text())}
    by_name = {r['filename']:r for r in json.loads((meta/'sample_data.json').read_text())
               if r['is_key_frame']}
    def metadata(path, token):
        item = by_name[Path(path).relative_to(root).as_posix()]
        if item['sample_token'] != token:
            raise ValueError('Mismatched timestamp')
        return item
    views, intrinsics, depths = [], [], []
    for record in records:
        lidar = metadata(record['lidar_path'],record['token'])
        ref = poses[lidar['ego_pose_token']]
        if len(record['cams']) != 6:
            raise ValueError('Expected all six views')
        for cam in record['cams']:
            info = metadata(cam['img_path'],record['token'])
            h,w = info['height'],info['width']
            pose = relative_pose(ref, poses[info['ego_pose_token']])
            calibrated = (pose @ cam['s2e']).astype(np.float32)
            intrinsic = cam['K'].copy()
            intrinsic[0] *= source.IMG_W/w
            intrinsic[1] *= source.IMG_H/h
            scale = np.array([source.IMG_W/w, source.IMG_H/h],dtype=np.float32)
            intrinsic[:2,2] += (scale-1.)*.5
            depth = source._project_lidar_depth(record['lidar_path'],record['lidar_s2e'],
                                                dict(cam,s2e=calibrated),(h,w),pixel_center=True)
            views.append(calibrated)
            intrinsics.append(intrinsic)
            depths.append(depth)

    def group(items):
        return torch.from_numpy(np.stack(items)).unflatten(0,(len(records),6))
    return dict(s2e=group(views),K=group(intrinsics),lidar_d=group(depths),
                prev2cur=torch.from_numpy(np.stack([r['prev_to_cur'] for r in records])),
                has_prev=torch.tensor([r['has_prev'] for r in records]),
                is_val=torch.tensor([r['is_val'] for r in records]),
                gt_paths=[r['gt_path'] for r in records],scenes=[r['scene'] for r in records])


def run(args):
    torch.set_num_threads(1)
    start = time.perf_counter()
    pack = geometry(source.build_index(),source.DATA_ROOT)
    with args.out.open('xb') as f:
        torch.save(pack,f)
    stats = dict(frames=len(pack['scenes']), keys=sorted(pack), size=args.out.stat().st_size,
                 seconds=time.perf_counter()-start,
                 sha256=hashlib.sha256(args.out.read_bytes()).hexdigest())
    if args.compare is not None:
        # A separate, optional parity audit after serialization.
        ref = torch.load(args.compare,map_location='cpu',weights_only=True)
        for key, val in pack.items():
            if torch.is_tensor(val):
                torch.testing.assert_close(val,ref[key],rtol=0,atol=0,check_dtype=False)
            elif val != ref[key]:
                raise ValueError('Metadata mismatch: '+key)
        stats['matched_after_save'] = str(args.compare)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    with args.report.open('x') as f:
        json.dump(stats,f,indent=2)
        f.write('\n')
    print(stats)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--compare',type=Path)
    ap.add_argument('--report',type=Path,required=True)
    run(ap.parse_args())
