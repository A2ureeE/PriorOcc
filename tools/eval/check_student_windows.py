"""Replay all mini windows rebuilt from BEVDet-style infos against the geometry cache."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval.check_priorocc_v7_images import pixels, source
from tools.eval.forecast_paths import frame_times

adapter = runpy.run_path(str(ROOT/'projects/mmdet3d_plugin/datasets/priorocc_student_window.py'))


def build_infos(root):
    def rows(name):
        return json.loads((root/'v1.0-mini'/(name+'.json')).read_text())

    poses = {r['token']: r for r in rows('ego_pose')}
    cal = {r['token']: r for r in rows('calibrated_sensor')}
    data = rows('sample_data')
    channels = {(r['sample_token'], Path(r['filename']).parent.name): r for r in data if r['is_key_frame']}
    infos = []
    names = {r['token']: r['name'] for r in rows('scene')}
    for s in sorted(rows('sample'), key=lambda r: r['timestamp']):
        tok = s['token']
        lidar = channels[tok, 'LIDAR_TOP']
        p = poses[lidar['ego_pose_token']]
        cams = {}
        for c in source.CAM_ORDER:
            row = channels[tok, c]
            ext = cal[row['calibrated_sensor_token']]
            pose = poses[row['ego_pose_token']]
            cams[c] = dict(data_path=row['filename'], sample_data_token=row['token'],
                           timestamp=row['timestamp'], cam_intrinsic=ext['camera_intrinsic'],
                           ego2global_rotation=pose['rotation'], ego2global_translation=pose['translation'],
                           sensor2ego_rotation=ext['rotation'], sensor2ego_translation=ext['translation'])
        infos.append(dict(token=tok, scene_token=s['scene_token'], prev=s['prev'], next=s['next'],
                          timestamp=s['timestamp'], lidar_path=lidar['filename'], cams=cams,
                          ego2global_rotation=p['rotation'], ego2global_translation=p['translation'],
                          occ_path=str(root/'gts'/names[s['scene_token']]/tok)))
    return infos, adapter['index_sensors'](data)


def run(args):
    infos, sensors = build_infos(source.DATA_ROOT)
    pack = torch.load(args.cache, map_location='cpu', weights_only=True)
    records, clock = source.build_index(), frame_times(pack)
    indices = {Path(p).parent.name: i for i, p in enumerate(pack['gt_paths'])}
    if len(indices) != 404 or len(infos) != 404 or len(records) != 404:
        raise ValueError('Expected the full mini set')
    counts, decoded, maximum = Counter(), set(), Counter()
    distinct, images = 0, 0

    def compare(key, value, ref):
        maximum[key] = max(maximum[key], float(np.abs(value-ref).max()))
        np.testing.assert_array_equal(value, ref, err_msg=key)

    for i, info in enumerate(infos):
        w = adapter['student_window'](infos, i, sensors, data_root=source.DATA_ROOT)
        j = indices[w['token']]
        if records[j]['token'] != info['token']:
            raise ValueError('Reference token drift')
        length = int(pack['has_prev'][j])
        length += int(length > 0 and pack['has_prev'][j-1])
        counts[length] += 1
        distinct += int(info['timestamp'] != sensors[w['token']]['LIDAR_TOP']['timestamp'])
        if length != w['history_length'] or list(w['image_valid']) != [length > 0, True]:
            raise ValueError('History length mismatch')
        pair = (w['scene_token'], length)
        decode = args.all_rgb or pair not in decoded
        if decode:
            rgb = adapter['load_rgb'](w)
            decoded.add(pair)
            if not length and rgb[0].any():
                raise ValueError('Non-empty cold start')
        for back in range(1 + int(length > 0)):
            k = j - back
            for key in ('K', 's2e'):
                compare(key, w[key][1-back], pack[key][k].numpy())
            if tuple(c['img_path'] for c in records[k]['cams']) != w['paths'][1-back]:
                raise ValueError('Camera order or location drift')
            if decode:
                np.testing.assert_array_equal(rgb[1-back], pixels(records[k]).numpy())
                images += 6
        for back in range(2):
            k = j-back
            ref = pack['prev2cur'][k].numpy() if back < length else np.eye(4)
            compare('prev2cur', w['prev2cur'][1-back], ref)
            compare('gaps', w['gaps'][1-back], clock[k]-clock[k-1] if back < length else 0.)
    report = dict(cache=str(args.cache), frames=len(infos), history=dict(counts),
                  sample_lidar_timestamp_differences=distinct, max_abs=dict(maximum),
                  raw_images_checked_with_repeats=images, decoded_all_windows=args.all_rgb)
    with args.out.open('x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print(report)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache', type=Path, default=Path('work_dirs/v85_geometry.pt'))
    ap.add_argument('--all-rgb', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    run(ap.parse_args())
