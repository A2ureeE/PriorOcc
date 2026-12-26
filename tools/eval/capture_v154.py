"""Audit six-scene original camera bytes, recorded drives, poses and batch schedule.

Single-process, sequential JPEG decode. Never create an encoder or sample logits.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src


CAMS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
        'CAM_BACK', 'CAM_BACK_RIGHT')
TOP = 'LIDAR_TOP'
ROOT = src.RAW/'v1.0-mini'


def matrix(item):
    """World or sensor homogeneous transform from nuScenes wxyz quaternions."""
    q = np.array(item['rotation'], np.float64)
    src.check(abs(q @ q - 1) < 1.e-4, 'Quaternion norm')
    w, x, y, z = q
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    t = np.eye(4)
    t[:3, :3] += 2*w*skew + 2*skew@skew
    t[:3, 3] = item['translation']
    return t


def relative(ref, capture):
    t = np.eye(4)
    t[:3, :3] = ref[:3, :3].T @ capture[:3, :3]
    t[:3, 3] = ref[:3, :3].T @ (capture[:3, 3] - ref[:3, 3])
    return t


def metadata(tokens):
    def rows(name):
        return src.read(ROOT/(name+'.json'))
    sensors = {r['token']: r['channel'] for r in rows('sensor')}
    calib = {r['token']: r for r in rows('calibrated_sensor')}
    pose = {r['token']: r for r in rows('ego_pose')}
    logs = {r['token']: r for r in rows('log')}
    meta = {r['name']: logs[r['log_token']] for r in rows('scene') if r['name'] in src.SIX}
    records = {t: {} for t in tokens}
    for x in rows('sample_data'):
        if not x['is_key_frame']:
            continue
        c = calib[x['calibrated_sensor_token']]
        key = sensors[c['sensor_token']]
        if key not in (*CAMS, TOP):
            continue
        table = records[x['sample_token']]
        src.check(key not in table and Path(x['filename']).parent.name == key, 'Sensor key mismatch')
        table[key] = (x, matrix(pose[x['ego_pose_token']]), c)
    src.check(all(set(table) == set((*CAMS, TOP)) for table in records.values()), 'Missing sensor')
    return meta, [records[t] for t in tokens]


def camera(record, ref):
    x, rig, cal = record
    mat = relative(ref, rig) @ matrix(cal)
    raw = src.RAW/x['filename']
    data = raw.read_bytes()
    with Image.open(BytesIO(data)) as im:
        src.check(im.size == (x['width'], x['height']), 'Camera dimensions')
        rgb = np.asarray(im.convert('RGB').resize((704, 256), Image.BILINEAR))
    sx, sy = 704/x['width'], 256/x['height']
    scale = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    k = scale @ np.asarray(cal['camera_intrinsic'])
    return raw, sha256(data).hexdigest(), src.digest(rgb), k, mat


def join(digests):
    return sha256('|'.join(digests).encode('ascii')).hexdigest()


def align(names, tokens, raw, logs, pack):
    from tools.eval import bench_camera_ingest as replay
    frames = replay.live.seg.source.build_index()
    src.check(len(frames) == len(names), 'Missing replay frame')
    rows, times, pos, small, image = [], {}, {}, {}, {}
    seen, seen_small = set(), set()
    for i, s in enumerate(names):
        if s not in src.SIX:
            continue
        row = raw[i]
        lidar, ego, _ = row[TOP]
        ref = frames[i]
        src.check(Path(ref['gt_path']).parent.name == tokens[i], 'Replayed GT token')
        expected = [Path(p).resolve() for p in replay.paths(ref)]
        views = [camera(row[k], ego) for k in CAMS]
        filenames, original, pixels, k, s2e = map(list, zip(*views))
        src.check(expected == [p.resolve() for p in filenames], 'Different replay input files')
        seen.update(original)
        seen_small.update(pixels)
        small[i] = pixels
        image[i] = dict(k=np.array(k), s2e=np.array(s2e))
        np.testing.assert_allclose(pack['K'][i], k, rtol=0, atol=1.e-4)
        np.testing.assert_allclose(pack['s2e'][i], s2e, rtol=0, atol=5.e-6)
        log = logs[s]
        times.setdefault(s, []).append(lidar['timestamp'])
        pos.setdefault(s, []).append(ego[:2, 3])
        rows.append(dict(scene=s, frame=i, sample=tokens[i], log=log['logfile'], location=log['location'],
                         lidar_us=lidar['timestamp'], x=ego[0, 3], y=ego[1, 3],
                         jpeg6=join(original), resized6=join(pixels)))
        if len(rows) % 60 == 0:
            print('Matched JPEGs', 6*len(rows), flush=True)
    src.check(len(seen) == len(seen_small) == 242*6, 'Repeated JPEG or resized view')
    return rows, times, pos, small, image


def audit_shards(raw, small, image, pack, tokens, anchors):
    stats = Counter()
    for shard in src.read(src.ROOT/'v131_inputs.json')['shards']:
        if shard['phase'] != 'train':
            continue
        record = src.load(src.BASE/'v131_stable'/shard['name'])
        for r, token in enumerate(record['token']):
            i = anchors[shard['start']+r]
            src.check(token == tokens[i], 'Training token alignment')
            src.check(str(record['lidar_path'][r]).endswith(raw[i][TOP][0]['filename']), 'LiDAR alignment')
            depth = record['lidar_depth'][6*r:6*r+6]
            src.check(torch.equal(depth, pack['lidar_d'][i]), 'LiDAR depth mismatch')
            stats['depth_frames'] += 1
            for j, t in enumerate((i-1, i)):
                x, ref, _ = raw[t][TOP]
                prev, pose, _ = raw[t-1][TOP]
                delta = relative(ref, pose)
                gap = (x['timestamp']-prev['timestamp'])/1.e6
                np.testing.assert_allclose(record['prev2cur'][r, j], delta, rtol=0., atol=5.e-6)
                np.testing.assert_allclose(record['gaps'][r, j], gap, rtol=0., atol=1.e-6)
                np.testing.assert_allclose(record['s2e'][r, j], image[t]['s2e'], rtol=0., atol=5.e-6)
                np.testing.assert_allclose(record['K'][r, j], image[t]['k'], rtol=0., atol=1.e-4)
                got = [src.digest(view.numpy()) for view in record['rgb'][r, j]]
                src.check(record['image_valid'][r, j] and got == small[t], 'Training camera byte mismatch')
                stats['previous_rgb' if j == 0 else 'current_rgb'] += len(got)
                stats['increments'] += 1
        del record
    src.check(stats['increments'] == len(anchors)*2, 'Missing increment')
    return stats


def distances(logs, times, pos):
    rows = []
    for a, b in combinations(src.SIX, 2):
        la, lb = logs[a], logs[b]
        same = la['token'] == lb['token']
        if la['location'] != lb['location']:
            src.check(not same, 'Log spans mismatched map frames')
            continue
        d = np.linalg.norm(np.array(pos[a])[:, None, :]-np.array(pos[b])[None, :, :], axis=2)
        gap = max(min(times[b])-max(times[a]), min(times[a])-max(times[b]))/1.e6
        rows.append(dict(a=a, b=b, location=la['location'], same_log=same,
                         nearest_m=d.min(), gap_s=gap, grid_clearance_bound_m=d.min()-80*np.sqrt(2)))
    return rows


def verify_schedule(names, anchors):
    """Rebuild the schedule prescribed in source, not a log of actual batch IDs."""
    from tools.eval import train_camera_mini as recipe
    output = []
    for fold in src.PAIRS:
        _, train, _, _ = src.partition(names, anchors, fold)
        for seed in range(2):
            for ep in range(3):
                rng = np.random.default_rng(np.random.SeedSequence([131, seed, ep]))
                order = rng.permutation(train).tolist()
                expected = [order[j:j+4] for j in range(0, len(order), 4)]
                src.check(expected == recipe.batches(train, seed, ep), 'Unexpected schedule')
                for j, group in enumerate(expected):
                    output.append(dict(fold=fold, seed=seed, epoch=ep+1, update=ep*len(expected)+j+1,
                                       count=len(group), frames='|'.join(map(str, group))))
    return output


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names, tokens, anchors = src.chronology(src.RAW)
    logs, raw = metadata(tokens)
    pack = src.load(src.BASE/'v86_rgb.pt')
    rows, times, pos, small, image = align(names, tokens, raw, logs, pack)
    stats = audit_shards(raw, small, image, pack, tokens, anchors)
    pairs = distances(logs, times, pos)
    batches = verify_schedule(names, anchors)
    src.check(not torch.cuda.is_initialized(), 'Unexpected device')
    out.mkdir(parents=True, exist_ok=False)
    src.save(out/'capture.csv', rows)
    src.save(out/'map_pairs.csv', pairs)
    src.save(out/'expected_batches.csv', batches)
    result = dict(**stats, frame_count=len(rows), unique_jpegs=len(rows)*6,
                  expected_common_batches=len(batches), logs=len(set(r['log'] for r in rows)),
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=src.ROOT/'v154_capture')
    run(parser.parse_args().out)
