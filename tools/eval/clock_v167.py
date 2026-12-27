"""Timing sensitivity at fixed future horizons, using raw LiDAR sweep poses only to score.

A nominal forecast and the standard keyframe target are always retained.
A second, diagnostic target uses the closest *measured* sweep to the nominal
LiDAR time, only when its clock differs by <=25 ms. No extrapolated ground
truth. No interpolation of occupancy labels or new mIoU metric.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import sources_v154 as src, capture_v154 as capture


def sweep_poses(names, tokens):
    """Collect the measured scan time and pose, including non-keyframe sweeps."""
    scene = dict(zip(tokens, names))
    ego = {r['token']: r for r in src.read(capture.ROOT/'ego_pose.json')}
    sensors = {r['token']: r['channel'] for r in src.read(capture.ROOT/'sensor.json')}
    calib = {r['token']: sensors[r['sensor_token']] for r in
             src.read(capture.ROOT/'calibrated_sensor.json')}
    streams, keys = defaultdict(list), {}
    for rec in src.read(capture.ROOT/'sample_data.json'):
        if calib[rec['calibrated_sensor_token']] != capture.TOP:
            continue
        t = rec['timestamp']
        pose = ego[rec['ego_pose_token']]
        src.check(pose['timestamp'] == t, 'Mismatched pose clock')
        token = rec['sample_token']
        record = (t, capture.matrix(pose))
        streams[scene[token]].append(record)
        if rec['is_key_frame']:
            src.check(token not in keys, 'Duplicate keyframe clock')
            keys[token] = record
    table = {}
    for key, rows in streams.items():
        stamps, transforms = zip(*sorted(rows, key=lambda pair: pair[0]))
        src.check(min(np.diff(stamps)) > 0, 'Duplicate sweep clock')
        table[key] = (np.asarray(stamps), np.stack(transforms))
    src.check(len(keys) == len(tokens) and set(table) == set(names), 'Incomplete LiDAR sequence')
    return table, [keys[t] for t in tokens]


def closest(stamps, t, max_us=25000):
    """A missing match does not justify extending the trajectory or changing scenes."""
    at = int(np.argmin(np.abs(stamps-t)))
    return at if abs(int(stamps[at])-t) <= max_us else None


def ring(a, b, radius=20.):
    """RMS position difference for a uniform ring about the anchor origin."""
    delta = a[:2]-b[:2]
    return float(np.sqrt((delta[:, 2]**2).sum()+.5*radius**2*(delta[:, :2]**2).sum()))


def score_clock(prediction, source, future, stream, step, planar):
    """Compute target-side numbers after prediction. 'future' is the stored keyframe."""
    stamps, transforms = stream
    nominal = source[0]+500000*step
    actual = planar(capture.relative(future[1], source[1]))
    err = ring(prediction, actual)
    j = closest(stamps, nominal)
    row = dict(elapsed_us=future[0]-source[0], residual_us=future[0]-nominal,
               keyframe_error_m=err, supported=int(j is not None), near_residual_us=None,
               near_error_m=None, target_shift_m=None, error_difference_m=None)
    if j is not None:
        near = planar(capture.relative(transforms[j], source[1]))
        compare = ring(prediction, near)
        row.update(near_residual_us=int(stamps[j])-nominal, near_error_m=compare,
                   target_shift_m=ring(actual, near), error_difference_m=err-compare)
    return row


def summaries(rows):
    result = []
    for name in ('six', 'dev', *src.SIX, *src.EXCLUDED):
        for step in (1, 2, 3, 4):
            subset = [r for r in rows if name in (r['set'], r['scene']) and r['step'] == step]
            keep = [r for r in subset if r['supported']]
            time = np.asarray([r['residual_us'] for r in subset])
            shifted = np.asarray([r['target_shift_m'] for r in keep])
            rc = dict(subset=name, step=step, windows=len(subset), usable=len(keep),
                      min_ms=float(time.min()/1000), max_ms=float(time.max()/1000),
                      abs_ge_50ms=int((abs(time) >= 50000).sum()),
                      near_abs_max_ms=max(abs(r['near_residual_us']) for r in keep)/1000,
                      shift_ge_40cm=int((shifted >= .4).sum()))
            for k in ('keyframe_error_m', 'near_error_m', 'target_shift_m', 'error_difference_m'):
                data = [r[k] for r in keep]
                rc[k] = float(np.mean(data))
                rc[k+'_median'] = float(np.median(data))
                rc[k+'_p90'] = float(np.percentile(data, 90))
            result.append(rc)
    return result


def run(out):
    src.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from tools.eval import ego_motion
    from tools.eval.check_student_windows import reference_motion
    names, tokens, training = src.chronology(src.RAW)
    streams, keys = sweep_poses(names, tokens)
    pack = dict(scenes=names, gt_paths=[src.RAW/'gts'/s/t/'labels.npz' for s, t in zip(names, tokens)],
                has_prev=[bool(i and names[i-1] == s) for i, s in enumerate(names)])
    inc = reference_motion(pack).numpy()
    raw = [i for i in range(2, len(names)-4) if names[i-2] == names[i+4]]
    src.check([j for j in raw if names[j] in src.SIX] == training, 'Window mismatch')
    rows = []
    for i in raw:
        scene = names[i]
        gaps = np.diff([t/1.e6 for t, _ in keys[i-2:i+1]])
        poses = ego_motion.predict(inc[i-1:i+1], gaps, 'acceleration')
        for k in range(1, 5):
            s = score_clock(poses[k], keys[i], keys[i+k], streams[scene], k, ego_motion.fc.planar)
            rows.append(dict(scene=scene, set='six' if scene in src.SIX else 'dev',
                             anchor=i, target=i+k, step=k, **s))
    summary = summaries(rows)
    info = dict(scans=sum(len(s) for s, _ in streams.values()), anchors=len(raw),
                forecasts=len(rows), supported=sum(r['supported'] for r in rows), tolerance_us=25000,
                forecast='acceleration', radius_m=20., inference_uses_future=False,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    src.check(not torch.cuda.is_initialized(), 'Unexpected CUDA initialization')
    out.mkdir(parents=True, exist_ok=False)
    src.save(out/'windows.csv', rows)
    src.save(out/'summary.csv', summary)
    (out/'checks.json').write_text(json.dumps(info, indent=2)+'\n')
    for r in summary[:8]:
        print(r['subset'], r['step'], r['windows'], r['usable'], r['abs_ge_50ms'],
              r['shift_ge_40cm'], *(round(r[k], 5) for k in
              ('keyframe_error_m', 'near_error_m', 'target_shift_m', 'target_shift_m_p90')))
    print(info)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, default=src.ROOT/'v167_clock')
    run(cli.parse_args().out)
