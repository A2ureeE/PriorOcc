"""Causal ego forecast baselines. Future timing and poses are for scoring only."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_motion_support as audit

fc = audit.fc
from tools.eval.ego_motion import MODES, predict


def timestamps():
    rows = json.loads((audit.motion.source.DATA_ROOT/'v1.0-mini'/'sample_data.json').read_text())
    return {r['sample_token']:r['timestamp']/1e6 for r in rows
            if r['is_key_frame'] and 'LIDAR_TOP' in r['filename']}


def train_scores():
    records = audit.motion.source.build_index()
    times = timestamps()
    scenes = [r['scene'] for r in records]
    idx, _ = audit.motion.tr.bench.scene_split(scenes, 5)
    anchors = fc.valid_anchors([scenes[i] for i in idx], [times[records[i]['token']] for i in idx])
    if len(anchors) != 206:
        raise ValueError('Unexpected train anchors')
    # Radius 20 m, four cardinal directions. Exact RMS over the whole ring
    # for the planar rotation and translation errors, without instance weighting.
    ring = np.array([[20.,0.,0.],[-20.,0.,0.],[0.,20.,0.],[0.,-20.,0.]])
    for j in anchors:
        ids = idx[j-2:j+5]
        if ids != list(range(ids[0], ids[0]+7)):
            raise ValueError('Missing predecessor')
        deltas = [records[i]['prev_to_cur'] for i in ids[1:]]
        gaps = np.diff([times[records[i]['token']] for i in ids[:3]])
        preds = {m: predict(deltas[:2], gaps, m) for m in MODES}
        real = np.eye(4)
        for k in range(1,5):
            real = deltas[k+1] @ real
            true = fc.planar(real)
            for m, steps in preds.items():
                err = (audit.apply(ring, steps[k]) - audit.apply(ring, true))[:,:2]
                yield dict(scene=scenes[ids[2]], anchor=ids[2], step=k, method=m,
                           prev_dt=gaps[0], dt=gaps[1], ring_rms_m=np.sqrt(np.mean((err**2).sum(1))),
                           center_error_m=np.linalg.norm(steps[k][:2,2]-true[:2,2]))


def run(out):
    rows = list(train_scores())
    with out.open('x', newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    vals = np.array([r['dt'] for r in rows])
    print('LiDAR gaps', np.percentile(vals, [0,10,50,90,100]))
    for m in MODES:
        data = np.array([r['ring_rms_m'] for r in rows if r['method']==m]).reshape(-1,4)
        print(m, 'median, p90, mean', np.round(np.median(data,0),3),
              np.round(np.percentile(data,90,axis=0),3), np.round(data.mean(0),3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    run(ap.parse_args().out)
