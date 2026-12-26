"""Train-scene association and transport diagnostics, never forecast metrics.

All modes use matched, visible GT shape at the anchor, not image predictions.
CV uses annotated past centers. Modes ending in '_oracle' also read future
poses and/or centers. They are diagnostics only, never training inputs.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_path_motion as motion

fc = motion.tr.fc
SHAPE = (200, 200, 16)


def local(world, pose):
    return (np.asarray(world) - pose[:3, 3]) @ pose[:3, :3]


def apply(points, transform):
    result = points.copy()
    result[..., :2] = points[..., :2] @ transform[:2, :2].T + transform[:2, 2]
    return result


def coverage(source_ids, queries):
    idx = np.floor((queries - motion.ORIGIN) / motion.STEP).astype(np.int64)
    valid = ((idx >= 0) & (idx < SHAPE)).all(1)
    out = np.zeros(len(queries), dtype=bool)
    flat = np.ravel_multi_index(idx[valid].T, SHAPE)
    out[valid] = np.isin(flat, source_ids, kind='sort')
    return out


def hypotheses(now, past, future, k, ego, real):
    """All centers in the anchor's axes, including the past one."""
    still = np.zeros(2)
    cv = k * (now[:2] - past[:2])
    true = future[:2] - now[:2]
    return dict(hold=(np.eye(3), still), static=(ego, still), cv=(ego, cv),
                ego_oracle=(real, cv), displacement_oracle=(ego, true),
                both_oracle=(real, true))


def train_data():
    source = motion.source
    records = source.build_index()
    pack = dict(scenes=[r['scene'] for r in records], gt_paths=[r['gt_path'] for r in records],
                has_prev=[r['has_prev'] for r in records])
    ids, _ = motion.tr.bench.scene_split(pack['scenes'], 5)
    scenes, anchors = fc.chronology(pack, ids)
    if len(anchors) != 206 or set(scenes) & set(motion.tr.bench.FULL_VAL_MINI):
        raise ValueError('Wrong training split')
    labels, masks = {}, {}
    for i in ids:
        with np.load(pack['gt_paths'][i]) as gt:
            labels[i] = torch.from_numpy(gt['semantics'])
            masks[i] = torch.from_numpy(gt['mask_camera'].astype(bool))
    strata = motion.Strata(pack, ids, labels, masks)
    return records, ids, anchors, strata


def support(records, ids, anchors, strata):
    counts = defaultdict(lambda: np.zeros(7, dtype=np.int64))
    rows = []
    for j in anchors:
        i, prev = ids[j], ids[j-1]
        scene = records[i]['scene']
        ref = strata.pose[i]
        for k in range(1, 5):
            t = ids[j+k]
            ego = np.linalg.matrix_power(fc.planar(records[i]['prev_to_cur']), k)
            real = fc.planar(np.linalg.inv(strata.pose[t]) @ ref)
            for track, (target_ids, world) in strata.tracks(t).items():
                box = strata.box[t][track]
                c, status = box['class_id'], box['status']
                if not status:
                    continue
                a = strata.box[i].get(track)
                p = strata.box[prev].get(track)
                visible = strata.tracks(i).get(track)
                current = visible is not None
                previous = track in strata.tracks(prev)
                pair = current and p is not None
                entered = motion.entered(world, a)
                n = len(target_ids)
                counts[scene, c, status, k] += [
                    n, n*(a is not None), n*current, n*pair, n*(pair and previous),
                    entered.sum(), entered.sum()*pair]
                if not pair:
                    continue
                now, past, future = [local(b['translation'], ref) for b in (a, p, box)]
                goal = local(box['translation'], strata.pose[t])
                gone = motion.vacated(visible[1][~motion.inside(visible[1], box)],
                                       strata.pose[t], strata.labels[t].numpy(), strata.masks[t].numpy())
                pts = np.concatenate([target_ids, gone])
                queries = np.stack(np.unravel_index(pts, SHAPE), 1)
                queries = (queries + .5) * motion.STEP + motion.ORIGIN
                for name, (pose, shift) in hypotheses(now, past, future, k, ego, real).items():
                    reverse = apply(queries, np.linalg.inv(pose))
                    reverse[:, :2] -= shift
                    hit = coverage(visible[0], reverse)
                    expected = apply(now + np.r_[shift, 0.], pose)
                    rows.append(dict(scene=scene, anchor=i, step=k, track=track, category=c,
                                     status=status, method=name, target=n, recovered=int(hit[:n].sum()),
                                     entered=int(entered.sum()), arrived=int(hit[:n][entered].sum()),
                                     vacated=len(gone), ghosts=int(hit[n:].sum()),
                                     xy_error_m=np.linalg.norm(expected[:2]-goal[:2]),
                                     previous_visible=int(previous)))
    gates = [dict(scene=s, category=c, status=b, step=k, target=n, anchor_box=a,
                  anchor_visible=v, past_box_and_anchor_visible=p, both_visible=h,
                  entered=e, entered_paired=u)
             for (s,c,b,k), (n,a,v,p,h,e,u) in sorted(counts.items())]
    return gates, rows


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['category'], row['status'], row['step'], row['method']].append(row)
    for (c, status, step, method), block in sorted(groups.items()):
        errors = np.array([r['xy_error_m'] for r in block])
        result = dict(category=c, status=status, step=step, method=method, boxes=len(block),
                      center_median_m=np.median(errors), center_p90_m=np.percentile(errors, 90))
        for num, den in [('recovered','target'), ('arrived','entered'), ('ghosts','vacated')]:
            n = sum(r[den] for r in block)
            result[den] = n
            result[num+'_pct'] = 100*sum(r[num] for r in block)/n if n else ''
        yield result


def run(out):
    gates, rows = support(*train_data())
    out.mkdir(exist_ok=False, parents=True)
    with gzip.GzipFile(filename=str(out/'tracks.csv.gz'), mode='xb', mtime=0) as buf, \
            io.TextIOWrapper(buf, newline='') as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for name, data in [('coverage', gates), ('transport', list(aggregate(rows)))]:
        with (out/(name+'.csv')).open('x', newline='') as f:
            w = csv.DictWriter(f, list(data[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(data)
    print(len(gates), 'coverage groups,', len(rows), 'instance-hypothesis pairs')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True, type=Path)
    run(ap.parse_args().out)
