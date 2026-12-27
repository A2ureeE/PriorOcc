"""Trace the rare FP32/FP64 depth differences to individual winning LiDAR points."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import registration_v197 as reg


def projection(xyz, K):
    z = xyz[:, 2]
    keep = (z >= 1.) & (z < 45.)
    denom = np.where(keep, z, 1.)
    u = (K[0, 0]*xyz[:, 0]/denom+K[0, 2]+.5)*(704/1600)
    v = (K[1, 1]*xyz[:, 1]/denom+K[1, 2]+.5)*(256/900)
    col = np.floor(u/16).astype(int)
    row = np.floor(v/16).astype(int)
    keep &= (col >= 0) & (col < 44) & (row >= 0) & (row < 16)
    cell = np.where(keep, row*44+col, -1)
    order = np.argsort(z, kind='stable')
    order = order[keep[order]]
    occupied, first = np.unique(cell[order], return_index=True)
    winners = np.full(16*44, -1)
    winners[occupied] = order[first]
    depth = np.where(winners >= 0, z[winners], 0.)
    rem = np.minimum(np.abs(u-16*np.rint(u/16)), np.abs(v-16*np.rint(v/16)))
    return winners, cell, depth, rem


def changed(a, b):
    left, i, x, dist = a
    right, j, y, _ = b
    bins_differ = reg.bins(x) != reg.bins(y)
    rows = []
    for k in np.flatnonzero((np.abs(x-y) > .001) | bins_differ):
        p, q = left[k], right[k]
        reg.require(p >= 0 and q >= 0, 'A changed ray crossed empty support')
        if p == q:
            why = 'depth_boundary'
        elif i[p] != j[p] or i[q] != j[q]:
            why = 'image_cell_boundary'
        else:
            why = 'depth_tie'
        rows.append(dict(row=int(k//44), col=int(k % 44), reason=why,
                         point64=int(p), point32=int(q), z64=float(x[k]), z32=float(y[k]),
                         target_changed=int(bins_differ[k]),
                         cell_edge_px=float(min(dist[p], dist[q])),
                         depth_edge_m=float(abs(x[k]-.5*np.rint(2*x[k])))))
    return rows


def audit(root):
    reg.windows.worker_init(0)
    ds, _ = reg.windows.build_datasets(root, 'v1.0-mini', check_files=False)
    raw = reg.Raw(root, ds)
    rows = []
    affine = reg.windows.adapter['_transform']
    for n, t in enumerate(ds.indices):
        token = ds.tokens[n]
        r = raw.frame(token)
        scan = np.fromfile(r['paths'][6], dtype=np.float32).reshape(-1, 5)[:, :3]
        high = reg.transform(r['lidar_s2e'], scan)
        low = affine(ds._lidar_pose[t], np.column_stack((scan, np.ones(len(scan), np.float32))).T)
        exact = ds.frame(token, ds._lidar[t], ds._k[t], ds._s2e[t]).numpy()
        for c, camera in enumerate(reg.CAMERAS):
            a = projection(reg.transform(np.linalg.inv(r['s2e'][c]), high), r['K'][c])
            b = projection(affine(np.linalg.inv(ds._s2e[t, c]), low).T[:, :3], ds._raw_k[t, c])
            reg.require(np.array_equal(exact[c].ravel(), b[2]), 'Mismatch reproducing FP32 winners')
            rows.extend(dict(scene=ds.scenes[n], token=token, camera=camera, **row) for row in changed(a, b))
    return rows


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    reg.require(not args.out.exists(), 'Expected a new trace')
    rows = audit(args.root.resolve())
    print(len(rows), 'differences,', sum(r['target_changed'] for r in rows), 'changed targets')
    with args.out.open('x', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
