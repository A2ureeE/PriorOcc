"""Explain ground and pedestrian changes using the stored per-scene confusion matrices."""
import argparse
import csv
from pathlib import Path

import numpy as np


def errors(h):
    def rate(hit, total):
        return 100*hit/np.maximum(total, 1)
    road, walk, person = [h[..., k, :].sum(-1) for k in (11, 13, 7)]
    return dict(walk_as_road=rate(h[..., 13, 11], walk),
                road_as_walk=rate(h[..., 11, 13], road),
                walk_as_free=rate(h[..., 13, 17], walk),
                road_as_free=rate(h[..., 11, 17], road),
                walk_recall=rate(h[..., 13, 13], walk),
                road_recall=rate(h[..., 11, 11], road),
                pedestrian_as_free=rate(h[..., 7, 17], person),
                pedestrian_as_ground=rate(h[..., 7, 11]+h[..., 7, 13], person),
                pedestrian_recall=rate(h[..., 7, 7], person),
                road_precision=rate(h[..., 11, 11], h[..., :, 11].sum(-1)),
                walk_precision=rate(h[..., 13, 13], h[..., :, 13].sum(-1)))


def summarize(folder, output):
    with output.open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['split', 'case', 'metric', 'before', 'after', 'delta', 'seed0', 'seed1', 'seed2'])
        for split, path in [('first', folder), ('repeat', folder/'second')]:
            with np.load(path/'footprint_base.npz') as a, np.load(path/'footprint_tri.npz') as b:
                for key in ('train', 'test'):
                    assert np.array_equal(a[key], b[key])
                for case in ('bend', 'junction', 'median', 'transverse', 'yaw', 'weak', 'missing'):
                    assert np.array_equal(a[case].sum(-1), b[case].sum(-1))
                    old, new = [errors(row[case].sum(1)) for row in (a, b)]
                    for name, before in old.items():
                        after = new[name]
                        values = [before.mean(), after.mean(), (after-before).mean(), *(after-before)]
                        writer.writerow([split, case, name, *[f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    summarize(args.folder, args.output)
