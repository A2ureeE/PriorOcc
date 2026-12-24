"""Audit whether a ground edit is detectable in available coarse semantic observations."""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import torch


cal = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_history_intercept.py'))))
p, m, g, s, cam = cal.p, cal.m, cal.g, cal.s, cal.cam


def pair(seed, layout):
    data = p.sim.scene(seed, layout=layout)
    d, q, offset = s.perturb(data.p[None], data.q[None], seed)
    d = .9*d+.05*d.mean((-2, -1), keepdim=True)+.05/p.sim.D
    q = .95*q+.05/17
    return p.sequence(seed, layout, d, q, p.speed(seed)), offset, s.volume_targets(seed, offset, layout=layout)


def support(seed, edit):
    (d, q), offset, (idx, gt) = pair(seed, g.bend)
    (other, changed), shift, (ids, y) = pair(seed, edit)
    for x, z in ((idx, ids), (d, other), (shift, offset)):
        torch.testing.assert_close(x, z, rtol=0., atol=0.)
    mask = gt != y
    assert (gt[mask] == 11).all() and (y[mask] == 13).all()
    col = ids[mask]//s.NZ
    i, j = col//s.NY, col%s.NY
    x = .4*(i+.5)-28-offset[0]
    distance = .4*(j+.5)-offset[1]
    hidden = g.road.blocked(x, distance, p.sim.objects(seed))
    # Exactly the same query coordinates for both observations. Only 11 and 13
    # change in the camera, so the two-class ground sum and plane are fixed.
    pos = p.viewpoints(m.grid(seed, 1.6)[:, j, i], p.speed(seed))
    ids = cam.cell_indices(pos[..., :2], q.shape[-2:])
    changed_patch = cam.patches((q-changed).abs(), ids)
    detected = changed_patch.reshape(len(i), 3, 18).ne(0).any(-1)
    current = detected[:, 0]
    additional = ~current & detected[:, 1:].any(1)
    silent = ~detected.any(1)
    identical = torch.full_like(hidden, torch.equal(q, changed))
    return torch.stack([hidden, current, additional, silent, identical], 1)


def run(path):
    with path.open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['case', 'seed', 'view', 'total', 'key_patch_changed',
                         'history_only', 'no_patch_changed', 'identical_clip'])
        for case, edit in [('transverse', m.span.transverse), ('median', g.median)]:
            for seed in cal.CONFIRM:
                record = support(seed, edit)
                for hidden, tag in [(False, 'visible'), (True, 'hidden')]:
                    rows = record[record[:, 0] == hidden, 1:]
                    writer.writerow([case, seed, tag, len(rows), *rows.sum(0).tolist()])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    run(args.output)
