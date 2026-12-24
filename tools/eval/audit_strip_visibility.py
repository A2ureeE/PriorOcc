"""Audit strip labels, visibility, image sampling and semantic dilution independently."""
import argparse
import csv
from pathlib import Path
import random
import runpy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


pairs = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('audit_strip_pairs.py'))))
s, sim, g = pairs.s, pairs.sim, pairs.g
FIELDS = ('n', 'pixel', 'sample', 'changed_cell', 'raw_win', 'blur_win',
          'raw_zero', 'blur_lost', 'raw_fraction', 'blur_fraction', 'vertical_pixels')


def occluded(x, y, seed):
    """Independent double-precision line-segment/AABB intersection."""
    start = np.array([0., 0., 1.6])
    v = np.stack((x, y, np.full_like(x, -1.6)), 1)
    inv = 1/np.where(v == 0, 1e-14, v)
    hidden = np.zeros(len(x), dtype=bool)
    for _, w, h, length, front, centre in sim.objects(seed):
        a = (np.array([centre-w/2, front, 0.])-start)*inv
        b = (np.array([centre+w/2, front+length, h])-start)*inv
        hidden |= np.maximum(np.minimum(a, b).max(1), 0.) < np.minimum(np.maximum(a, b).min(1), 1.)
    return hidden


def audit(seed, case):
    layout = g.median if case == 'median' else pairs.span.transverse
    offset = (.4*torch.rand(2, generator=torch.Generator().manual_seed(843105+seed))-.2).numpy()
    idx, labels = s.volume_targets(seed, offset, layout=layout)
    idx0, old = s.volume_targets(seed, offset, layout=g.bend)
    assert torch.equal(idx, idx0)
    ix, iy, iz = np.unravel_index(idx.numpy(), (s.NX, s.NY, s.NZ))
    x = .4*(ix+.5)-28-offset[0]
    y = .4*(iy+.5)-offset[1]
    # Boolean difference in the two layouts must exactly equal the set
    # obtained by cutting only original drivable voxels at this location.
    if case == 'median':
        strip = np.abs(x-1.6*np.sin(y/9.)) < .8
    else:
        centre = random.Random(seed+9187).uniform(12., 32.)
        strip = np.abs(y-centre-.18*x) < .8
    edit = (old.numpy() == 11) & strip
    np.testing.assert_array_equal(edit, (labels != old).numpy())
    assert (iz[edit] == 2).all() and (labels[edit] == 13).all()
    x, y, ix, iy = x[edit], y[edit], ix[edit], iy[edit]
    hidden = occluded(x, y, seed)
    ref = g.road.blocked(torch.from_numpy(x).float(), torch.from_numpy(y).float(), sim.objects(seed))
    np.testing.assert_array_equal(hidden, ref.numpy())
    # Project the exact voxel centre into the original 704x256 image.
    u = np.floor((530*x/y+352)/16).astype(int)
    v = np.floor((530*1.6/y+82)/16).astype(int)
    assert ((u >= 0) & (u < sim.W) & (v >= 0) & (v < sim.H)).all()
    depth0, before = sim.render(seed, layout=g.bend)
    depth, after = sim.render(seed, layout=layout)
    assert torch.equal(depth0, depth)
    changed = before != after
    assert (before[changed] == 11).all() and (after[changed] == 13).all()
    dep, sem, test = sim.pixel_split(seed)
    assert ((dep.int()+sem+test) == 1).all()
    for sel, expected in ((dep, 20), (sem, 20), (test, 24)):
        assert (torch.bincount(sim.CELL[sel], minlength=sim.H*sim.W) == expected).all()
    def reaches(mask):
        # Did a ray from the edited surface actually land in this footprint?
        xx = ((depth[mask]*sim.X[mask]+28+offset[0])/.4).floor().long()
        yy = ((depth[mask]+offset[1])/.4).floor().long()
        ids = ((xx >= 0) & (xx < s.NX) & (yy >= 0) & (yy < s.NY))
        counts = torch.bincount(xx[ids]*s.NY+yy[ids], minlength=s.NX*s.NY)
        return counts[ix*s.NY+iy].numpy() > 0
    counts = torch.bincount(sim.CELL[changed & sem], minlength=sim.H*sim.W).numpy()
    raw = sim.histogram(sim.CELL[sem], after[sem], sim.C)
    blurred = .5*raw + .5*F.avg_pool2d(raw, 3, 1, 1, count_include_pad=False)
    def split(m):
        road, walk = m[[11, 13]].numpy()[:, v, u]
        return walk > road, walk == 0, walk/20
    win, zero, frac = split(raw)
    soft_win, _, soft_frac = split(blurred)
    # Image height occupied by a 1.6m segment along the centre ray,
    # using its longitudinal depth span at fixed lateral coordinate.
    pixels = 530*1.6*(1/(y-.8)-1/(y+.8))
    fields = np.stack((np.ones_like(hidden), reaches(changed), reaches(changed & sem),
                       counts[v*sim.W+u] > 0, win, soft_win, zero, win & ~soft_win,
                       frac, soft_frac, pixels), 1)
    return np.stack([fields[t].sum(0) for t in (~hidden, hidden)])


def run(out):
    with out.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['case', 'subset', *FIELDS])
        for case in pairs.CASES:
            rows = np.stack([audit(seed, case) for seed in pairs.plan.test]).sum(0)
            for subset, row in zip(('visible', 'hidden'), rows):
                values = row[1:]/row[0]
                w.writerow([case, subset, int(row[0]), *[f'{v:.6f}' for v in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    run(ap.parse_args().output)
