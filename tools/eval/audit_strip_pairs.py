"""Change only the ground semantics in pairs of geometrically identical scenes.

Visibility and strip membership are audit attributes, never model inputs.
"""
import argparse
import csv
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import torch


span = SimpleNamespace(**runpy.run_path(str(Path(__file__).with_name('probe_surface_span.py'))))
g, s, sim, plan = span.g, span.s, span.s.sim, span.LINE
CASES = ('median', 'transverse')
MODES = ('directional', 'along', 'square')
FIELDS = ('n', 'both', 'always_road', 'always_walk', 'reverse', 'other',
          'road_before', 'walk_after', 'road_after', 'empty_after',
          'hit_changed', 'patch_changed', 'walk_margin_up')


def observed(ids, case, mode, setting):
    """Remove just synthetic blur, not the sampling limit or the probability floors."""
    if setting == 'normal':
        return span.dataset(ids, case, mode, plan)
    return s.prepare(ids, 'subcell-balanced-lean', 'clean', perturbed=True, dense=True, volume=True,
                     layout=dict(bend=g.bend, median=g.median, transverse=span.transverse)[case],
                     split_override=lambda _, p, q: span.probe.split(p, q, 'directional'),
                     surface_reader=lambda x, side: span.read(x, side, mode, plan),
                     clean_measurement=setting)


def targets(a, b, case, ids):
    """Reconstruct the edited voxels directly, without using the reporting mask."""
    if not (torch.equal(a.col, b.col) and torch.equal(a.target[:, 0], b.target[:, 0])
            and torch.equal(a.features[:, :2], b.features[:, :2])):
        raise ValueError('Geometry changed')
    old, new = a.target[:, 1], b.target[:, 1]
    pos = torch.where(old != new)[0]
    if not ((old[pos] == 11) & (new[pos] == 13) & (a.target[pos, 0] == 2)).all():
        raise ValueError('A non-ground voxel changed')
    selector = (new == 11) | (new == 13)
    flag = g.groups(ids, b, 'median') % 6
    if not torch.equal(torch.where(selector)[0][flag >= 4], pos):
        raise ValueError('Legacy strip membership differs from the actual label changes')
    scene = b.col[pos] // ((s.NX+2)*(s.NY+2))
    return pos, scene*2+(flag[flag >= 4]-4)


@torch.no_grad()
def score(net, a, b, pos, group):
    before, after = net(a, pos), net(b, pos)
    x, y = before.argmax(1), after.argmax(1)
    i, j = x == 11, y == 13
    ids = b.col[pos][:, None]+net.offsets
    changed = (a.features[ids] != b.features[ids]).any(2)
    margin = after[:, 13]-after[:, 11] > before[:, 13]-before[:, 11]+1.e-5
    fields = torch.stack((torch.ones_like(i), i & j, i & (y == 11), (x == 13) & j,
                          (x == 13) & (y == 11), ~(((x == 11) | (x == 13)) & ((y == 11) | (y == 13))),
                          i, j, y == 11, y == 17, changed[:, 4], changed.any(1), margin), 1)
    out = torch.zeros(len(b.counts)*2, len(FIELDS), dtype=torch.long).index_add_(0, group, fields.long())
    return out.view(len(b.counts), 2, -1).numpy()


def run(folder, mode, refs=None):
    data = span.dataset(plan.train, 'train', mode, plan)
    nets = g.road.fit(data)
    del data
    out = {}
    torch.save([net.state_dict() for net in nets], folder/f'nets_{mode}.pt')
    for setting in ('normal', 'semantic', 'depth', 'both', 'remove'):
        if setting == 'remove' and mode == 'directional':
            continue
        def get(case):
            if setting == 'remove':
                return observed(plan.test, case, 'directional', 'normal')
            return observed(plan.test, case, mode, setting)
        a = get('bend')
        for case in CASES:
            b = get(case)
            pos, group = targets(a, b, case, plan.test)
            counts = np.stack([score(net, a, b, pos, group) for net in nets])
            if setting == 'normal' and refs:
                with np.load(refs/f'line_{mode}.npz', allow_pickle=False) as prev:
                    if not np.array_equal(counts[..., [0, 7]], prev[case+'_counts'][:, :, 4:]):
                        raise ValueError('Previous per-scene report disagrees')
            out[case+'_'+setting] = counts
            del b
        del a
        print('Scored', mode, setting, flush=True)
    np.savez_compressed(folder/f'paired_{mode}.npz', **out)



def summarize(folder, output, modes=MODES):
    with output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['mode', 'case', 'setting', 'subset', 'n', *FIELDS[1:],
                    'both_delta', 'low95', 'high95'])
        with np.load(folder/'paired_directional.npz', allow_pickle=False) as baseline:
            for mode in modes:
                with np.load(folder/f'paired_{mode}.npz', allow_pickle=False) as data:
                    for key in data.files:
                        case, setting = key.split('_', 1)
                        src = baseline[case+'_normal'] if setting == 'normal' else data[case+'_normal']
                        dst = data[key]
                        if not np.array_equal(dst[..., 0], dst[..., 1:6].sum(-1)):
                            raise ValueError('Non-exhaustive pair outcomes')
                        for i, subset in enumerate(('visible', 'hidden', 'all')):
                            def select(a):
                                return a[:, :, i] if i < 2 else a.sum(2)
                            a, b = select(src), select(dst)
                            result = g.bench.paired_rate(a[..., :2], b[..., :2])
                            total = b.sum(1)
                            rates = (100*total[:, 1:]/total[:, :1]).mean(0)
                            values = [*rates, result['delta'], *result['interval']]
                            w.writerow([mode, case, setting, subset, total[0, 0],
                                        *[f'{x:.5f}' for x in values]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('--summary', type=Path)
    ap.add_argument('--refs', type=Path, help='Optional previous --line histogram directory')
    ap.add_argument('--mode', choices=MODES)
    args = ap.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.summary:
        summarize(args.folder, args.summary)
    else:
        for name in ([args.mode] if args.mode else MODES):
            run(args.folder, name, args.refs)
