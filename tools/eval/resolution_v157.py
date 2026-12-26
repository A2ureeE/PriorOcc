"""Additional v152 checks on position, timing tails and repeat identifiability."""
from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import timing_v157 as t, speed_v157 as audit


def crossover(pairs, indices):
    """Compare each physical frame in matched execution positions.

    Position-matched rows necessarily use opposite seeds. The mean over both
    positions equals the same-seed estimate. Position effects are descriptive.
    """
    rows = []
    for i in indices:
        first, second = sorted([pairs[z, i] for z in (0, 1)], key=lambda r: r['original_place'])
        t.check((first['original_place'], second['original_place']) == (0, 1), 'Need mirrored order')
        d0 = first['original']-first['fused']
        d1 = second['original']-second['fused']
        rows.append(dict(index=i, scene=first['scene'], seed_original_first=first['seed'],
                         original_1=first['original'], fused_1=second['fused'],
                         original_2=second['original'], fused_2=first['fused'],
                         mean_saved_ms=.5*(d0+d1), order_half_difference_ms=.5*(d0-d1)))
    return rows


def by_place(rows):
    for s in ('all', *t.SCENES):
        matches = [r for r in rows if s == 'all' or r['scene'] == s]
        for place in (1, 2):
            out = t.paired([r['original_'+str(place)] for r in matches],
                           [r['fused_'+str(place)] for r in matches])
            yield dict(scene=s, place=place, **out,
                       mirrored_wins=sum(r['mean_saved_ms'] > 0 for r in matches),
                       mirrored_mean_saved_ms=np.mean([r['mean_saved_ms'] for r in matches]),
                       order_half_difference_ms=np.mean([r['order_half_difference_ms'] for r in matches]))


def tails(pairs):
    for s in ('all', *t.SCENES):
        for z in ('both', 0, 1):
            hot = [r for r in pairs.values() if r['hot'] and (s == 'all' or r['scene'] == s)
                   and (z == 'both' or r['seed'] == z)]
            saved = np.array([r['original_extra_mib']-r['fused_extra_mib'] for r in hot])
            larger = np.array([r['fused'] > r['original'] for r in hot])
            for method in t.NAMES:
                m = np.array([r[method] for r in hot])
                row = dict(scene=s, seed=z, method=method, n=len(m), max_ms=m.max(),
                           **{'p'+str(k)+'_ms': np.percentile(m, k) for k in (50, 90, 95, 99)},
                           **{'above_'+str(k): int((m > k).sum()) for k in (40, 50, 60, 80, 100)},
                           min_extra_saved_mib=saved.min(), median_extra_saved_mib=np.median(saved),
                           max_extra_saved_mib=saved.max(), count_fused_slower=int(larger.sum()))
                yield row


def car_witness(total, rows):
    """Both possible signs with no invented predictions.

    If each affected sample supports car->free and car->car, a single flipped
    voxel can add or subtract precisely one numerator unit at fixed car union.
    Return the positive magnitude in points. This is not a noise estimate.
    """
    t.check(len(rows) and all(r[4, 4] > 0 and r[4, 17] > 0 for r in rows), 'Unsupported witness')
    union = total[4].sum()+total[:, 4].sum()-total[4, 4]
    return 100.*len(rows)/(17*union)


def identifiability(original, labels):
    """Exhibit indistinguishable repeat summaries with opposite mIoU changes."""
    output = []
    for step in (0, 1):
        anchors = {a: j for j, (_, a, _, k) in enumerate(audit.ORDER) if k == step}
        for seed in t.SEEDS:
            observed = [r for r in labels if r['mode'] == 'repeat' and int(r['seed']) == seed
                        and int(r['changed_visible'])]
            t.check(all(int(r['changed_visible']) == 1 for r in observed), 'Several flips per anchor')
            affected = [original[seed, anchors[int(r['index'])]] for r in observed]
            total = original[seed, list(anchors.values())].sum(0)
            amount = car_witness(total, affected)/(4 if step else 1)
            output.append(dict(seed=seed, endpoint='4d' if step else '3d', assumed_step=step,
                               flips=len(affected), possible_up_pp=amount, possible_down_pp=-amount))
    return output


def run(root, out):
    t.check(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Use CPU only')
    pairs = t.pair_records(t.read(root/'frames.csv'))
    indices = [i for i in t.FRAMES if pairs[0, i]['hot']]
    rows = crossover(pairs, indices)
    by_order = list(by_place(rows))
    tails_summary = list(tails(pairs))
    original = audit.matrix(root/'original'/'counts.csv.gz')
    witnesses = identifiability(original, t.read(root/'labels.csv'))
    out.mkdir(exist_ok=False, parents=True)
    for name, data in [('mirrored', rows), ('by_position', by_order), ('tails', tails_summary),
                       ('repeat_identifiability', witnesses)]:
        t.save(out/(name+'.csv'), data)
    print('Matched', len(indices), 'hot physical inputs at each position.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=t.ROOT)
    parser.add_argument('--out', type=Path, default=t.ROOT.parent/'v157_resolution')
    args = parser.parse_args()
    run(args.root, args.out)
