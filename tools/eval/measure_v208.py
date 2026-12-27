"""Attach ground truth only after the frozen teacher and student interventions."""
import torch
from tools.eval import capture_v184 as labels, transfer_v208 as transfer

DYNAMIC = (2, 3, 4, 5, 6, 7, 9, 10)


def classes(truth, pure=None):
    groups = dict(all=torch.ones_like(truth, dtype=torch.bool),
                  dynamic=torch.isin(truth, torch.tensor(DYNAMIC)), ped=truth == 7,
                  car=truth == 4, truck=truth == 10, bus=truth == 3)
    if pure is not None:
        groups.update(single=pure, mixed=~pure)
    return groups


def append(rows, task, mode, groups, **metrics):
    for name, use in groups.items():
        n = int(use.sum())
        if n:
            out = {key: float(v[use].double().sum()) for key, v in metrics.items()}
            rows.append(dict(task=task, mode=mode, group=name, n=n, **out))


def classification(rows, task, arms, site, target, groups):
    j = torch.arange(len(target))
    for name, q in arms.items():
        p = q[site].double()
        correct = p[j, target]
        append(rows, task, name, groups, hit=(p.argmax(1) == target), correct=correct,
               brier=1.-2.*correct+p.square().sum(1), bits=correct.clamp_min(1.e-300).log2())


def rankings(rows, live, table, pixels, gt_depth, groups):
    kept = live[pixels, gt_depth]
    n = live.sum(-1)[pixels]
    for name, scores in table.items():
        true = scores[pixels, gt_depth]
        selected = scores[pixels]
        valid = live[pixels]
        # Expected success under random tie resolution, including uniform scores.
        higher = ((selected > true[:, None]) & valid).sum(1)
        tied = ((selected == true[:, None]) & valid).sum(1).clamp_min(1)
        hit = lambda k: ((k-higher).clamp_min(0).double()/tied).clamp_max(1.)*kept
        append(rows, 'depth', name, groups, hit=hit(1), top3=hit(3), top5=hit(5),
               retained=kept, correct=true, live_count=n,
               brier=(1.-2.*true+scores.square().sum(1)[pixels])*kept)


def occupied(rows, live, table, label, pixel, depth, fields, physical):
    known = label >= 0
    y = (label < 17).double()
    for name, tensor in fields.items():
        g = tensor.sum(-1)
        append(rows, 'occupied', name, dict(all=known, common=known & physical,
               free=known & (y == 0), nonempty=known & (y == 1)), brier=(g-y).square(),
               hit=(g >= .5) == y.bool(), correct=torch.where(y.bool(), g, 1.-g))
    # The best available sensor depth is a candidate-selection problem, not
    # an occupancy probability. Score only known candidates in mixed rays.
    support = torch.zeros_like(live)
    support[pixel, depth] = known
    pos = torch.zeros_like(live)
    pos[pixel, depth] = known & y.bool()
    compete = pos.any(-1) & (support & ~pos).any(-1)
    for name, scores in table.items():
        maximum = scores.masked_fill(~support, -1.).amax(1, keepdim=True)
        top = support & (scores == maximum)
        rate = (top & pos).sum(1).double()/top.sum(1).clamp_min(1)
        append(rows, 'visible_choice', name, dict(all=compete), hit=rate)


def score(arms, live, table, original, row, image, fields, physical):
    _, mass, pixel, depth, xyz = original
    gt, mask = row['gt'][0], row['mask'][0]
    label = labels.query(xyz, gt, mask, torch.ones_like(pixel, dtype=torch.bool), labels.GRID).long()
    surface = labels.p.bench.surface
    truth = labels.truth(image, row)
    hd, hc = truth['hd'].T.long(), truth['hc'].T.long()
    idx = torch.full_like(live, -1, dtype=torch.long)
    idx[pixel, depth] = torch.arange(len(depth))
    quadrant, ray = torch.where(hc >= 0)
    d, c = hd[quadrant, ray], hc[quadrant, ray]
    site = idx[ray, d]
    kept = site >= 0
    pure = hc.max(0).values == hc.masked_fill(hc < 0, 17).min(0).values
    rows = []
    classification(rows, 'first', arms, site[kept], c[kept], classes(c[kept], pure[ray[kept]]))
    occupied_site = ((label >= 0) & (label < 17)).nonzero().flatten()
    classification(rows, 'site', arms, occupied_site, label[occupied_site], classes(label[occupied_site]))
    rankings(rows, live, table, ray, d, classes(c, pure[ray]))
    center = truth['center_c'].long()
    keep = center >= 0
    central = []
    rankings(central, live, table, keep.nonzero().flatten(), truth['center_d'][keep].long(),
             classes(center[keep]))
    rows.extend(dict(r, task='center') for r in central)
    occupied(rows, live, table, label, pixel, depth, fields, physical)
    pairs = surface.hit_pairs(hd, hc)
    p, da, db, a, b = pairs.unbind(1)
    i, j = idx[p, da], idx[p, db]
    ok = (i >= 0) & (j >= 0)
    i, j, a, b = [x[ok] for x in (i, j, a, b)]
    for name, q in arms.items():
        true = q[i, a].double().log2()+q[j, b].double().log2()
        swapped = q[i, b].double().log2()+q[j, a].double().log2()
        odds = true-swapped
        append(rows, 'pairs', name, dict(all=torch.ones_like(i, dtype=torch.bool)),
               hit=(odds > 2.e-6).double()+.5*(odds.abs() <= 2.e-6), bits=true,
               swapped=swapped)
    return rows, dict(first_count=len(site), first_kept=int(kept.sum()), pair_count=len(pairs),
                      pairs_kept=len(i), known_sites=int((label >= 0).sum()), nonempty=len(occupied_site),
                      truth_digest=labels.digest_labels(truth), outside_physical=int((~physical).sum()))
