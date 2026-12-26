"""CPU-only matched v116 head exchanges and train-scene cross-fitted gates.

Only the six training scenes supply labels. Base weights and both pairs of
heads have already seen these scenes. Only the added rule is cross-fitted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import calibration_ceiling_v124 as cpu
from tools.eval import replicate_v120 as ref


SCENES = cpu.SCENES
SOURCE = Path('experiment_reports/v116')
HEADS = ('independent', 'coupled')
CROSSES = ('II', 'CI', 'IC', 'CC')
GROUPS = np.asarray((0, 0, 2, 1, 1, 1, 2, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0))
MOBILITY = ('static', 'vehicles', 'vulnerable')
ALPHAS = np.arange(-2, 3) / 2.
LEVELS = np.arange(-8, 9) / 4.
TASKS = ('3d', '4d')
LABELS = (*ref.NAMES, 'geometry')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pair(seed, pack, fp):
    ckpt, info = ref.checkpoint(cpu.ROOT / 'v109_both', seed, cpu.WEIGHTS_ROOT)
    rule = digest(Path(fp.__file__).with_name('forecast_counterfactual.py'))
    expected = {k: v for k, v in info.items() if k != 'routes'}
    heads, hashes = [], {}
    for name in HEADS:
        path = SOURCE / name / (ckpt.stem + '.json')
        desc = json.loads(path.read_text())
        if (any(desc[key] != value for key, value in expected.items())
                or desc['decision'] != name or desc['training_rule_sha256'] != rule
                or set(desc['routes']) != {'fixed_flux'}):
            raise ValueError(f'Unmatched spatial weights, split or decision rule in {path}')
        fp.check_inputs(desc, pack)
        heads.append(fp.PathHead.restore('fixed_flux', desc['routes']['fixed_flux']).eval())
        hashes[name] = digest(path)
    return ckpt, info, heads, hashes


def boundary(g, s):
    """Return deployment inputs from a single dual / flux pair, without GT.

    Use max(nonfree)/free odds, log inverse conditional concentration of
    flux's nonfree scores, and disagreement of the two nonfree winners.
    """
    if (g.ndim != 2 or s.shape != g.shape or g.shape[1] != 18
            or not (np.isfinite(g).all() and np.isfinite(s).all())
            or np.any(g < 0) or np.any(s < 0)):
        raise ValueError('Two aligned finite and nonnegative 18-way arrays required')
    idx = np.arange(len(g))
    gbest, sbest = g[:, :17].argmax(-1), s[:, :17].argmax(-1)
    floor = np.finfo(np.float64).tiny
    def log2(x):
        return np.log2(np.maximum(x.astype(np.float64, copy=False), floor))
    r = log2(g[idx, gbest]) - log2(g[:, 17])
    h = log2(s[:, :17].sum(1, dtype=np.float64)) - log2(s[idx, sbest])
    return sbest, r, h, gbest != sbest


def decide(g, s, coefficients):
    """Deployment reference. Each row gives [b, a, e] for one semantic winner."""
    best, r, h, different = boundary(g, s)
    params = np.asarray(coefficients, dtype=float)
    if params.shape != (17, 3) or not np.isfinite(params).all():
        raise ValueError('Require 17 rows containing b, a, e')
    b, a, e = params[best].T
    return np.where(r - a * h >= b + e * different, best, 17)


def add_profile(hist, y, best, r, h, different):
    # [slope, disagreement, bin, flux winner, GT]; one joint histogram per
    # slope supports all combinations of intercept and disagreement offset.
    classes = 18 * best + y
    group = (len(LEVELS) + 1) * different.astype(np.int64)
    for row, a in zip(hist, ALPHAS):
        cut = np.searchsorted(LEVELS, r - a * h, side='right')
        codes = 17 * 18 * (group + cut) + classes
        row += np.bincount(codes, minlength=row.size).reshape(row.shape)


def paired_decisions(heads, x, k, verify):
    gi, si = heads[0].occupancy(x, k).numpy(), heads[0](x, k).numpy()
    gc, sc = heads[1].occupancy(x, k).numpy(), heads[1](x, k).numpy()
    oi, oc = gi.argmax(1) != 17, gc.argmax(1) != 17
    first = si[:, :17].argmax(1)
    last, r, h, different = boundary(gc, sc)
    pred = [np.where(gate, label, 17) for label in (first, last) for gate in (oi, oc)]
    if verify:
        np.testing.assert_array_equal(pred[0], heads[0].decide(x, k).numpy())
        np.testing.assert_array_equal(pred[3], heads[1].decide(x, k).numpy())
        np.testing.assert_array_equal(pred[3], np.where(r >= 0., last, 17))
    return pred, (oi, oc, first, last), (last, r, h, different)


def collect(model, heads, train, anchors, pack, sites, times, fp):
    """Exactly match v124's causal CPU replay and retain paired transitions."""
    import torch
    joint = np.zeros((6, 5, 2, 2, 17, 17, 18), np.int64)
    hist = np.zeros((6, 5, len(ALPHAS), 2, len(LEVELS) + 1, 17, 18), np.int64)
    frames, keys = [], []
    old = None
    for j, i in enumerate(train):
        scene = SCENES.index(pack['scenes'][i])
        if not j or pack['scenes'][train[j-1]] != SCENES[scene]:
            old, start = None, j
            print('  training frames', SCENES[scene], flush=True)
        points = fp.tr.bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        now = model(pack['feats'][i], points)[0].softmax(-1).half().contiguous()
        obs = old if old is not None else torch.zeros_like(now), now
        delta = pack['prev2cur'][i].numpy() if old is not None else np.eye(4)
        if j - start >= 2:
            delta = fp.ego_motion.extrapolate(pack['prev2cur'][i-1:i+1].numpy(),
                                              np.diff(times[i-2:i+1]), 'acceleration')
        for k in range(5 if j in anchors else 1):
            t = train[j+k]
            if t != i+k or pack['scenes'][t] != SCENES[scene]:
                raise ValueError('Replay crossed a scene or queried an invalid temporal window')
            table = fp.indices(delta, k, 200, 200, 'cpu')
            selected, gt = sites[t]
            counts = np.zeros((4, 18, 18), np.int64)
            cell = joint[scene, k]
            for offset in range(0, len(selected), 32768):
                ids = torch.from_numpy(selected[offset:offset+32768])
                y = gt[offset:offset+32768]
                pred, (oi, oc, li, lc), cues = paired_decisions(
                    heads, fp.query(obs, table, ids), k, j-start in (0, 2) and offset == 0)
                codes = np.ravel_multi_index((oi, oc, li, lc, y), cell.shape)
                cell += np.bincount(codes, minlength=cell.size).reshape(cell.shape)
                for box, label in zip(counts, pred):
                    box += cpu.confusion(y, label)
                add_profile(hist[scene, k], y, *cues)
            np.testing.assert_array_equal(counts.sum(-1), np.tile(np.bincount(gt, minlength=18), (4, 1)))
            keys.append((scene, k, i, t))
            frames.append(counts)
        old = now
    return dict(joint=joint, hist=hist, keys=np.array(keys), frames=np.stack(frames))


def cross_counts(data):
    """Pool the independent frame-level counts, manually checking the joint."""
    keys, frames, joint = data['keys'], data['frames'], data['joint']
    cm = np.zeros((6, 5, 4, 18, 18), np.int64)
    np.add.at(cm, tuple(keys[:, :2].T), frames)
    gate_i, gate_c, label_i, label_c = np.indices((2, 2, 17, 17))
    for ix, (label, gate) in enumerate([(label_i, gate_i), (label_i, gate_c),
                                         (label_c, gate_i), (label_c, gate_c)]):
        compared = apply_hard(joint, np.where(gate, label, 17))
        np.testing.assert_array_equal(compared, cm[:, :, ix])
    np.testing.assert_array_equal(cm[..., 0, :, 17], cm[..., 2, :, 17])
    np.testing.assert_array_equal(cm[..., 1, :, 17], cm[..., 3, :, 17])
    return cm.transpose(2, 0, 1, 3, 4)


def apply_hard(joint, decisions):
    """Apply a rule based only on two gates and two nonfree winners."""
    if decisions.shape != (2, 2, 17, 17) or decisions.min() < 0 or decisions.max() > 17:
        raise ValueError('Bad gate/winner map')
    return np.stack([joint[:, :, decisions == label, :].sum(2) for label in range(18)], -1)


def extract(out, seeds, every):
    import torch
    from tools.eval import forecast_paths as fp

    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    if tuple(GROUPS) != tuple(fp.tr.GROUPS[:17]):
        raise ValueError('Preexisting class partition changed')
    pack = fp.tr.bench.input_cache(cpu.RGB, mmap=True)
    train, _ = fp.tr.bench.scene_split(pack['scenes'], 5)
    names, anchors = fp.tr.fc.chronology(pack, train)
    if 'segs' in pack or len(anchors) != 206 or sorted(set(names)) != list(SCENES):
        raise ValueError('Expected RGB-only training fold 5')
    sites, site_hash = cpu.choose_sites(pack, train, every)
    times = fp.frame_times(pack)
    out.mkdir(parents=True)
    meta = dict(current_frames=len(train), anchors=len(anchors), scenes=SCENES, every=every,
                site_digest=site_hash, device='cpu', threads=torch.get_num_threads(),
                torch=torch.__version__, numpy=np.__version__, groups=GROUPS.tolist(),
                alphas=ALPHAS.tolist(), levels=LEVELS.tolist(), crosses=CROSSES, records=[])
    with torch.inference_mode():
        for seed in seeds:
            start = time.monotonic()
            ckpt, info, heads, hashes = load_pair(seed, pack, fp)
            model = fp.tr.bench.RealV7BenchModel(info['model'], pack['depth_w'], pack['depth_b']).eval()
            model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            if model.requires_prior or not model.student:
                raise ValueError('Expected single-frame RGB student')
            print('Training-only CPU replay, seed', seed, flush=True)
            data = collect(model, heads, train, set(anchors), pack, sites, times, fp)
            raw = cross_counts(data)
            support = raw[0].sum((0, 2, 3)).tolist()
            np.testing.assert_array_equal(data['hist'].sum((3, 4, 5)),
                                          np.repeat(raw[0].sum(-1)[:, :, None, :], len(ALPHAS), axis=2))
            file = out / f'paired_{seed}.npz'
            np.savez_compressed(file, **data)
            rec = dict(seed=seed, file=file.name, archive=digest(file), checkpoint=info['sha256'],
                       routes=hashes, visible=support, seconds=time.monotonic() - start)
            meta['records'].append(rec)
            (out / (file.stem + '.json')).write_text(json.dumps(rec, indent=2) + '\n')
            print('Scores', seed, round(rec['seconds'], 2), ref.miou(raw.sum(1)).round(5), flush=True)
            del data
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


# Prefer the unmodified readout on a tie, then a small modification.
COEFFICIENTS = np.array(sorted(
    [(b, a, e) for b in LEVELS[4:-4] for a in ALPHAS for e in LEVELS[4:-4]],
    key=lambda x: (sum(v*v for v in x), sum(v != 0 for v in x), x)))
GRID_MASK = dict(offset=(COEFFICIENTS[:, 1:] == 0.).all(1),
                 ambiguity=COEFFICIENTS[:, 2] == 0.,
                 disagreement=COEFFICIENTS[:, 1] == 0.,
                 full=np.ones(len(COEFFICIENTS), bool))
PARTITIONS = dict(shared=np.zeros(17, int), group=GROUPS, label=np.arange(17))
# name, class partition, allowed parameters, delete-one minimum, geometry constraint
VARIANTS = (
    ('offset', 'shared', 'offset', False, False),
    ('shape', 'shared', 'full', False, False),
    ('shape_guard', 'shared', 'full', True, False),
    ('shape_safe', 'shared', 'full', True, True),
    ('group_plain', 'group', 'full', False, False),
    ('group_guard', 'group', 'full', True, False),
    ('group_offset', 'group', 'offset', True, True),
    ('group_ambiguity', 'group', 'ambiguity', True, True),
    ('group_disagreement', 'group', 'disagreement', True, True),
    ('group_safe', 'group', 'full', True, True),
    ('label_plain', 'label', 'full', False, False),
)


def paired_controls(joint):
    oi, oc, li, lc = np.indices((2, 2, 17, 17))
    together = (oi & oc).astype(bool)
    disagree = oi != oc
    gates = dict(both_open=together, either_open=(oi | oc).astype(bool),
                 same_label=together | (disagree & (li == lc)),
                 different_label=together | (disagree & (li != lc)))
    return {name: apply_hard(joint, np.where(g, lc, 17)) for name, g in gates.items()}


def candidates(hist):
    """All 405 rules as [scene, step, candidate, GT, predicted class]."""
    if hist.shape[2:] != (len(ALPHAS), 2, len(LEVELS)+1, 17, 18):
        raise ValueError('Bad conditional gate histogram')
    gt = hist[:, :, 0].sum((2, 3, 4))
    total = hist[:, :, :, :, ::-1].cumsum(4)[:, :, :, :, ::-1]
    b, a, e = COEFFICIENTS.T
    ia = np.searchsorted(ALPHAS, a)
    cuts = [np.searchsorted(LEVELS, b + d * e) + 1 for d in (0, 1)]
    # A bin equals the number of thresholds reached, including exact ties.
    occupied = total[:, :, ia, 0, cuts[0]] + total[:, :, ia, 1, cuts[1]]
    empty = gt[:, :, None, None, :] - occupied.sum(-2, keepdims=True)
    if empty.min() < 0:
        raise ValueError('Corrupt or incomplete histogram')
    return np.concatenate((occupied, empty), axis=-2).swapaxes(-1, -2)


def sufficient(panel):
    """All terms needed to optimize semantic and binary IoU independently of GT frames."""
    return (panel.diagonal(axis1=-2, axis2=-1)[..., :17], panel[..., :17].sum(-2),
            panel[..., 17, :17], panel[:, :, :1, :17].sum(-1))


def fit_values(stats, training):
    """Evaluate each candidate on the training set and each delete-one subset.

    No label of the held-out scene is reduced into these arrays. Changing a
    gate only trades one nonfree prediction for free. For class c, only the
    decisions at which the unchanged semantic winner is c affect its IoU.
    """
    if len(training) < 2 or len(set(training)) != len(training):
        raise ValueError('Need distinct training scenes for inner deletion')
    def subsets(values):
        train = values[list(training)]
        merged = train.sum(0, keepdims=True)
        return np.concatenate((merged, merged - train))
    tp, pred, false, gt = (subsets(x) for x in stats)
    score = 100. * tp / np.maximum(1, gt + pred - tp)
    delta = score - score[:, :, :1, :]
    endpoints = np.stack((delta[:, 0], delta[:, 1:].mean(1)), axis=1)

    # The exact integer certificate for the pooled geometry constraint.
    # Sum over the classes assigned to one parameter tuple before testing.
    hits = pred[0] - false[0]
    old_hits = hits[:, :1].sum(-1, keepdims=True)
    old_union = (gt[0] + false[0, :, :1]).sum(-1, keepdims=True)
    certificate = ((hits - hits[:, :1]) * old_union
                   - (false[0] - false[0, :, :1]) * old_hits)
    return endpoints, certificate


def choose_rules(stats, training, variants=VARIANTS):
    """Fit on whole training scenes only. Ties prefer the smaller coefficient norm."""
    changes, certificate = fit_values(stats, training)
    fitted, notes = {}, []
    for method, partition, form, robust, protect in variants:
        mapping = PARTITIONS[partition]
        chosen = np.zeros(17, int)
        for g in np.unique(mapping):
            indices = np.flatnonzero(mapping == g)
            value = changes[..., indices].mean(-1)
            minimum = value.min((0, 1))
            objective = minimum if robust else value[0].mean(0)
            feasible = GRID_MASK[form].copy()
            geom = certificate[..., indices].sum(-1)
            if protect:
                feasible &= (geom >= 0).all(0)
            best = objective[feasible].max()
            idx = np.flatnonzero(feasible & (objective >= best - 1.e-12))[0]
            chosen[indices] = idx
            name = (MOBILITY[g] if partition == 'group' else
                    ref.NAMES[g] if partition == 'label' else 'all')
            b, a, e = COEFFICIENTS[idx]
            notes.append(dict(method=method, group=name, b=b, a=a, e=e,
                              train_3d=value[0, 0, idx], train_4d=value[0, 1, idx],
                              worst_delete=minimum[idx], geometry_ok=int(geom[:, idx].min() >= 0),
                              feasible=int(feasible.sum())))
        if protect and np.any(certificate[:, chosen, np.arange(17)].sum(-1) < 0):
            raise AssertionError('Grouped decisions failed the joint geometry constraint')
        fitted[method] = chosen
    return fitted, notes


def assemble(panel, chosen):
    """Mix only occupied prediction columns, reconstructing free by row conservation."""
    full = panel[:, 0]
    result = np.empty_like(full)
    result[..., :17] = np.stack([panel[:, chosen[c], :, c] for c in range(17)], axis=-1)
    result[..., 17] = full.sum(-1) - result[..., :17].sum(-1)
    if result.min() < 0:
        raise ValueError('Inconsistent rules or assigned sites')
    return result


def crossfit(panel, ids, variants=VARIANTS):
    stats = sufficient(panel)
    decisions = {spec[0]: [] for spec in variants}
    rows = []
    for held in ids:
        train = [s for s in ids if s != held]
        options, notes = choose_rules(stats, train, variants)
        for method, chosen in options.items():
            decisions[method].append(assemble(panel[held], chosen))
        rows.extend(dict(holdout=SCENES[held], **r) for r in notes)
    return {key: np.stack(values) for key, values in decisions.items()}, rows


SETS = dict(macro17=np.arange(17), without_truck=np.delete(np.arange(17), 10),
            movable=ref.MOVABLE, vehicles=np.flatnonzero(GROUPS == 1),
            vulnerable=np.flatnonzero(GROUPS == 2), ground=np.arange(11, 15))


def label_sets(values):
    return {**{label: values[..., c] for c, label in enumerate(LABELS)},
            **{key: values[..., ids].mean(-1) for key, ids in SETS.items()}}


def factorial(cm):
    """Two intervention orders and their average, separately for each outcome."""
    results = ref.endpoints(ref.iou(cm.sum(1)))
    for label, outcome in label_sets(results).items():
        for t, task in enumerate(TASKS):
            ii, ci, ic, cc = outcome[:, t]
            gate = .5 * ((ci - ii) + (cc - ic))
            semantic = .5 * ((ic - ii) + (cc - ci))
            if abs(gate + semantic - (cc - ii)) > 1.e-10:
                raise AssertionError('Head contributions do not add to the measured effect')
            yield dict(label=label, task=task, II=ii, CI=ci, IC=ic, CC=cc,
                       gate_if_I=ci-ii, gate_if_C=cc-ic, semantic_if_I=ic-ii,
                       semantic_if_C=cc-ci, gate=gate, semantic=semantic,
                       interaction=cc-ci-ic+ii, total=cc-ii)


def event_parts(joint, raw):
    """Split exact II-to-CC changes by edit type, preserving the pooled denominator."""
    oi, oc, li, lc = np.indices((2, 2, 17, 17))
    old, new = np.where(oi, li, 17), np.where(oc, lc, 17)
    groups = dict(open_same=(oi < oc) & (li == lc), open_changed=(oi < oc) & (li != lc),
                  close_same=(oi > oc) & (li == lc), close_changed=(oi > oc) & (li != lc),
                  relabel=(oi == 1) & (oc == 1) & (li != lc), unchanged=old == new)
    np.testing.assert_array_equal(sum(groups.values(), np.zeros_like(oi)), np.ones_like(oi))
    merged = joint.sum(0, keepdims=True)
    before, after = [], []
    for mask in groups.values():
        selected = merged * mask[..., None]
        before.append(apply_hard(selected, old)[0])
        after.append(apply_hard(selected, new)[0])
    before, after = np.stack(before), np.stack(after)
    np.testing.assert_array_equal(before.sum(0), raw[0].sum(0))
    np.testing.assert_array_equal(after.sum(0), raw[3].sum(0))
    hits0, union0 = ref.hits_union(before)
    hits1, union1 = ref.hits_union(after)
    dt, df = ref.endpoints(hits1-hits0), ref.endpoints(union1-union0)
    parts = ref.endpoints(ref.contributions(after, before))
    sizes = ref.endpoints(before.sum((-1, -2))[..., None])[..., 0]
    for i, kind in enumerate(groups):
        if kind == 'unchanged':
            continue
        for t, task in enumerate(TASKS):
            for c, label in enumerate(LABELS):
                yield dict(event=kind, task=task, label=label, sites=sizes[i, t],
                           dtp=dt[i, t, c], dfp=df[i, t, c], contribution=parts[i, t, c],
                           macro_part=parts[i, t, c]/17. if c < 17 else 0.)


def transitions(joint, raw):
    """For each directed edit, identify corrected, spoiled and still wrong sites."""
    oi, oc, li, lc = np.indices((2, 2, 17, 17))
    old, new = np.where(oi, li, 17), np.where(oc, lc, 17)
    values = np.zeros((18, 18, 5, 18), np.int64)
    evidence = joint.sum(0).transpose(1, 2, 3, 4, 0, 5).reshape(-1, 5, 18)
    np.add.at(values, (old.ravel(), new.ravel()), evidence)
    np.testing.assert_array_equal(values.sum(1).transpose(1, 2, 0), raw[0].sum(0))
    np.testing.assert_array_equal(values.sum(0).transpose(1, 2, 0), raw[3].sum(0))
    old_cm, new_cm = raw[0].sum(0), raw[3].sum(0)
    weight = ref.iou(old_cm) + ref.iou(new_cm)
    denom = np.maximum(1, ref.hits_union(old_cm)[1] + ref.hits_union(new_cm)[1])
    names = (*ref.NAMES, 'free')
    total = np.zeros(2)
    for i, src in enumerate(names):
        for j, dst in enumerate(names):
            if i == j:
                continue
            matrix = values[i, j]
            n = matrix.sum(-1)
            ruined, fixed = matrix[:, i], matrix[:, j]
            cost = (weight[:, i] * (n-ruined) - 200. * ruined) / denom[:, i] if i < 17 else np.zeros(5)
            gain = (200. * fixed - weight[:, j] * (n-fixed)) / denom[:, j] if j < 17 else np.zeros(5)
            table = ref.endpoints(np.stack((n, ruined, fixed, n-ruined-fixed, matrix[:, 17],
                                            cost, gain, (cost+gain)/17.), -1))
            total += table[:, -1]
            for t, task in enumerate(TASKS):
                yield dict(src=src, dst=dst, task=task, sites=table[t, 0],
                           spoiled=table[t, 1], corrected=table[t, 2], both_wrong=table[t, 3],
                           true_free=table[t, 4], src_part=table[t, 5], dst_part=table[t, 6],
                           macro_part=table[t, 7])
    np.testing.assert_allclose(total, ref.miou(new_cm) - ref.miou(old_cm), rtol=0., atol=1.e-10)


def count_rows(models, scene):
    for name, cm in models.items():
        agg = cm.sum(0)
        hit, union = ref.hits_union(agg)
        gt = agg.sum(-1)
        gt[:, 17] = gt[:, :17].sum(-1)
        support, tp, fp, scores = map(ref.endpoints, (gt, hit, union-gt, ref.iou(agg)))
        for t, task in enumerate(TASKS):
            for c, label in enumerate(LABELS):
                yield dict(scene=scene, method=name, task=task, label=label,
                           gt=support[t, c], tp=tp[t, c], fp=fp[t, c], iou=scores[t, c])


def summaries(models):
    scores = {name: ref.iou(cm.sum(0)) for name, cm in models.items()}
    baseline = {name: ref.endpoints(scores[name])[..., :17].mean(-1) for name in ('II', 'CC')}
    for name, value in scores.items():
        parts = label_sets(ref.endpoints(value))
        outcome = parts['macro17']
        yield dict(method=name, **ref.describe(outcome, 'miou_'),
                   **ref.describe(outcome - baseline['II'], 'vs_II_'),
                   **ref.describe(outcome - baseline['CC'], 'vs_CC_'),
                   **{prefix + '_' + task: parts[prefix][t]
                      for prefix in ('geometry', 'movable', 'car', 'pedestrian', 'truck', 'ground',
                                     'other_flat', 'without_truck') for t, task in enumerate(TASKS)},
                   **{f'f{k}': value[k, :17].mean() for k in range(1, 5)})


def removed_classes(models):
    for method, cm in models.items():
        scores = ref.endpoints(ref.iou(cm.sum(0)))[:, :17]
        for c, label in enumerate(ref.NAMES):
            result = np.delete(scores, c, axis=-1).mean(-1)
            yield dict(method=method, removed=label, **ref.describe(result, 'miou_'))


def scene_parts(models):
    for method, name in (('CC', 'II'), ('CI', 'II'), ('CI', 'CC'), ('group_safe', 'CC')):
        parts = ref.endpoints(ref.contributions(models[method], models[name]))
        for label, values in label_sets(parts).items():
            for s, scene in enumerate(SCENES):
                yield dict(method=method, reference=name, label=label, scene=scene,
                           **ref.describe(values[s], 'part_'))


def verify_archived(path, meta, record):
    if (tuple(meta['scenes']) != SCENES or tuple(meta['crosses']) != CROSSES
            or meta['groups'] != GROUPS.tolist() or meta['alphas'] != ALPHAS.tolist()
            or meta['levels'] != LEVELS.tolist() or record['archive'] != digest(path)):
        raise ValueError('Different training split, malformed data, or grid changed')
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    raw = cross_counts(data)
    if (len(data['keys']) != 242 + 4 * 206 or raw[0].sum((0, 2, 3)).tolist() != record['visible']
            or not np.all(data['keys'][:, 3] == data['keys'][:, 2] + data['keys'][:, 1])):
        raise ValueError('Archived frames do not match the training-fold protocol')
    return data, raw


def expansion_controls(joint):
    """Exploratory after seeing the factorial: preserve I and only fill some free sites."""
    oi, oc, li, lc = np.indices((2, 2, 17, 17))
    rules = dict(union_I=np.where(oi | oc, li, 17),
                 intersection_I=np.where(oi & oc, li, 17),
                 expand_agree=np.where(oi | (oc & (li == lc)), li, 17),
                 expand_new_C=np.where(oi, li, np.where(oc, lc, 17)),
                 keep_new_C=np.where(oc, np.where(oi, li, lc), 17),
                 keep_old_C=np.where(oc, np.where(oi, lc, li), 17))
    return {name: apply_hard(joint, pred) for name, pred in rules.items()}


def block_deletions(data, raw):
    """Delete eight consecutive frames and any clip touching the interval."""
    scene, step, anchor, target = data['keys'].T
    full = raw.sum(1).swapaxes(0, 1)
    for s, name in enumerate(SCENES):
        ids = anchor[(scene == s) & (step == 0)]
        if np.any(np.diff(ids) != 1):
            raise ValueError('Current frames must be consecutive within a scene')
        for first, last in zip(ids[:-7], ids[7:]):
            erase = (scene == s) & (anchor - 2 <= last) & (target >= first)
            kept = full.copy()
            np.subtract.at(kept, step[erase], data['frames'][erase])
            scores = ref.endpoints(ref.iou(kept.swapaxes(0, 1)))
            values = label_sets(scores)
            for a, b in ((3, 0), (1, 3), (1, 0)):
                delta = {label: values[label][a] - values[label][b]
                         for label in ('macro17', 'without_truck', 'truck', 'car', 'pedestrian')}
                yield dict(scene=name, first=str(first), last=str(last), method=CROSSES[a],
                           reference=CROSSES[b], removed=int(erase.sum()),
                           **{label+'_'+task: d[t] for label, d in delta.items()
                              for t, task in enumerate(TASKS)})


def supplemental(data, raw):
    models = dict(zip(CROSSES, raw))
    models.update(expansion_controls(data['joint']))
    rows = dict(expansion=list(summaries(models)), windows=list(block_deletions(data, raw)),
                expansion_without_scene=[], expansion_without_class=list(removed_classes(models)))
    for i, scene in enumerate(SCENES):
        keep = {name: np.delete(cm, i, axis=0) for name, cm in models.items()}
        rows['expansion_without_scene'].extend(dict(removed=scene, **r) for r in summaries(keep))
    return rows


def report_seed(path, meta, record, supplemental_only=False):
    data, raw = verify_archived(path, meta, record)
    extra = supplemental(data, raw)
    if supplemental_only:
        return extra
    panel = candidates(data['hist'])
    np.testing.assert_array_equal(panel[:, :, 0], raw[3])
    fixed = dict(zip(CROSSES, raw))
    fixed.update(paired_controls(data['joint']))
    index = np.flatnonzero(np.all(COEFFICIENTS == (0., -1., 0.), axis=1))[0]
    fixed['sum_mass'] = panel[:, :, index]
    ids = list(range(6))
    learned, folds = crossfit(panel, ids)
    models = {**fixed, **learned}
    _, params = choose_rules(sufficient(panel), ids)
    rows = dict(summary=list(summaries(models)), factorial=list(factorial(raw)),
                choices=folds, all_train=params, events=list(event_parts(data['joint'], raw)),
                edits=list(transitions(data['joint'], raw)), classes=list(count_rows(models, 'all')),
                without_class=list(removed_classes(models)), scene_parts=list(scene_parts(models)),
                scenes=[], without_scene=[], **extra)
    for i, scene in enumerate(SCENES):
        held = {name: cm[i:i+1] for name, cm in models.items()}
        rows['scenes'].extend(dict(scene=scene, **row) for row in summaries(held))
        rows['classes'].extend(count_rows({key: held[key] for key in (*CROSSES, 'group_safe')}, scene))
        # Retrain with four scenes for each remaining holdout: a removed scene
        # cannot influence any coefficient of the reduced evaluation.
        keep = [j for j in ids if j != i]
        trimmed = {key: cm[keep] for key, cm in fixed.items()}
        trimmed.update(crossfit(panel, keep)[0])
        rows['without_scene'].extend(dict(removed=scene, **row) for row in summaries(trimmed))
    print('Seed', record['seed'], 'pooled endpoints', flush=True)
    for row in rows['summary']:
        print(' ', row['method'], round(row['miou_3d'], 5), round(row['miou_4d'], 5), flush=True)
    return rows


def summarize(out, root, supplemental_only=False):
    meta = json.loads((root / 'metadata.json').read_text())
    batches = [(r['seed'], report_seed(root / r['file'], meta, r, supplemental_only)) for r in meta['records']]
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    for name in batches[0][1]:
        tables = [batch[name] for _, batch in batches]
        rows = [dict(seed=seed, **r) for seed, batch in batches for r in batch[name]]
        if name not in ('choices', 'all_train') and len(tables) > 1:
            if len(set(map(len, tables))) != 1:
                raise ValueError('Mismatched seed-specific result lengths')
            for group in zip(*tables):
                rec = dict(seed='mean')
                for key, value in group[0].items():
                    if isinstance(value, str):
                        if any(row[key] != value for row in group):
                            raise ValueError('Mismatched seed-specific result keys')
                        rec[key] = value
                    else:
                        rec[key] = np.mean([row[key] for row in group])
                rows.append(rec)
        ref.save(out / f'{name}.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1])
    parser.add_argument('--every', type=int, default=1)
    parser.add_argument('--report-from', type=Path)
    parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--supplement-only', action='store_true')
    args = parser.parse_args()
    if args.every < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Use one entry per seed and --every >= 1')
    if args.report_from is None:
        extract(args.out, args.seeds, args.every)
    if not args.extract_only:
        summarize(args.out, args.report_from or args.out, args.supplement_only)
