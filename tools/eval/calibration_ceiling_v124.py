"""Leave one training scene out for calibration of a frozen fixed_flux head.

No gradients. The dual vacancy decision never changes. Only a positive constant
per occupied class can multiply semantic scores. The spatial and temporal models
have seen all six training scenes. The cross-fit applies to the constants only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import replicate_v120 as benchmark


RUNS = ('v96_both', 'v109_both')
SCENES = tuple(benchmark.TRAIN)
MODES = ('fixed_flux', 'mass', 'matched', 'solo', 'guard')
ALL_MODES = MODES + ('single_best', 'cost', 'cost_half')
GRID = np.exp2(np.arange(-8, 9) / 4.)
NEUTRAL = 8
SEARCH = np.array([NEUTRAL] + [NEUTRAL + sign * d for d in range(1, 5) for sign in (-1, 1)])
WEIGHTS = np.array([.5, .125, .125, .125, .125])
ROOT = Path('experiment_reports')
WEIGHTS_ROOT = Path('work_dirs')
RGB = WEIGHTS_ROOT / 'v86_rgb.pt'


def confusion(y, pred):
    return np.bincount(18 * y.astype(np.int64) + pred, minlength=324).reshape(18, 18)


def choose_sites(pack, ids, every):
    """Uniform Bernoulli sample shared by all models, seeds and uses of a target."""
    expected = [i for i, scene in enumerate(pack['scenes']) if scene in SCENES]
    if list(ids) != expected or len(ids) != 242 or every < 1:
        raise ValueError('Only the six training scenes may be loaded')
    result, digest = {}, hashlib.sha256()
    for i in ids:
        path = Path(pack['gt_paths'][i])
        if path.parent.parent.name != pack['scenes'][i]:
            raise ValueError(f'Invalid training target path at {i}')
        with np.load(path, allow_pickle=False) as p:
            gt = p['semantics'].ravel()
            sites = np.flatnonzero(p['mask_camera'].astype(bool).ravel() & (gt < 18))
        if every > 1:
            accept = np.random.default_rng(124000 + i).integers(0, every, size=len(sites)) == 0
            sites = sites[accept]
        result[i] = sites, gt[sites].astype(np.uint8)
        digest.update(np.asarray([i, len(sites)], np.int64).tobytes())
        digest.update(sites.tobytes())
        digest.update(result[i][1].tobytes())
    return result, digest.hexdigest()


def profiles(y, scores, rivals=None):
    """Hard transitions when *only* class c is multiplied by the given grid value.

    A site where best > 4 * second can never switch under a joint [0.5, 2]
    adjustment, nor under a single [0.25, 4] adjustment. Keep only ambiguous
    rows for later joint rescoring. A tie favors the smaller class index.
    """
    if (scores.shape != (len(y), 17) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(y >= 18) or np.any(y < 0)):
        raise ValueError('Invalid nonfree scores or target')
    row = np.arange(len(y))
    best = scores.argmax(1)
    top = scores[row, best]
    backup = scores.copy()
    backup[row, best] = -1.
    second = backup.argmax(1)
    runner = scores[row, second]
    ambiguous = top <= 4. * runner
    fixed = confusion(y[~ambiguous], best[~ambiguous])
    base = confusion(y, best)
    # Columns 0..3 count TP, rank 2, rank 3 and rank >=4, conditional on a
    # positive GT and an open occupancy gate. The final column counts sites
    # reachable by raising only the true class and lowering its competitors.
    rank = np.zeros((17, 5), dtype=np.int64)
    valid = row[y < 17]
    truth = y[valid].astype(np.int64)
    own = scores[valid, truth]
    better = (scores[valid] > own[:, None]) | (
        (scores[valid] == own[:, None]) & (np.arange(17) < truth[:, None]))
    bins = np.minimum(3, better.sum(1))
    rank[:, :4] = np.bincount(4 * truth + bins, minlength=68).reshape(17, 4)
    can = ((best[valid] == truth) | (4. * own > top[valid]) |
           ((4. * own == top[valid]) & (truth < best[valid])))
    rank[:, 4] = np.bincount(truth[can], minlength=17)

    # Count each class at its first winning multiplier and take a prefix sum.
    # A vector of zero scores always predicts 0, independent of scaling.
    idx, c = np.nonzero((scores > 0) & (scores * 4. >= top[:, None]))
    challenger = np.where(c == best[idx], second[idx], best[idx])
    ratio = scores[idx, challenger].astype(np.float64) / scores[idx, c]
    ratio = np.where(challenger < c, np.nextafter(ratio, np.inf), ratio)
    start = np.searchsorted(GRID, ratio)
    if rivals is not None:
        # When c takes this site it removes exactly one prediction from
        # challenger. Track how many of those predictions were correct.
        key = ((len(GRID) + 1) * c + start) * 17 + challenger
        hist_other = np.bincount(2 * key + (y[idx] != challenger), minlength=rivals.size)
        rivals += hist_other.reshape(rivals.shape)
    code = 2 * ((len(GRID) + 1) * c + start) + (y[idx] != c)
    hist = np.bincount(code, minlength=17 * (len(GRID) + 1) * 2).reshape(17, -1, 2)
    zero = y[top == 0]
    hist[0, 0] += [(zero == 0).sum(), (zero != 0).sum()]
    counts = hist[:, :-1].cumsum(1)
    if (not np.array_equal(counts[:, NEUTRAL, 0], base.diagonal()[:17])
            or not np.array_equal(counts[:, NEUTRAL].sum(-1), base.sum(0)[:17])):
        raise AssertionError('Neutral multiplier must reproduce the actual hard decisions')
    return base, fixed, counts, rank, ambiguous


def per_class_iou(profile, support):
    tp, fp = profile[..., 0], profile[..., 1]
    return tp / np.maximum(1, support[..., None] + fp)


def fit(constants_from, profile, held, every):
    """Fit only on the five complementary scenes, never including the held scene."""
    if constants_from.shape != (6, 5, 18, 18) or profile.shape != (6, 5, 17, len(GRID), 2):
        raise ValueError('Need six paired scenes and five horizons')
    if (held is not None and held not in range(6)) or every < 1:
        raise ValueError('Invalid calibration fold')
    mask = np.arange(6) != (-1 if held is None else held)
    cm, observed = constants_from[mask], profile[mask]
    joint = np.tensordot(WEIGHTS, cm.sum(0), axes=(0, 0))
    prior = 512. / every
    def correction(occupied):
        gt = occupied.sum(1)[:17]
        pred = occupied.sum(0)[:17]
        return np.sqrt((gt + prior) / (pred + prior)).clip(.5, 2.)

    support = cm[..., :17, :].sum(-1)
    pooled = per_class_iou(observed.sum(0), support.sum(0))
    utility = np.einsum('k,kcg->cg', WEIGHTS, pooled)
    single = np.einsum('k,skcg->scg', WEIGHTS, per_class_iou(observed, support))
    improves = (single > single[..., NEUTRAL:NEUTRAL + 1] + 1.e-12).sum(0)
    allowed = (improves > mask.sum() // 2) | (np.arange(len(GRID)) == NEUTRAL)
    guarded = np.where(allowed, utility, -np.inf)
    # Order SEARCH by distance from 1 to avoid moving absent or tied classes.
    arg = SEARCH[utility[:, SEARCH].argmax(1)]
    safe = SEARCH[guarded[:, SEARCH].argmax(1)]
    scales = np.stack([np.ones(17), correction(joint), correction(joint[:17, :17]),
                       GRID[arg], GRID[safe]])
    return scales, arg, improves[np.arange(17), arg]


def displaced(profile, rivals):
    """Exact TP/FP for all 17 labels after one multiplier changes.

    Axes [scene, step, adjusted class, multiplier, scored class, TP/FP].
    """
    prefix = rivals[:, :, :, :-1].cumsum(3)
    baseline = profile[..., NEUTRAL, :]
    result = (baseline[:, :, None, None, :, :] +
              prefix[:, :, :, NEUTRAL:NEUTRAL+1] - prefix)
    for c in range(17):
        result[:, :, c, :, c] = profile[:, :, c]
    if (result.min() < 0 or not np.all(result.sum((-1, -2)) ==
                                      baseline.sum((-1, -2))[:, :, None, None])):
        raise ValueError('Incorrect competing-label accounting')
    return result


def fit_cost(cm, decisions, held):
    """Score each *entire* single-class decision change, including displaced labels."""
    mask = np.arange(6) != (-1 if held is None else held)
    support = cm[mask, :, :17, :].sum((0, 3))
    p = decisions[mask].sum(0)
    score = p[..., 0] / np.maximum(1, support[:, None, None, :] + p[..., 1])
    values = np.einsum('k,kcg->cg', WEIGHTS, score.mean(-1))
    optimum = SEARCH[values[:, SEARCH].argmax(1)]
    gain = values[np.arange(17), optimum] - values[:, NEUTRAL]
    best = int(gain.argmax())
    single = np.ones(17)
    single[best] = GRID[optimum[best]]
    return np.stack((single, GRID[optimum], np.sqrt(GRID[optimum])))


def single_scores(pairs, support):
    """Fixed-17 IoU for hard TP/FP counts with leading [step,...] axes."""
    denom = support.reshape((5,) + (1,) * (pairs.ndim - 3) + (17,)) + pairs[..., 1]
    step = (100. * pairs[..., 0] / np.maximum(1, denom)).mean(-1)
    return np.stack((step[0], step[1:].mean(0)), axis=-1)


def select_one(decisions, support, held):
    """Three single-label choices. Only five non-held scenes are available."""
    fit_ids = [i for i in range(6) if i != held]

    def change(ids):
        value = single_scores(decisions[ids].sum(0), support[ids].sum(0))
        return value - value[:, NEUTRAL:NEUTRAL+1]

    pooled = change(fit_ids)
    minus = np.stack([change([i for i in fit_ids if i != j]) for j in fit_ids])
    each = np.stack([change([j]) for j in fit_ids])
    for mode, objective in (('single_best', pooled.mean(-1)), ('inner_delete', minus.min((0, 3))),
                            ('worst_scene', each.min((0, 3)))):
        values = objective[:, SEARCH]
        label, ix = np.unravel_index(values.argmax(), values.shape)
        g = SEARCH[ix]
        if values[label, ix] <= 1.e-12:
            label, g = 0, NEUTRAL
        yield mode, label, g, pooled[label, g], minus[:, label, g].min(0), each[:, label, g].min(0)


def check_transfer(data, tag):
    """Post-pilot sensitivity analysis from archived counterfactual hard counts."""
    raw = data['cm'][0]
    support = raw[..., :17, :].sum(-1)
    decisions = displaced(data['profile'], data['rivals'])
    selected, summary, combined = [], [], {}
    for held in range(6):
        original = benchmark.miou(raw[held])
        for name, c, g, train, minimum, worst in select_one(decisions, support, held):
            counts = decisions[held, :, c, g]
            if name == 'single_best':
                # The simultaneous rescore loop had no knowledge of this diagnostic.
                direct = data['cm'][ALL_MODES.index(name), held]
                np.testing.assert_array_equal(counts[..., 0], direct.diagonal(axis1=-2, axis2=-1)[:, :17])
                np.testing.assert_array_equal(counts.sum(-1), direct.sum(-2)[:, :17])
            score = single_scores(counts, support[held])
            combined.setdefault(name, []).append(counts)
            selected.append(dict(**tag, method=name, holdout=SCENES[held],
                                 label=benchmark.NAMES[c] if g != NEUTRAL else 'none',
                                 scale=GRID[g], **benchmark.describe(train, 'train_'),
                                 **benchmark.describe(minimum, 'inner_min_'),
                                 **benchmark.describe(worst, 'scene_min_'),
                                 **benchmark.describe(score - original, 'held_')))
    original = benchmark.miou(raw.sum(0))
    for name, values in combined.items():
        score = single_scores(sum(values), support.sum(0))
        summary.append(dict(**tag, method=name, **benchmark.describe(score, 'miou_'),
                            **benchmark.describe(score - original, 'delta_')))
    return selected, summary


def single_grid(data, tag):
    """All in-sample one-constant counterfactuals, with competing labels rescored."""
    support = data['cm'][0, ..., :17, :].sum((0, 3))
    choices = displaced(data['profile'], data['rivals']).sum(0)
    value = single_scores(choices, support)
    source = value[0, NEUTRAL]
    np.testing.assert_allclose(source, benchmark.miou(data['cm'][0].sum(0)), rtol=0, atol=1.e-10)
    selected = data['all_train_scales'][ALL_MODES.index('single_best')]
    for label, name in enumerate(benchmark.NAMES):
        for g in sorted(SEARCH):
            delta = value[label, g] - source
            yield dict(**tag, label=name, multiplier=GRID[g],
                       selected=int(g != NEUTRAL and selected[label] == GRID[g]),
                       **benchmark.describe(delta, 'in_sample_'))


def scene_oracle(profile, support):
    """Best pooled *binary* IoU if every scene can choose its own threshold.

    This uses evaluation labels only as a diagnostic. At ratio r the best
    setting in each scene maximizes TP-r*FP. Update r from the selected
    counts until the attainable pooled ratio no longer changes.
    """
    tp, false = profile[..., 0], profile[..., 1]
    gt = support.sum(0)
    ratio = np.zeros_like(gt, dtype=float)
    for _ in range(2 + profile.shape[0] * profile.shape[-2]):
        which = (tp - ratio[..., None] * false).argmax(-1)[..., None]
        hits = np.take_along_axis(tp, which, axis=-1)[..., 0].sum(0)
        fp = np.take_along_axis(false, which, axis=-1)[..., 0].sum(0)
        update = hits / np.maximum(1, gt + fp)
        if np.max(np.abs(update - ratio)) < 1.e-12:
            return update
        ratio = update
    raise ArithmeticError('Scene oracle did not reach a fixed point')


def ceilings(data):
    """Diagnostic rates by step and label, never used for fitting."""
    raw = data['cm'][0]
    profile = data['profile']
    gt = raw[..., :17, :].sum(-1)
    n = gt.sum(0)
    denom = np.maximum(1, n)
    ranks = data['ranks'].sum(0)
    locked = data['locked'].sum(0)
    protected_fp = locked.sum(-2)[:, :17] - locked.diagonal(axis1=-2, axis2=-1)[:, :17]
    profile_sum = profile.sum(0)
    scores = per_class_iou(profile_sum, n)
    objective = np.einsum('k,kcg->cg', WEIGHTS, scores)
    best = SEARCH[objective[:, SEARCH].argmax(1)]
    independent = data['solo'].sum(0)
    result = dict(
        actual_iou=scores[..., NEUTRAL],
        solo_held=independent[..., 0] / np.maximum(1, n + independent[..., 1]),
        shared_oracle=scores[:, np.arange(17), best],
        step_oracle=scores[..., SEARCH].max(-1),
        scene_oracle=scene_oracle(profile[..., SEARCH, :], gt),
        wide_step_oracle=scores.max(-1),
        vacancy_miss=raw[..., :17, 17].sum(0) / denom,
        top1=ranks[..., 0] / denom,
        top2=ranks[..., :2].sum(-1) / denom,
        top3=ranks[..., :3].sum(-1) / denom,
        reachable=ranks[..., 4] / denom,
        iou_limit=ranks[..., 4] / np.maximum(1, n + protected_fp))
    np.testing.assert_array_equal(ranks[..., :4].sum(-1) + raw[..., :17, 17].sum(0), n)
    if np.any(result['step_oracle'] > result['scene_oracle'] + 1.e-12):
        raise AssertionError('Shared thresholds are feasible for the scene-specific oracle')
    actual = benchmark.iou(data['cm'].sum(1))[..., :17] / 100.
    if np.any(actual > result['iou_limit'][None] + 1.e-12):
        raise AssertionError('A joint bounded multiplier exceeded its reachability limit')
    return {k: 100. * v for k, v in result.items()}


def balance_rates(cm):
    """Compare count mismatch within and across scenes at matched occupied sites.

    Rows are GT and columns are predictions. Both marginals have the same
    total. Summing absolute errors before pooling prevents opposite local
    mistakes from cancelling. Report in percentage points.
    """
    both = cm[..., :17, :17]
    true, pred = both.sum(-1), both.sum(-2)
    mismatch = pred - true
    total = true.sum(-1)
    denom = 2 * np.maximum(1, total.sum(0))
    scene = np.abs(mismatch).sum((0, 2)) / denom
    pooled = np.abs(mismatch.sum(0)).sum(-1) / denom
    macro = (np.abs(mismatch).sum(0) / np.maximum(1, (pred + true).sum(0))).mean(-1)
    equal = (np.abs(mismatch).sum(-1) / (2 * np.maximum(1, total))).mean(0)
    return dict(local_tv=100 * scene, pooled_tv=100 * pooled, cancellation=100 * (scene-pooled),
                macro_error=100 * macro, equal_scene_tv=100 * equal)


def collect(model, head, pack, training, anchors, sites, times, fp):
    """Match the causal feature windows and path queries without loading dev GT."""
    import torch
    raw = np.zeros((6, 5, 18, 18), dtype=np.int64)
    locked = np.zeros_like(raw)
    profile = np.zeros((6, 5, 17, len(GRID), 2), dtype=np.int64)
    rivals = np.zeros((6, 5, 17, len(GRID) + 1, 17, 2), dtype=np.int64)
    ranks = np.zeros((6, 5, 17, 5), dtype=np.int64)
    chunks = [[] for _ in SCENES]
    old = None
    for j, i in enumerate(training):
        s = SCENES.index(pack['scenes'][i])
        if not j or pack['scenes'][training[j-1]] != SCENES[s]:
            old, start = None, j
            print('  training frames', SCENES[s], flush=True)
        points = fp.tr.bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        now = model(pack['feats'][i], points)[0].softmax(-1).half().contiguous()
        obs = old if old is not None else torch.zeros_like(now), now
        delta = pack['prev2cur'][i].numpy() if old is not None else np.eye(4)
        if j - start >= 2:
            delta = fp.ego_motion.extrapolate(pack['prev2cur'][i-1:i+1].numpy(),
                                             np.diff(times[i-2:i+1]), 'acceleration')
        for k in range(5 if j in anchors else 1):
            target = training[j+k]
            if target != i+k or pack['scenes'][target] != SCENES[s]:
                raise ValueError('Evaluation crossed a training scene')
            table = fp.indices(delta, k, 200, 200, 'cpu')
            selected, gt = sites[target]
            for offset in range(0, len(selected), 32768):
                ids = torch.from_numpy(selected[offset:offset+32768])
                labels = gt[offset:offset+32768]
                query = fp.query(obs, table, ids)
                free = (head.occupancy(query, k).argmax(-1) == 17).numpy()
                sem = head(query, k)[:, :17].numpy()
                if j - start in (0, 2) and offset == 0:
                    ref = head.decide(query, k).numpy()
                    np.testing.assert_array_equal(np.where(free, 17, sem.argmax(1)), ref)
                gate = np.bincount(labels[free], minlength=18)
                raw[s, k, :, 17] += gate
                locked[s, k, :, 17] += gate
                y, scores = labels[~free], sem[~free]
                current, fixed, counts, rank, use = profiles(y, scores, rivals[s, k])
                raw[s, k] += current
                locked[s, k] += fixed
                profile[s, k] += counts
                ranks[s, k] += rank
                if use.any():
                    chunks[s].append((k, y[use], scores[use]))
        old = now
    return raw, locked, profile, ranks, chunks, rivals


def crossfit(raw, locked, profile, ranks, chunks, every, rivals=None):
    decisions = displaced(profile, rivals) if rivals is not None else None
    adjusted = np.repeat(locked[None], len(ALL_MODES if rivals is not None else MODES), axis=0)
    scales, solo, votes = [], [], []
    for s, records in enumerate(chunks):
        scale, arg, count = fit(raw, profile, s, every)
        if decisions is not None:
            scale = np.vstack((scale, fit_cost(raw, decisions, s)))
        scales.append(scale)
        votes.append(count)
        solo.append(profile[s, :, np.arange(17), arg].transpose(1, 0, 2))
        for k, y, scores in records:
            for result, multipliers in zip(adjusted, scale):
                result[s, k] += confusion(y, (scores * multipliers).argmax(1))
    np.testing.assert_array_equal(adjusted[0], raw)
    for model in adjusted:
        np.testing.assert_array_equal(model[..., 17], raw[..., 17])
        np.testing.assert_array_equal(model.sum(-1), raw.sum(-1))
    np.testing.assert_array_equal(ranks[..., 0], raw.diagonal(axis1=-2, axis2=-1)[..., :17])
    result = dict(cm=adjusted, locked=locked, profile=profile, ranks=ranks, scales=np.stack(scales),
                  solo=np.stack(solo), votes=np.stack(votes))
    if decisions is not None:
        full_scale = fit(raw, profile, None, every)[0]
        result['all_train_scales'] = np.vstack((full_scale, fit_cost(raw, decisions, None)))
        result['rivals'] = rivals
    return result


def extract(out, runs, seeds, every):
    import torch
    from tools.eval import forecast_paths as fp

    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = fp.tr.bench.input_cache(RGB, mmap=True)
    train, _ = fp.tr.bench.scene_split(pack['scenes'], 5)
    names, anchors = fp.tr.fc.chronology(pack, train)
    if 'segs' in pack or len(anchors) != 206 or sorted(set(names)) != list(SCENES):
        raise ValueError('Need RGB-only training fold 5')
    sites, digest = choose_sites(pack, train, every)
    times = fp.frame_times(pack)
    truth = np.zeros((6, 5, 18), dtype=np.int64)
    for j, i in enumerate(train):
        s = SCENES.index(names[j])
        for k in range(5 if j in anchors else 1):
            truth[s, k] += np.bincount(sites[i+k][1], minlength=18)
    out.mkdir(parents=True)
    meta = dict(scenes=SCENES, current_frames=len(train), anchors=len(anchors), every=every,
                seed_base=124000, selected_counts=truth.sum((0, 2)).tolist(), grid=GRID.tolist(),
                site_digest=digest, modes=ALL_MODES, device='cpu', threads=torch.get_num_threads(),
                torch=torch.__version__, numpy=np.__version__, records=[])
    with torch.inference_mode():
        for seed in seeds:
            for run in runs:
                start = time.monotonic()
                ckpt, info = benchmark.checkpoint(ROOT / run, seed, WEIGHTS_ROOT)
                fp.check_inputs(info, pack)
                model = fp.tr.bench.RealV7BenchModel(info['model'], pack['depth_w'], pack['depth_b']).eval()
                model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
                if model.requires_prior or not model.student:
                    raise ValueError('Require single-frame RGB student')
                head = fp.PathHead.restore('fixed_flux', info['routes']['fixed_flux']).eval()
                print('Running', run, seed, truth.sum((0, 2)), flush=True)
                arrays = collect(model, head, pack, train, set(anchors), sites, times, fp)
                np.testing.assert_array_equal(arrays[0].sum(-1), truth)
                results = crossfit(*arrays[:5], every, rivals=arrays[5])
                del arrays
                file = out / f'{run}_{seed}.npz'
                np.savez_compressed(file, **results)
                source = ROOT / run / (ckpt.stem + '.json')
                rec = dict(run=run, seed=seed, filename=file.name, sha256=info['sha256'],
                           routes=hashlib.sha256(source.read_bytes()).hexdigest(),
                           archive=hashlib.sha256(file.read_bytes()).hexdigest(),
                           seconds=time.monotonic() - start)
                meta['records'].append(rec)
                (out / (file.stem + '.json')).write_text(json.dumps(rec, indent=2) + '\n')
                scores = benchmark.miou(results['cm'].sum(1))
                print('Scores', run, seed, round(rec['seconds'], 2), scores.round(5),
                      'deltas', (scores - scores[0]).round(5), flush=True)
    (out / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


def summarize(out, root):
    """Rebuild human-readable tables from compact hard-count archives."""
    meta = json.loads((root / 'metadata.json').read_text())
    modes = tuple(meta['modes'])
    if (tuple(meta['scenes']) != SCENES or not np.array_equal(meta['grid'], GRID)
            or modes not in (MODES, ALL_MODES)):
        raise ValueError('Incompatible protocol')
    rows = {k: [] for k in ('summary', 'holdouts', 'classes', 'limits', 'multipliers', 'balance')}
    if modes == ALL_MODES:
        rows.update(selection=[], transfer=[], single_grid=[])
    seen, support = set(), None
    for rec in meta['records']:
        key = rec['run'], rec['seed']
        path = root / rec['filename']
        if key in seen or hashlib.sha256(path.read_bytes()).hexdigest() != rec['archive']:
            raise ValueError(f'Changed or duplicate counts for {key}')
        seen.add(key)
        with np.load(path, allow_pickle=False) as z:
            data = {name: z[name] for name in z.files}
        cm = data['cm']
        if support is None:
            support = cm[0].sum(-1)
        np.testing.assert_array_equal(support.sum((0, 2)), meta['selected_counts'])
        for variant in cm:
            np.testing.assert_array_equal(support, variant.sum(-1))
            np.testing.assert_array_equal(cm[0, ..., 17], variant[..., 17])
        tag = dict(run=key[0], seed=key[1])
        if 'rivals' in data:
            selected, transfer = check_transfer(data, tag)
            rows['selection'].extend(selected)
            rows['transfer'].extend(transfer)
            rows['single_grid'].extend(single_grid(data, tag))
        for scene in range(6):
            for j, method in enumerate(modes):
                rows['multipliers'].append(dict(**tag, holdout=SCENES[scene], method=method,
                                                **dict(zip(benchmark.NAMES, data['scales'][scene, j]))))
        if 'all_train_scales' in data:
            for j, method in enumerate(modes):
                rows['multipliers'].append(dict(**tag, holdout='none', method=method,
                                                **dict(zip(benchmark.NAMES, data['all_train_scales'][j]))))
        totals = cm.sum(1)
        step_iou = benchmark.iou(totals)
        metrics = benchmark.endpoints(step_iou)
        means = metrics[..., :17].mean(-1)
        tp = benchmark.endpoints(totals.diagonal(axis1=-2, axis2=-1))
        fp = benchmark.endpoints(totals.sum(-2)) - tp
        gt = benchmark.endpoints(support.sum(0))
        for j, method in enumerate(modes):
            rates = balance_rates(cm[j])
            summary = {key: value for metric, values in rates.items() for key, value in
                       benchmark.describe((values[0], values[1:].mean()), metric + '_').items()}
            rows['balance'].append(dict(**tag, method=method, **summary))
            rows['summary'].append(dict(
                **tag, method=method, **benchmark.describe(means[j], 'miou_'),
                **benchmark.describe(means[j] - means[0], 'delta_'),
                **benchmark.describe(metrics[j, :, :17][:, benchmark.MOVABLE].mean(-1), 'movable_'),
                **benchmark.describe(metrics[j, :, 7], 'pedestrian_'),
                **benchmark.describe(metrics[j, :, 12], 'other_flat_'),
                **benchmark.describe(metrics[j, :, 17], 'geometry_'),
                **{f'f{k}': step_iou[j, k, :17].mean() for k in range(1, 5)}))
            for t, task in enumerate(('3d', '4d')):
                for c, label in enumerate(benchmark.NAMES):
                    rows['classes'].append(dict(
                        **tag, method=method, task=task, label=label, gt=gt[t, c],
                        iou=metrics[j, t, c], delta=metrics[j, t, c]-metrics[0, t, c],
                        tp=tp[j, t, c], delta_tp=tp[j, t, c]-tp[0, t, c],
                        fp=fp[j, t, c], delta_fp=fp[j, t, c]-fp[0, t, c]))
        for s, scene in enumerate(SCENES):
            scene_scores = benchmark.miou(cm[:, s])
            for j, method in enumerate(modes):
                rows['holdouts'].append(dict(
                    **tag, method=method, holdout=scene, **benchmark.describe(scene_scores[j], 'miou_'),
                    **benchmark.describe(scene_scores[j]-scene_scores[0], 'delta_')))
        diag = {k: benchmark.endpoints(v) for k, v in ceilings(data).items()}
        active = (benchmark.endpoints(support) > 0).sum(0)
        for t, task in enumerate(('3d', '4d')):
            for c, label in enumerate((*benchmark.NAMES, 'macro17')):
                rows['limits'].append(dict(
                    **tag, task=task, label=label, gt_scenes=active[t, c] if c < 17 else 6,
                    **{k: v[t, c] if c < 17 else v[t].mean() for k, v in diag.items()}))

    # A mean is taken over completed seed-specific ratios, never over merged seeds.
    for name in ('summary', 'holdouts', 'classes', 'limits', 'balance', 'transfer'):
        if name not in rows:
            continue
        table = rows[name]
        keys = [k for k in ('run', 'method', 'holdout', 'task', 'label') if k in table[0]]
        grouped = {}
        for row in table:
            grouped.setdefault(tuple(row[k] for k in keys), []).append(row)
        for group in grouped.values():
            if len(group) > 1:
                stats = {k: np.mean([r[k] for r in group]) for k in group[0]
                         if k not in keys and k != 'seed'}
                table.append(dict(**{k: group[0][k] for k in keys}, seed='mean', **stats))
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    for name, table in rows.items():
        benchmark.save(out / (name + '.csv'), table)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path)
    cli.add_argument('--runs', nargs='+', default=RUNS)
    cli.add_argument('--seeds', nargs='+', default=(0, 1), type=int)
    cli.add_argument('--every', type=int, default=8, help='Bernoulli inclusion probability 1/N, 1 uses all sites')
    cli.add_argument('--report-from', type=Path, help='Only summarize an existing hard-count directory')
    args = cli.parse_args()
    if len(set(args.runs)) != len(args.runs) or len(set(args.seeds)) != len(args.seeds):
        cli.error('Runs and seeds must be unique')
    if args.report_from:
        summarize(args.out, args.report_from)
    else:
        extract(args.out, args.runs, args.seeds, args.every)
        summarize(args.out, args.out)
