"""Train-fold audit of v116 parameter exchange, actual removals and bounded readout.

No fitting, no development labels, no GPU. Replay every training site once for
each frozen spatial student and share the query across all counterfactuals.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from itertools import combinations
import json
from math import comb
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import exchange_heads_v129 as paired


ref, cpu = paired.ref, paired.cpu
TRAIN = paired.SCENES
STANDARD = Path('experiment_reports/v129_train')
FACTORS = ('gate_routes', 'gate_bias', 'semantic_routes', 'semantic_bias', 'magnitude', 'direction')
ANCHORS = dict(II=0, CI=3, IC=60, CC=63)
CHECKS = ('active', 'certified', 'ambiguous', 'retained_classes', 'linear_disagreements',
          'certified_linear_disagreements')


def ci_upper_record(independent, coupled):
    """Return a new fixed_flux record from two matched II / CC fixed_flux dicts.

    Keep independent semantic parameters and coupled occupancy routes. Center
    each occupancy log-bias at free before taking the elementwise maximum.
    Callers with full archives must verify checkpoint/seed identity upstream.
    This function does not mutate or alias either source dictionary.
    """
    centered = []
    for record in (independent, coupled):
        if not isinstance(record, dict) or not {'occupancy', 'semantic'} <= set(record):
            raise ValueError('Expected two fixed_flux records, each with occupancy and semantic')
        for name in ('occupancy', 'semantic'):
            branch = record[name]
            shapes = dict(routes=(5, 4), bias=(18,), agreement=(5, 2, 4))
            if name == 'semantic':
                shapes['direction'] = (5, 2, 4)
            if not isinstance(branch, dict) or not set(shapes) <= set(branch):
                raise ValueError(f'Incomplete {name} branch')
            for key, shape in shapes.items():
                x = torch.as_tensor(branch[key], dtype=torch.float32, device='cpu')
                if tuple(x.shape) != shape or not torch.isfinite(x).all():
                    raise ValueError(f'Invalid {name}.{key} in fixed_flux')
        bias = torch.as_tensor(record['occupancy']['bias'], dtype=torch.float32, device='cpu')
        centered.append(bias - bias[17])
    upper = torch.maximum(*centered)
    if not torch.isfinite(upper.exp()).all():
        raise ValueError('Combined occupancy bias does not yield finite scores')
    occupancy = deepcopy(coupled['occupancy'])
    occupancy['bias'] = upper.tolist()
    return dict(semantic=deepcopy(independent['semantic']), occupancy=occupancy)


@dataclass(frozen=True)
class Recipe:
    gate_routes: str
    gate_bias: str
    semantic_routes: str
    semantic_bias: str
    magnitude: str
    direction: str
    gate_history: str = 'both'
    semantic_history: str = 'both'
    correction: str = 'both'

    def gate(self):
        return self.gate_routes, self.gate_bias, self.gate_history

    def semantic(self):
        return (self.semantic_routes, self.magnitude, self.direction,
                self.semantic_history, self.correction)


def factorial_recipe(bits):
    if bits not in range(64):
        raise ValueError('Expected a six-bit selection')
    return Recipe(*(branch + ('C' if bits & (1 << bit) else 'I')
                    for bit, branch in enumerate('GGSSSS')))


def switches(original):
    """Removing an input history also disables its change correction."""
    g, s = original.gate_routes, original.semantic_routes
    lin = replace(original, magnitude='zero', direction='zero')
    yield 'no_gate_bias', replace(original, gate_bias='one')
    yield 'no_semantic_bias', replace(original, semantic_bias='one')
    yield 'no_bias', replace(original, gate_bias='one', semantic_bias='one')
    yield 'no_magnitude', replace(original, magnitude='zero')
    yield 'no_direction', replace(original, direction='zero')
    yield 'no_local_correction', replace(original, correction='world')
    yield 'no_world_correction', replace(original, correction='local')
    yield 'linear', lin
    yield 'no_local_history', replace(original, gate_history='world', semantic_history='world')
    yield 'no_world_history', replace(original, gate_history='local', semantic_history='local')
    yield 'no_gate_history', replace(original, gate_history='none')
    yield 'no_semantic_history', replace(lin, semantic_history='none')
    yield 'no_image_history', replace(lin, gate_history='none', semantic_history='none')
    yield 'share_gate', replace(lin, semantic_routes=g)
    yield 'share_semantic', replace(lin, gate_routes=s)
    yield 'share_gate_now', replace(lin, semantic_routes=g, gate_history='none', semantic_history='none')
    yield 'gate_only', replace(lin, semantic_routes=g, semantic_bias=original.gate_bias)
    yield 'positive_affine', replace(original, correction='affine')
    yield 'quadratic', replace(original, correction='quadratic')


def all_recipes():
    names = {v: k for k, v in ANCHORS.items()}
    table = {names.get(i, f'factor_{i:02d}'): factorial_recipe(i) for i in range(64)}
    for anchor in ('II', 'CI', 'CC'):
        table.update({f'{anchor}_{key}': recipe for key, recipe in switches(table[anchor])})
    for tag, bias in (('upper', 'high'), ('lower', 'low')):
        for variant in ('CI', 'CI_linear', 'CI_share_gate'):
            table[f'{variant}_{tag}'] = replace(table[variant], gate_bias=bias)
    return table


RECIPES = all_recipes()
NAMES = tuple(RECIPES)
OWNERS = tuple(ANCHORS[name[:2]] if name[2:3] == '_' and name[:2] in ANCHORS else 0 for name in NAMES)


def compile_jobs():
    """Deduplicate shared mixing, bias and gating work for this CPU audit."""
    gates, semantic = {}, {}
    for j, spec in enumerate(RECIPES.values()):
        gates[spec.gate()] = None
        shared = semantic.setdefault(spec.semantic(), {})
        shared.setdefault(spec.semantic_bias, []).append((spec.gate(), j))
    return tuple(gates), semantic


GATES, SEMANTIC = compile_jobs()


def parameters(heads, k):
    routes, bias, magnitude, direction = {}, {}, {}, {}
    for source, semantic in zip('IC', heads):
        for branch, head in [('G', semantic.occupancy), ('S', semantic)]:
            key = branch + source
            routes[key] = head.routes[k].softmax(0)
            bias[key] = head.bias.exp()
        magnitude['S'+source] = semantic.agreement[k].index_select(1, semantic.groups)
        direction['S'+source] = semantic.direction[k].index_select(1, semantic.groups)
    magnitude['zero'] = direction['zero'] = torch.zeros_like(magnitude['SI'])
    bias['one'] = torch.ones_like(bias['GI'])
    a, b = [h.occupancy.bias - h.occupancy.bias[17] for h in heads]
    bias['high'] = torch.maximum(a, b).exp()
    bias['low'] = torch.minimum(a, b).exp()
    return routes, bias, magnitude, direction


def normalize(query):
    # The other two historical samples are used only by contrast, never flux.
    x = query[:, :4].float()
    if x.ndim != 3 or tuple(x.shape[1:]) != (4, 18):
        raise ValueError('Expected four aligned 18-class input votes')
    x = x / x.sum(-1, keepdim=True).clamp_min(1.e-8)
    return tuple(v.contiguous() for v in x.unbind(1))


def mix(votes, w, history):
    a, b, c, d = votes
    world, local = a * w[0], c * w[2]
    if history in ('both', 'world'):
        world = world + b * w[1]
    if history in ('both', 'local'):
        local = local + d * w[3]
    return world, local


def changes(votes):
    def delta(x, y):
        valid = (x.amax(1, keepdim=True) > 0) & (y.amax(1, keepdim=True) > 0)
        return (x-y) * valid
    a, b, c, d = votes
    return delta(a, b), delta(c, d)


def scale(z, mode):
    if mode == 'affine':
        return (1. + z).clamp_min(0.)
    if mode == 'quadratic':
        return 1. + z * (1. + .5*z)
    return z.exp()


def prediction(vote, semantic):
    # Same normalization and tie order as forecast_paths.PathHead on CPU.
    p = vote / vote.sum(1, keepdim=True).clamp_min(1.e-10)
    return (p[:, :17] if semantic else p).argmax(1)


def branch_bounds(delta, magnitude, direction, chord=None):
    """Tangent and chord for exp(|d| * (m + sign(d)*s)), with |d| <= 1.

    Only two 18-element expm1 tables per branch, constant over all sites.
    A missing history sets d to zero and both bounds to one.
    """
    lower = (1. + (magnitude * delta.abs() + direction * delta)).clamp_min(0.)
    pos, neg = chord if chord is not None else ((magnitude+direction).expm1(), (magnitude-direction).expm1())
    upper = 1. + pos * delta.clamp_min(0.) + neg * (-delta).clamp_min(0.)
    return lower, upper


def screen(pair, delta, g, d, bias, chords=(None, None)):
    """Only candidates whose upper bounds meet the best lower bound survive."""
    lo, hi = branch_bounds(delta[0], g[0], d[0], chords[0])
    ll, hh = branch_bounds(delta[1], g[1], d[1], chords[1])
    lower = ((pair[0]*lo + pair[1]*ll)*bias)[:, :17]
    upper = ((pair[0]*hi + pair[1]*hh)*bias)[:, :17]
    best, winner = lower.max(1)
    keep = upper * (1. + 2.e-5) + 1.e-8 >= best[:, None]
    return winner, keep


def prepare_bounded(params, method):
    """Move every branch's positive/negative chord to the per-horizon table."""
    if method not in ('II', 'IC', 'CI', 'CC', 'CI_upper'):
        raise ValueError('Expected a full flux readout')
    route, bias, mag, sign = params
    first, last = 'G'+method[0], 'S'+method[1]
    g, d = mag[last], sign[last]
    chords = tuple(zip((g+d).expm1(), (g-d).expm1()))
    return route[first], bias['high' if method == 'CI_upper' else first], route[last], bias[last], g, d, chords


def bounded_decide(query, table):
    """Gate first. Resolve certified rows by their lower bound; exp only the rest.

    No dense semantic forward is needed. Fall back on all original classes
    on ambiguous rows, preserving the original normalization and tie order.
    """
    gr, gb, sr, sb, g, d, chords = table
    votes = normalize(query)
    u, v = mix(votes, gr, 'both')
    result = prediction((u+v)*gb, False)
    ids = (result != 17).nonzero().flatten()
    if not len(ids):
        return result, 0
    votes = tuple(x.index_select(0, ids) for x in votes)
    pair, delta = mix(votes, sr, 'both'), changes(votes)
    winner, keep = screen(pair, delta, g, d, sb, chords)
    pending = (keep.sum(1) != 1).nonzero().flatten()
    if len(pending):
        def corrected(i):
            x = delta[i].index_select(0, pending)
            return pair[i].index_select(0, pending) * (g[i]*x.abs() + d[i]*x).exp()
        winner[pending] = prediction((corrected(0) + corrected(1))*sb, True)
    result[ids] = winner
    return result, len(pending)


def compact_decide(query, params, method):
    """Executable linear readout, sharing the path mixture when possible."""
    spec = RECIPES[method]
    if spec.magnitude != 'zero' or spec.direction != 'zero':
        raise ValueError('The selected recipe uses nonlinear change terms')
    route, bias = params[:2]
    votes = normalize(query)
    u, v = mix(votes, route[spec.gate_routes], spec.gate_history)
    base = u + v
    geometry = prediction(base*bias[spec.gate_bias], False)
    if (spec.semantic_routes, spec.semantic_history) == (spec.gate_routes, spec.gate_history):
        if spec.semantic_bias == spec.gate_bias:
            return geometry
        semantic = base
    else:
        u, v = mix(votes, route[spec.semantic_routes], spec.semantic_history)
        semantic = u + v
    label = prediction(semantic*bias[spec.semantic_bias], True)
    return label.masked_fill(geometry == 17, 17)


def linear_head(heads, method):
    """Build a plain PathHead('dual') with optional .occupancy for linear variants.

    Existing path_kernel.prepare accepts such a module in mode 0. The shared
    JSON route registry does not define a fixed_dual entry. No registration
    is required when the caller passes this module to prepare directly.
    """
    from tools.eval import forecast_paths as fp
    spec = RECIPES[method]
    if (spec.magnitude != 'zero' or spec.direction != 'zero'
            or spec.gate_history != 'both' or spec.semantic_history != 'both'):
        raise ValueError('This adapter expects two full four-vote linear mixtures')
    sources = dict(GI=heads[0].occupancy, SI=heads[0], GC=heads[1].occupancy, SC=heads[1])
    biases = {name: h.bias.detach() for name, h in sources.items()}
    left, right = [biases[k] - biases[k][17] for k in ('GI', 'GC')]
    biases.update(high=torch.maximum(left, right), low=torch.minimum(left, right))
    def build(route, bias):
        head = fp.PathHead('dual').to(biases[bias].device)
        with torch.no_grad():
            head.routes.copy_(sources[route].routes)
            head.bias.copy_(biases[bias])
        return head.eval()
    semantic = build(spec.semantic_routes, spec.semantic_bias)
    if (spec.gate_routes, spec.gate_bias) != (spec.semantic_routes, spec.semantic_bias):
        semantic.occupancy = build(spec.gate_routes, spec.gate_bias)
    return semantic.eval()


def certify(pair, delta, g, d, bias, active, exact):
    """Count sites with a certified unique semantic winner in the active gate.

    The comparison is widened to make borderline floating-point cases fall
    back to the original readout. Exact winners verify the bound, never
    participate in selecting which rows to keep.
    """
    winner, keep = screen(pair, delta, g, d, bias)
    if not keep.gather(1, exact[:, None]).all():
        raise AssertionError('An exact nonfree winner was pruned')
    count = keep.sum(1)
    done = count == 1
    if not (winner[done] == exact[done]).all():
        raise AssertionError('Certified decisions must reproduce exact labels')
    linear = ((pair[0] + pair[1])*bias)[:, :17].argmax(1)
    return np.array([active.sum().item(), (active & done).sum().item(), (active & ~done).sum().item(),
                     count[active & ~done].sum().item(), (active & (linear != exact)).sum().item(),
                     (active & done & (linear != exact)).sum().item()], np.int64)


def paired_predictions(query, params):
    """Evaluate every recipe on exactly the same inputs, without any label."""
    routes, bias, mag, direction = params
    votes = normalize(query)
    gate, pooled = {}, {}
    for route, b, history in GATES:
        if (route, history) not in pooled:
            u, v = mix(votes, routes[route], history)
            pooled[route, history] = u + v
        gate[route, b, history] = prediction(pooled[route, history]*bias[b], False) != 17
    del pooled
    use = torch.stack(list(gate.values())).any(0).nonzero().flatten()
    decisions = np.full((len(NAMES), len(query)), 17, np.uint8)
    certificates = np.zeros((2, len(CHECKS)), np.int64)
    if not len(use):
        return decisions, certificates
    votes = tuple(v.index_select(0, use) for v in votes)
    masks = {key: val[use] for key, val in gate.items()}
    locations = {key: (use[flag].numpy(), flag.numpy()) for key, flag in masks.items()}
    delta, mixtures, scales = changes(votes), {}, {}
    for shape, destinations in SEMANTIC.items():
        route, m, d, history, mode = shape
        if (route, history) not in mixtures:
            mixtures[route, history] = mix(votes, routes[route], history)
        base = mixtures[route, history]
        if m == d == 'zero':
            modified = base
        else:
            modified = []
            for side, key in enumerate(('world', 'local')):
                value = base[side]
                if history in ('both', key) and (mode not in ('local', 'world') or mode == key):
                    style = mode if mode in ('affine', 'quadratic') else 'exp'
                    tag = (m, d, side, style)
                    if tag not in scales:
                        z = mag[m][side] * delta[side].abs() + direction[d][side] * delta[side]
                        scales[tag] = scale(z, style)
                    value = value * scales[tag]
                modified.append(value)
        mixed = modified[0] + modified[1]
        for sb, actions in destinations.items():
            winner = prediction(mixed*bias[sb], True)
            labels = winner.numpy()
            for gate_key, idx in actions:
                sites, available = locations[gate_key]
                decisions[idx, sites] = labels[available]
                if idx in (ANCHORS['CI'], ANCHORS['CC']):
                    arm = int(idx == ANCHORS['CC'])
                    certificates[arm] = certify(base, delta, mag[m], direction[d], bias[sb],
                                                masks[gate_key], winner)
    return decisions, certificates


def verify_predictions(query, k, heads, decisions):
    for label, i, j in [('II', 0, 0), ('CI', 1, 0), ('IC', 0, 1), ('CC', 1, 1)]:
        opened = heads[i].occupancy(query, k).argmax(1) != 17
        winner = heads[j](query, k)[:, :17].argmax(1)
        expected = torch.where(opened, winner, 17).numpy()
        np.testing.assert_array_equal(decisions[ANCHORS[label]], expected)


def query_batches(model, training, anchors, pack, sites, times, fp, *, with_addresses=False):
    """Yield current + causal historical votes with the training targets kept separate."""
    old = None
    for j, i in enumerate(training):
        s = TRAIN.index(pack['scenes'][i])
        if not j or pack['scenes'][training[j-1]] != TRAIN[s]:
            old, start = None, j
            print('  training scene', TRAIN[s], flush=True)
        frustum = fp.tr.bench.make_frustum_ego(pack['s2e'][i], pack['K'][i], 'cpu')
        now = model(pack['feats'][i], frustum)[0].softmax(-1).half().contiguous()
        obs = old if old is not None else torch.zeros_like(now), now
        delta = pack['prev2cur'][i].numpy() if old is not None else np.eye(4)
        if j - start >= 2:
            delta = fp.ego_motion.extrapolate(pack['prev2cur'][i-1:i+1].numpy(),
                                              np.diff(times[i-2:i+1]), 'acceleration')
        for k in range(5 if j in anchors else 1):
            t = training[j+k]
            if t != i+k or pack['scenes'][t] != TRAIN[s]:
                raise ValueError('Cross-scene temporal query')
            table = fp.indices(delta, k, 200, 200, 'cpu')
            selected, gt = sites[t]
            for offset in range(0, len(selected), 32768):
                ids = torch.from_numpy(selected[offset:offset+32768])
                sample = j-start in (0, 2) and offset == 0
                batch = s, k, fp.query(obs, table, ids), gt[offset:offset+32768], sample
                yield batch + (i, t, ids.numpy()) if with_addresses else batch
        old = now


def collect(heads, batches):
    tables = [parameters(heads, k) for k in range(5)]
    cm = np.zeros((len(NAMES), 6, 5, 18, 18), np.int64)
    flips = np.zeros((len(NAMES), 6, 5), np.int64)
    bounds = np.zeros((2, 6, 5, len(CHECKS)), np.int64)
    for s, k, x, y, sample in batches:
        pred, certificate = paired_predictions(x, tables[k])
        if sample:
            verify_predictions(x, k, heads, pred)
        bounds[:, s, k] += certificate
        labels = 18 * y.astype(np.int64)
        for variant, owner in enumerate(OWNERS):
            codes = labels + pred[variant]
            cm[variant, s, k] += np.bincount(codes, minlength=324).reshape(18, 18)
            flips[variant, s, k] += np.count_nonzero(pred[variant] != pred[owner])
    return dict(cm=cm, flips=flips, bounds=bounds)


def verify_fast(heads, batches, expected, seed):
    """Independent replay of executable shortcuts, without the factorial cache."""
    tables = [parameters(heads, k) for k in range(5)]
    bounded = {name: [prepare_bounded(p, name) for p in tables] for name in ('CI', 'CC')}
    linear = ('CI_linear', 'CC_linear', 'CI_share_gate', 'CC_share_gate',
              'CI_linear_upper', 'CI_share_gate_upper')
    methods = tuple(bounded) + linear
    old = expected['cm'][[NAMES.index(name) for name in methods]]
    cm = np.zeros_like(old)
    work = np.zeros((len(methods), 6, 5), np.int64)
    for s, k, x, y, _ in batches:
        closed = heads[1].occupancy(x, k).argmax(1) == 17
        for j, name in enumerate(methods):
            if name in bounded:
                dense = heads[j](x, k)[:, :17].argmax(1).masked_fill(closed, 17)
                pred, count = bounded_decide(x, bounded[name][k])
                if not torch.equal(pred, dense):
                    raise AssertionError('An executable shortcut changed a bounded winner')
                work[j, s, k] += count
            else:
                pred = compact_decide(x, tables[k], name)
            cm[j, s, k] += cpu.confusion(y, pred.numpy())
    np.testing.assert_array_equal(cm, old)
    np.testing.assert_array_equal(work[:2], expected['bounds'][..., 2])
    rows = []
    for j, name in enumerate(methods):
        for k in range(5):
            total = cm[j, :, k].sum()
            occ = cm[j, :, k, :, :17].sum()
            count = work[j, :, k].sum()
            rows.append(dict(seed=seed, method=name, step=k, sites=total, active=occ,
                             dense_exp_rows=count, bypass_active_pct=100.*(occ-count)/max(1, occ),
                             cm_l1=np.abs(cm[j, :, k]-old[j, :, k]).sum(),
                             different_dense_winners=0 if j < 2 else ''))
    return rows


def validate(result, old):
    cm = result['cm']
    if cm.shape != (len(NAMES), 6, 5, 18, 18) or cm.min() < 0:
        raise AssertionError('Unexpected report shape or negative counts')
    np.testing.assert_array_equal(cm[list(ANCHORS.values())], old)
    if not np.all(cm.sum(-1) == old[0].sum(-1)):
        raise AssertionError('Different site support for a variant')
    active, done, pending, retained, changed, _ = np.moveaxis(result['bounds'], -1, 0)
    np.testing.assert_array_equal(active, old[[1, 3], ..., :17].sum((-1, -2)))
    np.testing.assert_array_equal(active, done + pending)
    if not np.all((retained >= 2*pending) & (retained <= 17*pending) & (active >= changed)):
        raise AssertionError('Impossible survivor counts')


def extract(out, seeds, every, verify_from=None, extra_check=None):
    from tools.eval import forecast_paths as fp
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    pack = fp.tr.bench.input_cache(cpu.RGB, mmap=True)
    train, _ = fp.tr.bench.scene_split(pack['scenes'], 5)
    names, anchors = fp.tr.fc.chronology(pack, train)
    if 'segs' in pack or len(anchors) != 206 or sorted(set(names)) != list(TRAIN):
        raise ValueError('Expected RGB-only training fold 5')
    sites, ident = cpu.choose_sites(pack, train, every)
    prior = json.loads((STANDARD / 'metadata.json').read_text())
    if every == 1 and prior['site_digest'] != ident:
        raise ValueError('Compared sites differ from v129')
    checked = []
    if verify_from:
        verified = json.loads((verify_from/'metadata.json').read_text())
        if verified['site_digest'] != ident or tuple(verified['recipes']) != NAMES:
            raise ValueError('Verification expects the same sites and candidate order')
    times = fp.frame_times(pack)
    out.mkdir(parents=True)
    meta = dict(scenes=TRAIN, every=every, site_digest=ident, device='cpu', threads=1,
                torch=torch.__version__, numpy=np.__version__, controls=ANCHORS, checks=CHECKS,
                recipes={name: asdict(r) for name, r in RECIPES.items()}, records=[])
    with torch.inference_mode():
        for seed in seeds:
            start = time.monotonic()
            ckpt, info, heads, hashes = paired.load_pair(seed, pack, fp)
            source = next(r for r in prior['records'] if r['seed'] == seed)
            if hashes != source['routes'] or info['sha256'] != source['checkpoint']:
                raise ValueError('Readout or checkpoint differs from v129')
            model = fp.tr.bench.RealV7BenchModel(info['model'], pack['depth_w'], pack['depth_b']).eval()
            model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            if model.requires_prior or not model.student:
                raise ValueError('Expected single-frame student')
            print('Training fold, seed', seed, 'recipes', len(NAMES), flush=True)
            batches = query_batches(model, train, set(anchors), pack, sites, times, fp)
            if verify_from:
                saved = next(r for r in verified['records'] if r['seed'] == seed)
                path = verify_from / saved['file']
                if saved['archive'] != paired.digest(path) or saved['routes'] != hashes:
                    raise ValueError('Verification source changed')
                with np.load(path, allow_pickle=False) as full:
                    if extra_check is not None:
                        batches = extra_check(seed, heads, batches, full)
                    checked.extend(verify_fast(heads, batches, full, seed))
                record = dict(seed=seed, source=saved['archive'], file=saved['file'],
                              seconds=time.monotonic()-start)
                print('Verified', seed, round(record['seconds'], 1), flush=True)
                meta['records'].append(record)
                continue
            result = collect(heads, batches)
            if every == 1:
                _, old = paired.verify_archived(STANDARD/source['file'], prior, source)
                validate(result, old)
            file = out / f'counts_{seed}.npz'
            np.savez_compressed(file, **result)
            record = dict(seed=seed, archive=paired.digest(file), file=file.name,
                          checkpoint=info['sha256'], routes=hashes, seconds=time.monotonic()-start)
            meta['records'].append(record)
            (out / (file.stem + '.json')).write_text(json.dumps(record, indent=2)+'\n')
            print('Seed', seed, round(record['seconds'], 1), 'v129 checks', every == 1, flush=True)
    if verify_from:
        ref.save(out/'verification.csv', checked)
        meta.pop('recipes')
        meta['source'] = str(verify_from)
    (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')


def marginal(values, *bits):
    """Average first or second differences over every ordering of the six factors.

    For a pair, move the two factors together as one block. The other four
    factors can precede or follow this block in any order.
    """
    if (values.shape[0] != 64 or len(bits) not in (1, 2) or len(set(bits)) != len(bits)
            or any(bit not in range(6) for bit in bits)):
        raise ValueError('Expected one or two distinct factors and all 64 combinations')
    mask = sum(1 << bit for bit in bits)
    before = np.array([i for i in range(64) if not i & mask])
    n = 6 - len(bits)
    weights = np.array([1. / ((n + 1)*comb(n, bin(int(i)).count('1'))) for i in before])
    if len(bits) == 1:
        changes = values[before | mask] - values[before]
    else:
        changes = (values[before | mask] + values[before]
                   - values[before | (1 << bits[0])] - values[before | (1 << bits[1])])
    return (np.tensordot(weights, changes, axes=(0, 0)), changes.min(0), changes.max(0),
            changes[0], changes[-1])


def attribution(scores):
    """Separate six-factor attribution from the two-group bias swap."""
    effects, interactions, blocks = [], [], []
    for label, values in paired.label_sets(scores[:64]).items():
        total = np.zeros(2)
        for length in (1, 2):
            for bits in combinations(range(6), length):
                mean, low, high, first, last = marginal(values, *bits)
                if length == 1:
                    total += mean
                table = effects if length == 1 else interactions
                for t, task in enumerate(paired.TASKS):
                    table.append(dict(label=label, task=task,
                                      factor='+'.join(FACTORS[i] for i in bits),
                                      effect=mean[t], minimum=low[t], maximum=high[t],
                                      with_rest_I=first[t], with_rest_C=last[t]))
        np.testing.assert_allclose(total, values[63]-values[0], atol=1.e-10, rtol=0.)
        for family, bits in (('bias', 10), ('routes', 5), ('change', 48),
                             ('geometry', 3), ('semantic', 60)):
            old, only, other, new = values[[0, bits, 63 ^ bits, 63]]
            for t, task in enumerate(paired.TASKS):
                blocks.append(dict(label=label, task=task, family=family, II=old[t],
                                   only=only[t], complement=other[t], CC=new[t],
                                   first=only[t]-old[t], last=new[t]-other[t],
                                   effect=.5*(only[t]-old[t]+new[t]-other[t]),
                                   interaction=new[t]-only[t]-other[t]+old[t]))
    return dict(effects=effects, interactions=interactions, blocks=blocks)


def scores_by_recipe(data):
    cm, flips = data['cm'].sum(1), data['flips'].sum(1)
    by_step = ref.iou(cm)
    score = ref.endpoints(by_step)
    metrics = paired.label_sets(score)
    rate = ref.endpoints((100.*flips / np.maximum(1, cm.sum((-1, -2))))[..., None])[..., 0]
    names = ('macro17', 'geometry', 'movable', 'pedestrian', 'car', 'truck', 'ground', 'without_truck')
    rows = dict(summary=[], classes=[], **attribution(score))
    for j, (name, anchor) in enumerate(zip(NAMES, OWNERS)):
        values = {k: metrics[k][j] for k in names}
        deltas = {k: metrics[k][j] - metrics[k][anchor] for k in names}
        rows['summary'].append(dict(
            method=name, reference=NAMES[anchor], **ref.describe(values['macro17'], 'miou_'),
            **ref.describe(deltas['macro17'], 'delta_'), **ref.describe(rate[j], 'flipped_pct_'),
            **{key+'_'+task: values[key][t] for key in names[1:] for t, task in enumerate(paired.TASKS)},
            **{'d_'+key+'_'+task: deltas[key][t] for key in names[1:] for t, task in enumerate(paired.TASKS)},
            **{f'f{k}': by_step[j, k, :17].mean() for k in range(1, 5)}))
        for label, v in metrics.items():
            rows['classes'].append(dict(method=name, reference=NAMES[anchor], label=label,
                                        **ref.describe(v[j], 'iou_'), **ref.describe(v[j]-v[anchor], 'delta_')))
    return rows


def scenes(data):
    full = data['cm'].sum(1)
    for s, scene in enumerate(TRAIN):
        single = data['cm'][:, s]
        for scope, cm in (('only', single), ('delete', full-single)):
            outcome = ref.endpoints(ref.iou(cm))
            score, geom = outcome[..., :17].mean(-1), outcome[..., 17]
            for i, (name, anchor) in enumerate(zip(NAMES, OWNERS)):
                yield dict(scope=scope, scene=scene, method=name, reference=NAMES[anchor],
                           **ref.describe(score[i], 'miou_'), **ref.describe(score[i]-score[anchor], 'delta_'),
                           **ref.describe(geom[i]-geom[anchor], 'd_geometry_'))


def certification(data):
    sizes = data['cm'][0].sum((0, 2, 3))
    for tag, counts in zip(('CI', 'CC'), data['bounds'].sum(1)):
        for label, selected in [('all', slice(None)), ('future', slice(1, 5)), *[
                (str(k), slice(k, k+1)) for k in range(5)]]:
            n = sizes[selected].sum()
            active, done, pending, retain, changed, rescued = counts[selected].sum(0)
            yield dict(method=tag, step=label, sites=n, active=active, certified=done, ambiguous=pending,
                       remaining_classes=retain, linear_flips=changed, certified_linear_flips=rescued,
                       open_pct=100.*active/max(1, n), certified_pct=100.*done/max(1, active),
                       extra_candidates=retain/max(1, pending),
                       avoid_class_exp_pct=100.*(1. - retain/max(1, 17*active)))


def weights(record):
    params = {}
    for mode in paired.HEADS:
        path = paired.SOURCE / mode / f"Real_v109_both_{record['seed']}.json"
        if paired.digest(path) != record['routes'][mode]:
            raise ValueError('Archive readout mismatch')
        params[mode] = json.loads(path.read_text())['routes']['fixed_flux']
    bias, routes = [], []
    for key in ('occupancy', 'semantic'):
        coeffs = np.array([params[mode][key]['bias'] for mode in paired.HEADS])
        center = coeffs[:, 17] if key == 'occupancy' else coeffs[:, :17].mean(1)
        shifts = coeffs - center[:, None]
        for j, label in enumerate(ref.NAMES):
            a, b = shifts[:, j]
            bias.append(dict(branch=key, label=label, I_log=a, C_log=b, multiplier=np.exp(b-a)))
        for mode in paired.HEADS:
            z = np.array(params[mode][key]['routes'])
            x = np.exp(z - z.max(1, keepdims=True))
            for k, row in enumerate(x / x.sum(1, keepdims=True)):
                routes.append(dict(branch=key, source=mode, step=str(k),
                                   world_now=row[0], world_old=row[1], local_now=row[2], local_old=row[3]))
    return dict(bias=bias, routes=routes)


def report_seed(root, record):
    path = root / record['file']
    if paired.digest(path) != record['archive']:
        raise ValueError('Archived counts changed')
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    rows = scores_by_recipe(data)
    rows.update(scenes=list(scenes(data)), bounds=list(certification(data)), **weights(record))
    return rows


def stability(batches):
    """Delete one scene or one class after averaging the paired seed differences."""
    summary = [batch['summary'] for _, batch in batches]
    subsets, labels = [], []
    for _, batch in batches:
        subsets.append({(r['scope'], r['scene'], r['method']): r for r in batch['scenes']})
        labels.append({(r['label'], r['method']): r for r in batch['classes']})
    for i, name in enumerate(NAMES):
        row = dict(method=name, reference=NAMES[OWNERS[i]])
        for task in paired.TASKS:
            key = 'delta_' + task
            diffs = np.asarray([results[i][key] for results in summary])
            only, removed = [np.mean([[lookup[scope, scene, name][key] for scene in TRAIN]
                                      for lookup in subsets], 0) for scope in ('only', 'delete')]
            terms = np.mean([[lookup[label, name][key] for label in ref.NAMES] for lookup in labels], 0)
            without = (terms.sum() - terms)/16.
            np.testing.assert_allclose(diffs.mean(), terms.mean(), rtol=0., atol=1.e-10)
            for prefix, value in dict(delta=diffs.mean(), weak_seed=diffs.min(),
                                      min_drop_scene=removed.min(), min_drop_class=without.min(),
                                      positive_scenes=np.count_nonzero(only > 1.e-12)).items():
                row[prefix+'_'+task] = value
        yield row


def summarize(out, root):
    meta = json.loads((root/'metadata.json').read_text())
    if (tuple(meta['scenes']) != TRAIN or tuple(meta['recipes']) != NAMES
            or meta['recipes'] != {name: asdict(r) for name, r in RECIPES.items()}):
        raise ValueError('Different factor order or changed recipe definitions')
    batches = [(r['seed'], report_seed(root, r)) for r in meta['records']]
    if out != root:
        out.mkdir(exist_ok=False, parents=True)
    ref.save(out / 'stability.csv', list(stability(batches)))
    for name in batches[0][1]:
        tables = [batch[name] for _, batch in batches]
        if len(set(map(len, tables))) != 1:
            raise ValueError('Missing seed results')
        rows = [dict(seed=seed, **r) for seed, batch in batches for r in batch[name]]
        if len(tables) > 1:
            for group in zip(*tables):
                row = dict(seed='mean')
                for key, x in group[0].items():
                    if isinstance(x, str):
                        if any(r[key] != x for r in group):
                            raise ValueError('Seed output rows do not align')
                        row[key] = x
                    else:
                        row[key] = np.mean([r[key] for r in group])
                rows.append(row)
        ref.save(out / f'{name}.csv', rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--seeds', nargs='+', type=int, default=(0, 1))
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--extract-only', action='store_true')
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--report-from', type=Path)
    mode.add_argument('--verify-from', type=Path)
    args = ap.parse_args()
    if args.every < 1 or len(set(args.seeds)) != len(args.seeds):
        ap.error('Need distinct seeds and --every >= 1')
    if args.report_from is None:
        extract(args.out, args.seeds, args.every, args.verify_from)
    if not (args.extract_only or args.verify_from):
        summarize(args.out, args.report_from or args.out)
