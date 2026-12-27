"""Structural and arithmetic checks on fixed reflect students. Uses only RGB and past poses."""
from argparse import ArgumentParser
from collections import Counter
import gc
from hashlib import sha256
import json
from pathlib import Path
import os
import resource
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.eval import column_v185 as col, train_camera_mini as train, windows_v173 as windows
from tools.eval.audit_windows_v173 import save, file_hash
from tools.eval.v180_margins import anchors
from tools.eval.tables_v173 import check

WEIGHTS = ROOT/'work_dirs/v150_finetune/reflect'
REFERENCE = ROOT/'experiment_reports/v150/reflect'
N_BLOCKS = 256
BLOCK = 64
RAYS = 6*16*44
COLUMNS = 200*200


def source(ds, seed):
    file = WEIGHTS/f'student_{seed}.pt'
    meta = json.loads((REFERENCE/f'Real_v96_both_{seed}.json').read_text())
    check(meta['seed'] == seed and meta['mode'] == 'reflect' and meta['sha256'] == file_hash(file)
          and meta['model'] == 'Real_v96_both' and meta['teacher'] is None and meta['use_history']
          and meta['ego'] == 'acceleration' and sorted(meta['train_scenes']) == sorted(ds.ordered_scenes),
          'Unmatched source')
    state = torch.load(file, weights_only=True, map_location='cpu')
    core = train.ar.core.CameraStudentCore(meta['model'], state)
    core.load_state_dict(state, strict=True)
    core.eval()
    check(core.projector is None and core.spatial.net.split_route == 'both'
          and core.head.mode == 'flux' and core.head.occupancy.mode == 'dual'
          and not core.spatial.requires_prior, 'Expected the original student')
    return core, meta['sha256']


def inputs(ds, i):
    g = ds.geometry(i)
    rgb = windows.window['load_rgb'](g)
    pair = {k: torch.from_numpy(g[k])[None] for k in ('K', 's2e', 'prev2cur', 'gaps', 'image_valid')}
    pair.update(rgb=torch.from_numpy(rgb)[None], token=[ds.tokens[i]])
    x = train.ar.adapter.prepare_inputs(pair, 'cpu')
    check(x.previous is not None and x.gaps.min() > 0, 'Incomplete observations')
    return x, sha256(rgb).hexdigest()


def group(name):
    bits = name.split('.')
    if bits[0] == 'head':
        return 'head.occupancy' if bits[1] == 'occupancy' else 'head.flux'
    return '.'.join(bits[:3] if bits[1] in ('net', 'lifter') else bits[:2])


def profile(core, frame):
    """Invoke the ordinary eval path, crossing only the original projection points."""
    parameters, mac, seen = Counter(), Counter(), {}
    for key, p in core.named_parameters():
        parameters[group(key)] += p.numel()

    def hook(name):
        def cost(layer, args, y):
            mac[group(name)] += y.numel()*layer.weight[0].numel()
            if name in ('encoder.fpn0', 'spatial.depth_conv', 'spatial.net.stem_vg.0'):
                seen[name] = (args[0], y)
            if name in ('spatial.net.k_proj_s', 'spatial.net.k_proj_g'):
                seen[name] = len(y)
        return cost

    def live(q, p, pix, rays, ids, size):
        check(rays == RAYS and size == COLUMNS and 'raw' not in seen, 'Unexpected lift')
        seen['raw'] = q, p, pix, ids
        return q

    def compact(layer, args):
        seen['compact'] = args[1]

    marginal = core.spatial.lifter.forward_marginal
    def record(*args):
        out = marginal(*args)
        seen['marginal'] = out
        return out
    hooks = [m.register_forward_hook(hook(k)) for k, m in core.named_modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    hooks.append(core.spatial.net.register_forward_pre_hook(compact))
    try:
        with patch.object(core.spatial, 'live_transform', live, create=True), patch.object(
                core.spatial.lifter, 'forward_marginal', record):
            y = core._frame(frame, False)[0]
    finally:
        for h in hooks:
            h.remove()
    q, p, _, _ = seen['raw']
    check(seen['spatial.net.k_proj_s'] == seen['spatial.net.k_proj_g'], 'Different active sets')
    # _split_projection slices this 1x1 weight into two functional conv2d calls.
    # They do not visit the Conv2d module and together use its entire weight.
    check('spatial.net.sem_embed' not in mac, 'Double-counted semantic projection')
    mac['spatial.net.sem_embed'] = COLUMNS*core.spatial.net.sem_embed[0].weight.numel()
    mac['spatial.lifter.marginal'] = RAYS*2*(17+88)
    mac['spatial.lifter.conditional'] = len(q)*2*17
    mac['spatial.net.taylor'] = seen['spatial.net.k_proj_s']*16*8*18
    rows = [dict(layer=k, parameters=parameters[k], mac=mac[k]) for k in sorted(parameters.keys() | mac.keys())]
    return y[0].softmax(-1).contiguous(), seen, rows


def spectrum(weight):
    x = torch.linalg.svdvals(weight.double()).square()
    check(x.sum() > 0, 'No usable spectrum')
    return dict(rank=int(torch.linalg.matrix_rank(weight.double())),
                components_99=int((x.cumsum(0) < .99*x.sum()).sum())+1)


def degrees(core, seed):
    net = core.spatial.net
    w = net.sem_embed[0].weight[:, :, 0, 0].double()
    rows, peaks = net.sem_embed[1], net.peak_norm
    raw = torch.cat((w[:, :34]*(rows.weight/(rows.running_var+rows.eps).sqrt())[:, None],
                     w[:, 34:]/(peaks.running_var+peaks.eps).sqrt()[:, None]), 1)
    for offset in (0, 17):
        raw[:, offset:offset+17] -= raw[:, offset:offset+17].mean(1, keepdim=True)
    logits = net.head_sem.weight.double().view(16, 17, -1)
    scores = (logits-logits.mean(1, keepdim=True)).flatten(0, 1)
    items = dict(visual_stem=net.stem_vg[0].weight[:, :64, 0, 0],
                 semantic_fixed_totals=raw, centered_class_head=scores,
                 free_head=net.head_free.weight, taylor_basis=net.vbasis.phi_and_taylor_basis()[1])
    return [dict(seed=seed, operator=k, outputs=m.shape[0], inputs=m.shape[1], **spectrum(m))
            for k, m in items.items()]


def errors(a, b):
    d = a-b
    return float(d.abs().max()), float(d.norm()/a.norm().clamp_min(1.e-8))


def features(core, seen):
    q, p, pix, ids = seen['raw']
    top, fpn = seen['encoder.fpn0']
    features, depth_ctx = seen['spatial.depth_conv']
    check(torch.equal(fpn, features), 'Intervening nonlinearity in FPN path')
    f, d = core.encoder.fpn0, core.spatial.depth_conv
    w, b = col.fold_depth(f, d)
    merged = F.conv2d(top, w, b, f.stride, f.padding, f.dilation)
    err, rel = errors(depth_ctx, merged)
    before, original = seen['spatial.net.stem_vg.0']
    weight = core.spatial.net.stem_vg[0].weight
    check(before.shape == (1, 87, 200, 200) and weight.shape == (32, 87, 1, 1),
          'Expected a linear visual/geometry stem')
    moved = col.collapse_visual(depth_ctx[:, 88:], p, ids, pix, before[:, 64:], weight)
    verr, vrel = errors(original, moved)
    check(max(rel, vrel) < 2.e-5, 'Linear composition mismatch')
    feat = seen['compact'].movedim(1, -1).reshape(-1, 71)
    mass = feat[:, :20:5]
    ground = mass[:, 0]
    upper = mass[:, 1:].sum(1)
    residual = torch.stack([feat[:, 20:37].sum(1)-ground/(1-upper),
                            feat[:, 37:54].sum(1)-upper/(1-ground)])
    return dict(fpn_max=err, fpn_relative_l2=rel, visual_max=verr, visual_relative_l2=vrel,
                recovered_semantic_totals_max=float(residual.abs().max()),
                active_taylor=seen['spatial.net.k_proj_s'], nonempty_pillars=len(ids.unique()),
                saved_visual_atom_updates=len(ids)*32)


def rays(seen):
    dp, _, _, u, v = seen['marginal']
    q, p, pix, _ = seen['raw']
    depth = dp.movedim(1, -1).reshape(-1, 88)
    factor = u.view(6, 88, 16*44, 2).transpose(1, 2).reshape(-1, 88, 2)
    energy = col.interaction_spectrum(factor, v, depth)
    sorted_p = depth.sort(1, descending=True).values
    cdf = sorted_p.cumsum(1)
    effective = (-depth*depth.clamp_min(1.e-30).log()).sum(1).exp()
    mean = q.new_zeros((RAYS, 17)).index_add_(0, pix, p[:, None]*q)
    qbar = col.normalized(mean)[pix]
    info = (q*(q.clamp_min(1.e-30).log2()-qbar.clamp_min(1.e-30).log2())).sum(1)
    joint = dict(rays=RAYS, live_points=len(p), live_rays=len(pix.unique()),
                 retained_pct=100.*float(p.sum())/RAYS,
                 selected_pct=100.*float(depth[depth > 1./88].sum())/RAYS,
                 depth_perplexity=float(effective.mean()),
                 first_factor_energy_pct=100.*float(energy[:, 0].sum()/energy.sum()),
                 retained_class_range_bits=float((p*info).sum()/p.sum()))
    for level in (90, 99):
        bins = (cdf < level/100).sum(1).float()+1
        joint[f'depth_{level}_median'] = float(bins.median())
        joint[f'depth_{level}_p90'] = float(bins.quantile(.9))
    for n in (4, 8, 16):
        joint[f'top{n}_pct'] = 100.*float(cdf[:, n-1].mean())
    return joint


def blocks(index):
    random = np.random.default_rng(np.random.SeedSequence([185, index]))
    ids = random.choice(COLUMNS*16//BLOCK, size=N_BLOCKS, replace=False)
    return (torch.as_tensor(np.sort(ids))[:, None]*BLOCK+torch.arange(BLOCK)).flatten()


def sample_codes(pair, table, ids):
    past, now = pair
    ia, ib = table[ids//16, :2].long().T*16+ids%16
    votes = torch.stack([col.decode(now, ia), col.decode(past, ib),
                         col.decode(now, ids), col.decode(past, ids)], 1)
    return torch.cat((votes, votes[:, :2]), 1)


def changes(actual, pred):
    source = actual != 17
    new = pred != 17
    rare = (actual == 2) | (actual == 6) | (actual == 7) | (actual == 8)
    diff = actual != pred
    return dict(n=len(actual), changed=int(diff.sum()), original_occupied=int(source.sum()),
                union=int((source | new).sum()), lost=int((source & ~new).sum()),
                gained=int((~source & new).sum()), changed_class=int((source & new & diff).sum()),
                original_small4=int(rare.sum()), changed_small4=int((rare & diff).sum()))


def class_probe(head, encoded, table, samples, k, actual):
    ia, ib = table[samples//16, :2].long().T*16+samples%16
    ids = [ia, ib, samples, samples]
    values = [col.intervals(encoded[(j+1)%2], idx) for j, idx in enumerate(ids)]
    lo, hi, free, estimate = [torch.stack(v, 1) for v in zip(*values)]
    labels = col.certify(head, k, lo, hi, free, torch.stack(ids, 1) >= 0)
    known = labels >= 0
    check(torch.equal(labels[known], actual[known]), 'Unsafe class interval')
    approx = head.decide(torch.cat((estimate, estimate[:, :2]), 1), k)
    return dict(**changes(actual, approx), certified=int(known.sum()),
                certified_occupied=int((known & (labels != 17)).sum()),
                whole_pillars=int(known.view(-1, 16).all(1).sum())*16,
                whole_blocks=int(known.view(-1, BLOCK).all(1).sum())*BLOCK)


def readouts(core, pair, x, i, ids):
    fp = train.fp
    motion = fp.ego_motion.extrapolate(x.prev2cur[0], x.gaps[0], 'acceleration')
    samples = blocks(i)
    safe, impacts, fields, reference = [], [], [], []
    for step in range(5):
        table = fp.indices(motion, step, 200, 200, 'cpu')
        votes = fp.query(pair, table, samples)
        actual = core.head.decide(votes, step)
        g = core.head.occupancy
        skip = col.safe_free(col.margin(votes[:, :4], g.bias), g.routes[step])
        check(not ((actual != 17) & skip).any(), 'Bound would suppress a nonempty label')
        safe.append(dict(**ids, step=step, n=len(actual), free=int((actual == 17).sum()),
                         safe=int(skip.sum()), pillar_safe=int(skip.view(-1, 16).all(1).sum())*16,
                         block_safe=int(skip.view(-1, BLOCK).all(1).sum())*BLOCK))
        reference.append((table, actual))
    for mode in col.MODES:
        encoded = tuple(col.encode(p.view(-1, 16, 18), mode) for p in pair)
        err = col.distortion(pair[1].view(-1, 16, 18), encoded[1])
        check(err['marginal_error'] < 5.e-5 and err['bits'] >= -1.e-5,
              'Failed to preserve occupancy or class totals')
        fields.append(dict(**ids, mode=mode, **err))
        for k, (table, actual) in enumerate(reference):
            xhat = sample_codes(encoded, table, samples)
            pred = core.head.decide(xhat, k)
            impacts.append(dict(**ids, step=k, mode=mode, **changes(actual, pred)))
    shortlist = []
    for mode in col.CHOICES:
        encoded = tuple(col.select_classes(p.view(-1, 16, 18), mode) for p in pair)
        for k, (table, actual) in enumerate(reference):
            stats = class_probe(core.head, encoded, table, samples, k, actual)
            shortlist.append(dict(**ids, step=k, mode=mode, **stats))
    return safe, fields, impacts, shortlist


def means(rows, fields):
    return {k: float(np.mean([r[k] for r in rows])) for k in fields}


def summary(rows):
    totals = []
    for name, steps in [('3d', [0]), ('future', range(1, 5)), ('2s', [4])]:
        selected = [r for r in rows['bounds'] if r['step'] in steps]
        safe = {k+'_pct': 100.*sum(r[k] for r in selected)/sum(r['n'] for r in selected)
                for k in ('free', 'safe', 'pillar_safe', 'block_safe')}
        for mode in col.MODES:
            items = [r for r in rows['differences'] if r['mode'] == mode and r['step'] in steps]
            def ratio(k, d):
                return 100.*sum(r[k] for r in items)/max(1, sum(r[d] for r in items))
            field = [r for r in rows['fields'] if r['mode'] == mode]
            totals.append(dict(view=name, mode=mode, **means(field, ['bits', 'tv_pct']),
                               **safe, changed_pct=ratio('changed', 'n'),
                               changed_union_pct=ratio('changed', 'union'),
                               changed_small_pct=ratio('changed_small4', 'original_small4'),
                               original_small4=sum(r['original_small4'] for r in items)))
    return totals


def class_summary(rows):
    out = []
    for name, steps in [('3d', [0]), ('future', range(1, 5)), ('2s', [4])]:
        for mode in col.CHOICES:
            data = [r for r in rows if r['step'] in steps and r['mode'] == mode]
            total = {k: sum(r[k] for r in data) for k in data[0] if k not in
                     ('seed', 'scene', 'token', 'anchor', 'mode', 'step')}
            def pct(field, key='n'):
                return 100.*total[field]/max(1, total[key])
            out.append(dict(view=name, mode=mode, sampled=total['n'], certified_pct=pct('certified'),
                            certified_occupied_pct=pct('certified_occupied', 'original_occupied'),
                            certified_pillar_pct=pct('whole_pillars'), certified_block_pct=pct('whole_blocks'),
                            approx_changed_pct=pct('changed'), approx_union_pct=pct('changed', 'union'),
                            approx_small4_pct=pct('changed_small4', 'original_small4'),
                            original_small4=total['original_small4']))
    return out


@torch.inference_mode()
def run(root, out, smoke=False):
    check((smoke or not out.exists()) and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1',
          'Expected a fresh output and CPU-only environment')
    t0 = perf_counter()
    windows.worker_init(0)
    ds, _ = windows.build_datasets(root, 'v1.0-mini', check_files=False)
    chosen = anchors(ds)
    rows = {k: [] for k in ('layers', 'spectra', 'frames', 'bounds', 'fields', 'differences', 'shortlist')}
    files = [Path(__file__), Path(col.__file__), Path(windows.__file__), Path(train.ar.adapter.__file__),
             Path(train.ar.core.__file__), Path(train.b.__file__), Path(train.b.pv6.__file__),
             Path(train.b.pv7.__file__), Path(train.fp.__file__), Path(windows.window['__file__'])]
    identity = dict(students={}, rgb={}, train=ds.identity, torch=str(torch.__version__),
                    code={p.name: file_hash(p) for p in files})
    for seed in ((0,) if smoke else (0, 1)):
        core, identity['students'][seed] = source(ds, seed)
        rows['spectra'].extend(degrees(core, seed))
        for i in (chosen[:1] if smoke else chosen):
            x, h = inputs(ds, i)
            check(identity['rgb'].setdefault(ds.tokens[i], h) == h, 'Unpaired observations')
            ids = dict(seed=seed, scene=ds.scenes[i], token=ds.tokens[i], anchor=i)
            now, seen, layers = profile(core, x.current)
            frame = dict(**ids, **features(core, seen), **rays(seen))
            del seen
            rows['frames'].append(frame)
            rows['layers'].extend(dict(**ids, **item) for item in layers)
            past = core._frame(x.previous, False)[0][0].softmax(-1).contiguous()
            bounds, fields, impacts, shortlist = readouts(core, (past, now), x, i, ids)
            rows['bounds'].extend(bounds)
            rows['fields'].extend(fields)
            rows['differences'].extend(impacts)
            rows['shortlist'].extend(shortlist)
            print(seed, ds.scenes[i], sum(r['mac'] for r in layers), frame['live_points'],
                  [round(r['tv_pct'], 3) for r in fields], round(perf_counter()-t0, 2), flush=True)
            del past, now, x
        del core
        gc.collect()
    check(not torch.cuda.is_initialized(), 'Unexpected CUDA access')
    identity.update(seconds=perf_counter()-t0, peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                    block=BLOCK, blocks=N_BLOCKS)
    rows['summary'] = summary(rows)
    rows['class_summary'] = class_summary(rows['shortlist'])
    print(rows['class_summary'][1], flush=True)
    print(rows['summary'][0], rows['summary'][3], identity['peak_mib'], flush=True)
    if smoke:
        return
    out.mkdir(parents=True, exist_ok=False)
    for key, values in rows.items():
        save(out/(key+'.csv'), values)
    (out/'sources.json').write_text(json.dumps(identity, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'experiment_reports/v185')
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
