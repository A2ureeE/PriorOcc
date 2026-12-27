"""Training split only. Connect M1 and two held-log students at actual live points."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
import torch

from tools.eval import reference_v207 as ref, camera_v196 as images, capture_v192 as folds
from tools.eval import probe_v181 as points, measure_v208 as measure, transfer_v208 as intervene
from tools.eval import eval_real_nuscenes_mini as source
from tools.eval.probe_v166 import digest as tensor_hash

ar, check = ref.ar, ref.require
digest = ar.digest
INDEX = images.CACHE/'train_image_cubic.npy'


def setup():
    pack, data, scenes = folds.old.base.train_only()
    logs, plan = folds.protocol()
    clean = {s for v in plan.values() for s in v['test']}
    check(scenes == sorted(logs) and len(clean) == 3, 'Unexpected split')
    eligible = [data.rows[i]['token'] for i in data.ids if pack['scenes'][i] in clean]
    check(len(set(eligible)) == len(eligible) == 103, 'Expected held-log training windows')
    inputs = images.read_meta()['train']
    check(digest(INDEX) == inputs['hashes']['image_cubic'], 'Changed bottom crop')
    loc = {token: j for j, token in enumerate(inputs['tokens'])}
    raster = np.load(INDEX, mmap_mode='r', allow_pickle=False)
    check(raster.shape == (242, 6, 256, 704, 3) and raster.dtype == np.uint8
          and len(loc) == 242 and set(eligible) <= set(loc), 'Changed training images')
    raw = ref.reg.Raw(source.DATA_ROOT, SimpleNamespace(infos=[{'token': token} for token in eligible]))
    teacher = ref.Reference(source.CKPT_PATH)
    previous = json.loads(folds.REFERENCE.read_text())['cache']
    ref_rows = {r['index']: r for r in previous['frames']}
    return SimpleNamespace(pack=pack, data=data, logs=logs, plan=plan, loc=loc, raster=raster,
                           raw=raw, teacher=teacher, reference=previous, rows=ref_rows,
                           image=inputs['hashes']['image_cubic'])


def external(ctx, index):
    row = ctx.data.rows[index]
    token = row['token']
    raw = ctx.raw.frame(token)
    check(np.allclose(raw['s2e'], row['s2e'][1].numpy(), atol=1.e-5, rtol=1.e-5)
          and np.allclose(ref.reg.intrinsics(raw['K'], 'full'), row['K'][1].numpy(), atol=1.e-4, rtol=0),
          'Different cameras')
    view = torch.from_numpy(ctx.raster[ctx.loc[token], ..., ::-1].copy())
    features = ctx.teacher.image(view)
    public, lidar = [ref.logits(ctx.teacher, raw, features, name) for name in ('public', 'lidar')]
    transform = torch.from_numpy(np.linalg.inv(raw['world'][0])@raw['world'][-1])
    check(all(x.isfinite().all() for x in (public, lidar)), 'Nonfinite M1 prediction')
    return public, lidar, transform


def current(model, frame, ext):
    if (not model.use_history or model.training or model.projector is not None or frame.prior is not None
            or getattr(model.spatial, 'live_transform', None) is not None):
        raise ValueError('Unmodified camera inference required')
    features = model.encoder.encode(frame.rgb, return_scales=False)
    probe = points.Sites()
    with patch.object(model.spatial, 'live_transform', probe, create=True):
        raw, dp, _, _ = model.spatial.forward_frame(features, None, frame.points)
    probe.check(frame.points, dp)
    q, mass, index, depth, xyz = probe.original
    public, lidar, transform = ext
    external, _ = intervene.query(public, xyz)
    physical, valid = intervene.query(public, xyz, transform)
    student, _ = intervene.query(raw[0], xyz)
    timed, _ = intervene.query(lidar, xyz)
    args = external, student, physical, timed
    variants, info = intervene.alternatives(q, mass, index, *args)
    live, table = intervene.depth_scores(mass, index, depth, *args)
    fields = dict(public=external, own=student, physical=physical, lidar=timed)
    return SimpleNamespace(raw=raw, features=features, probe=probe, dp=dp, variants=variants,
                           info=info, live=live, table=table, fields=fields, valid=valid)


def diagnostics(ctx, index, frame, state):
    records, support = measure.score(state.variants, state.live, state.table, state.probe.original,
                                      ctx.data.rows[index], frame, state.fields, state.valid)
    ref_row = ctx.rows[index]
    check(ref_row['token'] == ctx.data.rows[index]['token'] and ref_row['hits'] == support['first_count']
          and ref_row['labels'] == support['truth_digest'], 'First-hit identities differ from v184')
    return records, dict(**state.info, **support, selected=tensor_hash(state.probe.original[2]),
                         current=tensor_hash(state.raw))


def alternative(model, frame, state, mode):
    if mode == 'clean':
        return state.raw
    state.probe.output = state.variants[mode]
    with patch.object(model.spatial, 'live_transform', state.probe, create=True):
        out, same, _, _ = model.spatial.forward_frame(state.features, None, frame.points)
    check(torch.equal(same, state.dp), 'Changed 88-bin depth')
    return out
