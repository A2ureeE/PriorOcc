"""Verify the inputs, initialization, optimizer and label exposure of v131/v140.

CPU only. Use small streamed hashes for tensors and archive shards. No models
are instantiated. Reconstructed sampling is distinguished from observations.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys

import numpy as np
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import audit_v144 as counts


ROOT = Path('experiment_reports')
WORK = Path('work_dirs')
TRAIN = ('scene-0061', 'scene-0655', 'scene-0757', 'scene-1077', 'scene-1094', 'scene-1100')
CAMERAS = ('CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT')
GROUPS = (0, 0, 2, 1, 1, 1, 2, 2, 0, 1, 1, 0, 0, 0, 0, 0, 0, 3)


def require(condition, name):
    if not condition:
        raise ValueError(name)


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''):
            h.update(buf)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def cpu(path):
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def signature(a):
    x = a.detach().numpy() if torch.is_tensor(a) else np.asarray(a)
    require(np.isfinite(x).all(), 'Nonfinite state')
    return (x.shape, x.dtype.str, hashlib.sha256(np.ascontiguousarray(x)).hexdigest())


def pose(src):
    """Independent quaternion formula with full precision translations."""
    w, x, y, z = src['rotation']
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    result = np.eye(4)
    result[:3, :3] += 2*w*cross + 2*cross@cross
    result[:3, 3] = src['translation']
    return result


def calibrated_view(sample, ego, sensor, mount):
    rel = np.linalg.inv(ego) @ sensor @ pose(mount)
    intrinsic = np.array(mount['camera_intrinsic'], float)
    sx, sy = 704/sample['width'], 256/sample['height']
    affine = np.array([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])
    return rel, affine @ intrinsic


def raw_records(root, tokens, scenes):
    def table(name):
        return read_json(root/'v1.0-mini'/(name+'.json'))
    def by_id(name):
        return {r['token']: r for r in table(name)}
    pose_map = {r['token']: pose(r) for r in table('ego_pose')}
    mount = by_id('calibrated_sensor')
    logs, scene, samples = by_id('log'), by_id('scene'), by_id('sample')
    sensor_data = {(r['sample_token'], Path(r['filename']).parent.name): r
                   for r in table('sample_data') if r['is_key_frame']}
    loc, ego, clock, lag = {}, [], [], []
    views = []
    for i, (token, s) in enumerate(zip(tokens, scenes)):
        info = samples[token]
        sc = scene[info['scene_token']]
        require(sc['name'] == s, 'Raw scene order')
        loc[s] = logs[sc['log_token']]['location']
        prev = tokens[i-1] if i and scenes[i-1] == s else ''
        require(info['prev'] == prev, 'Sample gap')
        lidar = sensor_data[token, 'LIDAR_TOP']
        clock.append(lidar['timestamp'])
        ego.append(pose_map[lidar['ego_pose_token']])
        row, diffs = [], []
        for name in CAMERAS:
            r = sensor_data[token, name]
            ext, k = calibrated_view(r, ego[-1], pose_map[r['ego_pose_token']],
                                     mount[r['calibrated_sensor_token']])
            row.append((root/r['filename'], ext, k))
            diffs.append(r['timestamp']-clock[-1])
        lag.append(diffs)
        views.append(row)
    return views, np.array(ego), np.array(clock), np.asarray(lag)/1000, loc


def scene_summary(scenes, poses, clock, lag, loc, pack):
    train = np.array([s in TRAIN for s in scenes])
    locations = np.array([loc[s] for s in scenes])
    xy = poses[:, :2, 3]
    for s in sorted(set(scenes)):
        ids = np.flatnonzero(np.array(scenes) == s)
        steps = np.linalg.norm(np.diff(xy[ids], axis=0), axis=1)
        others = train & (locations == loc[s]) & (np.array(scenes) != s)
        distances = np.linalg.norm(xy[ids, None]-xy[None, others], axis=2)
        nearest = distances.min(1) if others.any() else None
        k_ids = {signature(pack['K'][j])[-1] for j in ids}
        require(len(k_ids) == 1, 'Within-scene intrinsics change')
        t2 = (clock[ids[6:]]-clock[ids[2:-4]])/1.e6
        late = lag[ids].max(1)
        lead = np.diff(clock[ids])/1000-late[:-1]
        require(lead.min() > 0, 'Current images after next lidar time')
        yield dict(scene=s, split='train' if s in TRAIN else 'development', location=loc[s],
                   frames=len(ids), K_sha256=k_ids.pop(), mean_displacement_m=steps.mean(),
                   total_displacement_m=steps.sum(), min_train_m=nearest.min() if others.any() else '',
                   median_train_m=np.median(nearest) if others.any() else '',
                   near_train_40m=int((nearest < 40).sum()) if others.any() else '',
                   first_camera_ms=lag[ids].min(), last_camera_ms=late.max(),
                   n_with_later_camera=int((late > 0).sum()), next_lidar_margin_ms=lead.min(),
                   min_two_seconds=t2.min(), max_two_seconds=t2.max())


def gt_bank(files, scenes):
    signatures, frequencies, visible = [], [], {}
    for i, file in enumerate(files):
        with np.load(file) as f:
            y, m = f['semantics'], f['mask_camera'].astype(bool)
        require(y[m].max() < 18, 'Unexpected label')
        signatures.append((signature(y.astype(np.uint8)), signature(m)))
        frequencies.append(np.bincount(y[m], minlength=18))
        if scenes[i] in TRAIN:
            visible[i] = y[m]
    return signatures, np.stack(frequencies), visible


def rgb_digest(views):
    rows = []
    for file, _, _ in views:
        with Image.open(file) as im:
            data = np.asarray(im.convert('RGB').resize((704, 256), Image.BILINEAR))
        rows.append(signature(data)[-1])
    return tuple(rows)


def weights(hist):
    occ = hist[:-1].astype(float)
    w = ((occ.mean()/occ.clip(min=1))**(1/3)).clip(.6, 3.)
    return np.r_[w*occ.sum()/(w @ occ), 1.].astype(np.float32)


def verify_windows(out, manifest):
    pack = cpu(WORK/'v86_rgb.pt')
    files = [Path(p) for p in pack['gt_paths']]
    tokens = [p.parent.name for p in files]
    scenes = pack['scenes']
    require(len(set(tokens)) == len(files) == 404, 'Duplicate frames')
    require(set(scenes) == set(TRAIN+counts.SCENES), 'Unknown scenes')
    train = [i for i, s in enumerate(scenes) if s in TRAIN]
    anchors = [i for i in train if i >= 2 and i+4 < len(files) and
               scenes[i-2] == scenes[i] == scenes[i+4]]
    dev = [i for i, s in enumerate(scenes) if s in counts.SCENES]
    require((len(train), len(anchors), len(dev)) == (242, 206, 162), 'Unexpected split')
    paths = {'train': anchors, 'test': dev}
    camera, poses, clock, lag, loc = raw_records(files[0].parents[3], tokens, scenes)
    summaries = list(scene_summary(scenes, poses, clock, lag, loc, pack))
    counts.save(out/'scenes.csv', summaries)
    data, hist, visible = gt_bank(files, scenes)
    reference = counts.load_counts([ROOT/'v131/open'], ('fixed_flux',))['fixed_flux']
    for idx, (s, a, t, _) in enumerate(counts.KEYS):
        require(scenes[a] == s == scenes[t], 'Incorrect target scene')
        require((reference[:, idx].sum(-1) == hist[t]).all(), 'Invalid development labels')
    del reference
    np.testing.assert_allclose(weights(hist[train].sum(0)), manifest['weights'], atol=1.e-6)
    table = np.load(WORK/'v121_foreground.npy', allow_pickle=False, mmap_mode='r')
    require(len(table) == 242 and set(table['token'].astype(str)) == {tokens[i] for i in train},
            'Teacher split')
    used, decoded, error, checked = Counter(), {}, Counter(), Counter()
    for rec in manifest['shards']:
        split = rec['phase']
        path = WORK/'v131_stable'/rec['name']
        require(path.stat().st_size == rec['bytes'] and file_sha(path) == rec['sha256'], 'Shard file')
        require(used[split] == rec['start'], 'Shard coverage')
        rows = cpu(path)
        allowed = {'rgb', 'token', 'K', 's2e', 'gaps', 'image_valid', 'prev2cur'}
        if split == 'train':
            allowed |= {'lidar_path', 'lidar_depth', 'gt', 'mask'}
        require(set(rows) == allowed, 'Unexpected model inputs')
        ids = paths[split][rec['start']:rec['start']+rec['n']]
        require([tokens[i] for i in ids] == list(rows['token']), 'Incorrect frame token')
        for j, i in enumerate(ids):
            length = sum(i >= k and scenes[i-k] == scenes[i] for k in (1, 2))
            require(rows['image_valid'][j].tolist() == [length > 0, True], 'Invalid previous view')
            for offset in (0, 1):
                slot, frame = 1-offset, i-offset
                expected = np.eye(4)
                gap = 0.
                if offset < length:
                    expected = np.linalg.inv(poses[frame]) @ poses[frame-1]
                    gap = (clock[frame]-clock[frame-1])/1.e6
                history = rows['prev2cur'][j, slot].numpy()
                error['pose'] = max(error['pose'], float(np.abs(history-expected).max()))
                error['gap'] = max(error['gap'], abs(float(rows['gaps'][j, slot])-gap))
                rgb = rows['rgb'][j, slot]
                if offset > length:
                    require(not rgb.any(), 'Nonzero padding')
                    continue
                for k, n in (('s2e', 1), ('K', 2)):
                    target = np.stack([cam[n] for cam in camera[frame]])
                    actual = rows[k][j, slot].numpy()
                    error[k] = max(error[k], float(np.abs(actual-target).max()))
                    require(np.array_equal(actual, pack[k][frame].numpy()), 'Replay calibration drift')
                if frame not in decoded:
                    decoded[frame] = rgb_digest(camera[frame])
                require(decoded[frame] == tuple(signature(image)[-1] for image in rgb),
                        'Unexpected JPEG or past-frame content')
                checked[split+'_images'] += 6
            if split == 'train':
                depth = rows['lidar_depth'][6*j:6*j+6]
                require(torch.equal(depth, pack['lidar_d'][i]), 'Depth target mismatch')
                for k in range(5):
                    require((signature(rows['gt'][j, k].byte()), signature(rows['mask'][j, k].bool()))
                            == data[i+k], 'Target alignment')
                    checked['train_targets'] += 1
        used[split] += len(ids)
        del rows
    require(used == {'train': 206, 'test': 162}, 'Window coverage')
    for key, bound in dict(K=2.e-4, s2e=2.e-6, pose=2.e-6, gap=3.e-7).items():
        require(error[key] <= bound, 'Raw calibration disagreement '+key)
    train_rgb = {x for i, frame in decoded.items() if i in train for x in frame}
    dev_rgb = {x for i, frame in decoded.items() if i in dev for x in frame}
    require(not train_rgb & dev_rgb, 'Train/test resized image collision')
    stats = dict(shards=len(manifest['shards']), windows=dict(used), unique_images=6*len(decoded),
                 checks=dict(checked), max_error=dict(error), shared_images=len(train_rgb & dev_rgb),
                 foreground_rows=len(table), current_train=len(train), anchors=len(anchors), dev=len(dev))
    return stats, train, anchors, hist, visible


def omission(count, population, draw):
    """Probability of drawing no class members without replacement."""
    if not 0 <= count <= population or not 0 < draw <= population:
        raise ValueError('Invalid class support')
    if count == 0:
        return 1.
    if population-count < draw:
        return 0.
    lg = math.lgamma
    return math.exp(lg(population-count+1)-lg(population-count-draw+1)
                    -lg(population+1)+lg(population-draw+1))


def audit_samples(out, train, anchors, hist, visible):
    """Use the v131 sampling law, never imply recovery of exact GPU draws."""
    counts_by_site = hist[np.array(anchors)[:, None]+np.arange(5)]
    pop = counts_by_site.sum(2)
    require(pop.min() >= 4096, 'Disallowed replacement sampling')
    rates = counts_by_site / pop[..., None]
    absence = np.empty_like(rates)
    for i, k, c in np.ndindex(rates.shape):
        absence[i, k, c] = omission(int(counts_by_site[i, k, c]), int(pop[i, k]), 4096)
    orders, rows = [], []
    train_total = hist[train].sum(0)
    for seed in (0, 1):
        expected = np.zeros(18)
        expected_short = np.zeros(18)
        for epoch in range(3):
            order = np.random.default_rng(np.random.SeedSequence([131, seed, epoch])).permutation(206)
            ids = np.asarray(anchors)[order]
            require(sorted(ids.tolist()) == anchors, 'Batch coverage')
            orders.append(dict(seed=seed, epoch=epoch+1, batches=52, short_first=ids[-2],
                               short_last=ids[-1], anchor_order_sha256=signature(ids.astype('<i8'))[-1]))
            for start in range(0, 206, 4):
                ix = order[start:start+4]
                expected += (1.-absence[ix].prod(0)).sum(0)
                if len(ix) == 2:
                    expected_short += rates[ix].sum((0, 1))*4096
        # v140's numpy sampler uses exactly one set for all eight refit epochs.
        rng = np.random.default_rng(seed)
        draws = np.zeros(18, dtype=np.int64)
        for i in anchors:
            for k in range(5):
                sample = rng.choice(visible[i+k], size=2048, replace=False)
                draws += np.bincount(sample, minlength=18)
        for c in range(18):
            values = counts_by_site[:, :, c]
            rows.append(dict(seed=seed, class_id=c, name=counts.CLASSES[c], train_gt=train_total[c],
                             current_gt=values[:, 0].sum(), train_frames=int((hist[train, c] > 0).sum()),
                             current_frames=int((values[:, 0] > 0).sum()),
                             targets_with_gt=int((values > 0).sum()), target_count=values.size,
                             expected_sampled=float(rates[:, :, c].sum()*4096*3),
                             expected_short_draws=expected_short[c], expected_active_terms=expected[c],
                             objective_terms=3*52*5, reconstructed_refit_draws=draws[c]))
    counts.save(out/'orders.csv', orders)
    counts.save(out/'exposure.csv', rows)


def record_signature(record):
    result = {}
    for route, prefix in [('semantic', 'head.'), ('occupancy', 'head.occupancy.')]:
        for key in ('routes', 'bias', 'direction', 'agreement'):
            x = record[route][key] if key in record[route] else np.zeros((5, 2, 4))
            result[prefix+key] = signature(np.asarray(x, np.float32))
        result[prefix+'groups'] = signature(np.array(GROUPS, np.int64))
    return result


def check_backbone(archive, source):
    """Verify the exact R50 and FPN input tensors, without a model constructor."""
    checkpoint = torch.load(source, weights_only=True, map_location='cpu')
    raw = checkpoint['state_dict']
    remap = {'stem.0': 'img_backbone.conv1', 'stem.1': 'img_backbone.bn1',
             'lat0': 'img_neck.lateral_convs.0.conv', 'lat1': 'img_neck.lateral_convs.1.conv',
             'fpn0': 'img_neck.fpn_convs.0.conv'}
    depth = {'depth_w': 'img_view_transformer.depth_net.weight',
             'depth_b': 'img_view_transformer.depth_net.bias'}
    result = {}
    missing_bn_counters = 0
    for k in archive.files:
        if k in depth:
            key = depth[k]
        else:
            layer, leaf = k.rsplit('.', 1)
            key = remap.get(layer, 'img_backbone.'+layer)+'.'+leaf
        r = archive[k]
        if key not in raw:
            require(key.endswith('num_batches_tracked') and not r.any(), 'Unexpected missing key '+key)
            missing_bn_counters += 1
        else:
            require(np.array_equal(raw[key].numpy(), r), 'Backbone values differ at '+key)
        if k not in depth:
            result['encoder.'+k] = signature(r)
    info = dict(flashocc_sha256=file_sha(source), checkpoint_keys=sorted(checkpoint),
                encoder_tensors=len(result), missing_bn_counters=missing_bn_counters)
    return result, info


def check_optimizer(path, mode, seed):
    state = cpu(path)
    opt, sched = state['opt'], state['schedule']
    lrs = [.0001, .003]+([] if mode == 'locked' else [.00001])
    expected = [72, 6]+([] if mode == 'locked' else [165])
    groups = opt['param_groups']
    require([len(g['params']) for g in groups] == expected, 'Optimizer groups')
    require(all(g['lr'] == 0 and g['weight_decay'] == .0001 and g['fused'] for g in groups),
            'Optimizer options')
    require([g['initial_lr'] for g in groups] == lrs == sched['base_lrs'], 'Initial rates')
    require(sched['T_max'] == sched['last_epoch'] == 156, 'Wrong schedule')
    require(set(opt['state']) == {i for g in groups for i in g['params']}, 'Disconnected parameters')
    nonzero = 0
    for tensor in opt['state'].values():
        require(int(tensor['step']) == 156, 'Incomplete optimizer step')
        v = tensor['exp_avg_sq']
        require(torch.isfinite(v).all() and v.min() >= 0, 'Nonfinite Adam state')
        nonzero += int(v.max() > 0)
    device_rng = state['cuda_rng'].numpy().tobytes()
    require(int.from_bytes(device_rng[:8], 'little') == 631+seed, 'Unexpected seed')
    return dict(steps=156, tensors=sum(expected), active_moments=nonzero,
                cpu_rng=signature(state['cpu_rng'])[-1], cuda_rng=device_rng.hex())


def check_metadata(mode, seed, baseline, signature_map):
    for name, path, methods in counts.source_paths():
        if name.split('_')[-1] != mode:
            continue
        found = read_json(path/f"{baseline['model']}_{seed}.json")
        require(all(found[k] == v for k, v in baseline.items()), 'Changed source '+name)
        if name.startswith('v140'):
            require(set(found['decisions']) == set(methods) and len(found['refit_loss']) ==
                    found['refit_epochs'] == 8 and found['refit_samples'] == 2048, 'Refit protocol')
            require(record_signature(found['decisions']['original']) ==
                    {k: v for k, v in signature_map.items() if k.startswith('head.')}, 'Original head')
            d = found['decisions']
            require(all(d[k]['semantic'] == d['ii']['semantic']
                        for k in ('ci', 'frozen', 'winner', 'upper')), 'Semantic control')
            require(d['ci']['occupancy'] == d['cc']['occupancy'], 'Gate control')


def state_summary(path):
    state = cpu(path)
    values = {k: signature(t) for k, t in state.items()}
    counters = {k: int(t) for k, t in state.items() if k.endswith('.num_batches_tracked')}
    return values, counters


def check_students(out, manifest):
    common = dict(windows=file_sha(ROOT/'v131_inputs.json'),
                  backbone_origin=file_sha(WORK/'student_backbone.npz'), train_anchors=206,
                  batch=4, samples=4096, fold=5, ego='acceleration')
    teacher_sha = file_sha(WORK/'v121_foreground.npy')
    with np.load(WORK/'student_backbone.npz', allow_pickle=False) as archive:
        encoder, backbone = check_backbone(archive, Path('/mnt/d/数据/flashocc-r50-256x704.pth'))
    rows, revisions = [], set()
    for seed in (0, 1):
        parent = f'Real_v96_both_{seed}'
        spatial = WORK/f'v96_geometry/{parent}.pth'
        semantic = ROOT/f'v96_both/{parent}.json'
        record = read_json(semantic)
        require(record['sha256'] == file_sha(spatial), 'Spatial provenance')
        initial = dict(encoder)
        base, tracked = state_summary(spatial)
        initial.update({'spatial.'+k: t for k, t in base.items()})
        initial.update(record_signature(record['routes']['fixed_flux']))
        initial['weights'] = signature(np.array(manifest['weights'], np.float32))
        rng = set()
        for mode in counts.MODES:
            path = WORK/'v131_finetune'/mode/f'student_{seed}.pt'
            meta = read_json(path.with_suffix('.json'))
            expected = dict(common, mode=mode, seed=seed, spatial_origin=record['sha256'],
                            route_origin=file_sha(semantic), sha256=file_sha(path),
                            epochs=0 if mode == 'before' else 3,
                            teacher=teacher_sha if mode == 'teacher' else None)
            require(all(meta[k] == v for k, v in expected.items()) and
                    sorted(meta['train_scenes']) == list(TRAIN), 'Source mismatch '+mode)
            revisions.add((meta['training_code'], meta['core_code']))
            signatures, counters = state_summary(path)
            require(set(signatures) == set(initial), 'Checkpoint structure')
            changed = {k for k, v in signatures.items() if v != initial[k]}
            enc = [k for k in changed if k.startswith('encoder.')]
            require((not enc) == (mode in ('before', 'locked')), 'Unexpected encoder updates')
            require(not any(k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))
                            for k in enc), 'Encoder BN statistics changed')
            require('weights' not in changed, 'Class weights changed')
            check_metadata(mode, seed, meta, signatures)
            steps = Counter(counters['spatial.'+k]-v for k, v in tracked.items())
            require(all(0 <= n <= 156 for n in steps), 'Unexpected spatial batch statistics')
            row = dict(mode=mode, seed=seed, file=meta['sha256'], origin=meta['spatial_origin'],
                       route=meta['route_origin'], changed_encoder=len(enc),
                       spatial_bn_steps='|'.join(f'{n}x{n_layers}' for n, n_layers in sorted(steps.items())),
                       changed_spatial=sum(k.startswith('spatial.') for k in changed),
                       changed_head=sum(k.startswith('head.') for k in changed))
            if mode == 'before':
                require(not changed and not meta['training'], 'Initial student tensors differ')
            else:
                info = check_optimizer(path.with_suffix('.optimizer.pt'), mode, seed)
                rng.add((info['cpu_rng'], info['cuda_rng']))
                history = meta['training']
                require(len(history) == 3 and all(ep['batches'] == 52 and ep['actual_samples'] == 206
                                                 for ep in history), 'Training record')
                require(all(('loss_foreground' in ep) == (mode == 'teacher') for ep in history),
                        'Teacher loss present in wrong branch')
                row.update(info, per_epoch_s=np.mean([ep['seconds'] for ep in history]),
                           peak_mib=max(ep['peak_mib'] for ep in history),
                           first_encoder_norm=history[0]['first_norms'][0],
                           mean_gradient_norm=np.mean([ep['norm'] for ep in history]),
                           foreground_loss=np.mean([ep.get('loss_foreground', 0.) for ep in history]))
            rows.append(row)
        require(len(rng) == 1, 'Different final RNG states')
    require(len(revisions) == 1, 'Training code signatures differ across groups')
    counts.save(out/'students.csv', sorted(rows, key=lambda x: -len(x)))
    training_code, core_code = revisions.pop()
    return dict(common, backbone=backbone, foreground_file=teacher_sha,
                logged_training_code=training_code, logged_core_code=core_code,
                live_training_code=file_sha(Path('tools/eval/train_camera_mini.py')),
                live_core_code=file_sha(Path('projects/mmdet3d_plugin/models/model_utils/priorocc_camera_core.py')))


def run(out):
    require(os.getenv('CUDA_VISIBLE_DEVICES') == '-1', 'Run CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    manifest = read_json(ROOT/'v131_inputs.json')
    sources = check_students(out, manifest)
    print('All 8 checkpoints and 6 optimizer records validated.', flush=True)
    stats, train, anchors, hist, visible = verify_windows(out, manifest)
    audit_samples(out, train, anchors, hist, visible)
    result = dict(sources=sources, inputs=stats,
                  peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    (out/'provenance.json').write_text(json.dumps(result, indent=2)+'\n')
    print(stats, flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'v144_sources')
    run(parser.parse_args().out)
