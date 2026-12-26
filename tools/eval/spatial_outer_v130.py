"""CPU-only full spatial, route and velocity refits within fold-5 train.

Training follows the v109_both branch of eval_real_nuscenes_v7, restricted to
the other four scenes. The frozen image encoder and depth initialization are
pretrained FlashOcc. Their original training scene list is unavailable.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import motion_outer_v130 as m

probe, bench, fp = m.probe, m.bench, m.fp
TEACHER = Path('work_dirs/v106_teacher.pt')
BACKBONE = Path('work_dirs/student_backbone.npz')
EPOCHS = 6
ROUTE_EPOCHS = 8


def training_ids(d, fold):
    scenes = d.pack['scenes']
    train_scenes = set(m.SCENES) - set(m.FOLDS[fold])
    ids = [i for i in d.ids if scenes[i] in train_scenes]
    if ({scenes[i] for i in d.ids} != set(m.SCENES) or len(set(d.ids)) != len(d.ids)
            or {scenes[i] for i in ids} != train_scenes):
        raise ValueError('Expected disjoint complete training and held scenes')
    anchors = []
    for j in sorted(d.anchors):
        i = d.ids[j]
        if j < 2 or d.ids[j-2:j+5] != list(range(i-2, i+5)) or len(set(scenes[i-2:i+5])) != 1:
            raise ValueError('Wrong trajectory window')
        if i in ids:
            anchors.append(i)
    if {scenes[i] for i in anchors} != train_scenes:
        raise ValueError('Incomplete training windows')
    return ids, anchors


def train_teacher(cache, ids):
    return {i: bench.city_supervision.distribution(cache[i][0]) for i in ids}


def verify_variant(name=probe.MODEL):
    required = (bench.FOREGROUND_STUDENTS, bench.SURFACE_STUDENTS, bench.NORMALIZED_STUDENTS,
                bench.PAIR_VARIANTS, bench.CONDITIONAL_VARIANTS, bench.JOINT_VARIANTS,
                bench.WEIGHTED_VARIANTS, bench.STUDENT_VARIANTS)
    excluded = (bench.GEOMETRY_STUDENTS, bench.CITY_STUDENTS, bench.PRIOR_INPUTS)
    if (name != 'Real_v109_both' or not all(name in group for group in required)
            or any(name in group for group in excluded)):
        raise ValueError('Unexpected training loss branch')


def verify_pretraining(pack):
    """Check the actual local tensor files without inferring a split from the filename."""
    source = probe.old.motion.source
    ckpt = torch.load(source.CKPT_PATH, map_location='cpu', weights_only=True, mmap=True)
    state = ckpt['state_dict']
    with np.load(BACKBONE, allow_pickle=False) as tensors:
        for name, key in [('depth_w', 'weight'), ('depth_b', 'bias')]:
            depth = state['img_view_transformer.depth_net.' + key]
            if not torch.equal(pack[name], depth) or not torch.equal(torch.from_numpy(tensors[name]), depth):
                raise ValueError('Mismatched FlashOcc depth initialization')
    return dict(checkpoint=source.CKPT_PATH.name, sha256=probe.digest(source.CKPT_PATH),
                export=probe.digest(BACKBONE), keys=sorted(ckpt), epoch=int(ckpt['epoch']),
                verified_tensors=['depth_w', 'depth_b'],
                training_scenes='unknown, overlap with the six mini train scenes is possible')


def setup_targets(d, train):
    # The existing teacher reader checks the whole six-scene cache manifest.
    # Only the four training scenes enter distribution(), surface targets or weights.
    city, digest = bench.city_supervision.load(TEACHER, d.ids, d.pack['gt_paths'])
    teacher = train_teacher(city, train)
    del city
    weights = bench.occupied_weights(d.strata.labels, d.strata.masks, train)
    targets = {}
    for i in train:
        points = bench.make_frustum_ego(d.pack['s2e'][i], d.pack['K'][i], 'cpu')
        targets[i] = bench.surface.surface_targets(points, d.strata.labels[i], d.strata.masks[i],
                                                    bench.GRID_CFG)
    return weights, teacher, targets, digest


def train_loss(d, model, i, targets, teacher, weights, rng):
    surface, pairs = targets[i]
    # Consume the reference augmentation RNG sequence, but never feed a prior.
    bench._augment_prior_train(surface.reshape(-1, 17, *surface.shape[2:]), rng)
    feat = bench.frame_features(d.pack, i, 'cpu', probe.MODEL)
    points = bench.make_frustum_ego(d.pack['s2e'][i], d.pack['K'][i], 'cpu')
    y, keep = d.strata.labels[i].unsqueeze(0), d.strata.masks[i].unsqueeze(0)
    logits, depth, aux, _ = model.forward_frame(feat, None, points, return_aux=True)
    visible, target = logits[keep].float(), y[keep].long()
    loss = F.cross_entropy(visible, target, weight=weights)
    loss = loss + bench.conditional_log_iou(visible, target)
    loss = loss + .5 * bench._depth_loss(depth, d.pack['lidar_d'][i])
    loss = loss + .2 * bench.surface.pair_loss(aux['joint'], pairs, bench.D_BINS, bench.FH*bench.FW)
    loss = loss + .2 * bench.joint_support_loss(depth, points, aux.pop('joint'), None,
                                                surface, y, keep, weights)
    sv = aux['s_vis_log']
    loss = loss + model.net.compute_pvg_loss(aux['p_vg_log'], y, keep, weight=.25)
    loss = loss + model.lifter.vis_2d_ce_loss(sv, surface, weight=.25)
    loss = loss + .25 * bench.foreground_transfer.loss(sv, teacher[i], surface, 'both')
    loss = loss + bench.pv6.ray_project_3d_to_2d_geo_corr_loss(
        sv, logits, depth, points, bench.GRID_CFG, weight=.15)
    return loss


def fit_student(d, protocol, out, timing=False):
    start = time.monotonic()
    train = protocol['train']
    weights, teacher, targets, digest = setup_targets(d, train)
    if digest != protocol['hashes'][str(TEACHER)] or set(targets) != set(train) or set(teacher) != set(train):
        raise ValueError('Unexpected teacher data')
    seed = protocol['seed']
    m.initialize(seed)
    rng = np.random.default_rng(seed)
    model = bench.RealV7BenchModel(probe.MODEL, d.pack['depth_w'], d.pack['depth_b']).train()
    if not model.student or model.requires_prior:
        raise ValueError('Expected RGB-only student')
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1.e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*len(train))
    epochs, seconds, ordered = [], [], []
    setup_s = time.monotonic()-start
    print('setup', protocol['fold'], len(train), round(setup_s, 1), flush=True)
    for ep in range(EPOCHS):
        losses = []
        begin = time.monotonic()
        for i in rng.permutation(train).tolist():
            tick = time.monotonic()
            loss = train_loss(d, model, i, targets, teacher, weights, rng)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError((ep, i))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            losses.append(loss.item())
            ordered.append(i)
            seconds.append(time.monotonic()-tick)
            if timing and len(seconds) == 8:
                record = dict(timing_only=True, fold=protocol['fold'], seed=seed, steps=ordered,
                              setup_seconds=setup_s, seconds=seconds, median_s=float(np.median(seconds[1:])),
                              training_total_steps=EPOCHS*len(train), supervision=train)
                probe.write_json(out, record)
                print(record['median_s'], flush=True)
                return None
        if sorted(ordered[-len(train):]) != sorted(train):
            raise ValueError('Incomplete epoch')
        record = dict(epoch=ep+1, updates=len(ordered), seconds=time.monotonic()-begin,
                      loss=float(np.mean(losses)), lr=scheduler.get_last_lr()[0])
        epochs.append(record)
        print(protocol['fold'], record, flush=True)
    probe.write_csv(out/'training.csv', epochs)
    probe.write_json(out/'training.json', dict(setup_seconds=setup_s, seconds=time.monotonic()-start,
                     weights=weights.tolist(), updates=ordered, parameters=sum(p.numel() for p in model.parameters())))
    return model.eval()


def save_student(model, protocol, out):
    path = out/'student.pth'
    with path.open('xb') as f:
        torch.save(model.state_dict(), f)
    probe.write_json(out/'student.json', dict(protocol=protocol, sha256=probe.digest(path)))


def restore_student(model, protocol, root):
    path = root/'student.pth'
    check = json.loads((root/'student.json').read_text())
    if check['protocol'] != protocol or check['sha256'] != probe.digest(path):
        raise ValueError('Rejected an unmatched spatial fit')
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return model.eval()


def fit_paths(samples, seed, epochs=ROUTE_EPOCHS):
    """Replicate the two independent route fits on CPU with a local CPU RNG."""
    if (len(samples) != 5 or not len(samples[0][0])
            or any(len(x) != len(y) or len(x) != len(samples[0][0]) for x, y in samples)):
        raise ValueError('Expected aligned samples for all horizons')
    gen = torch.Generator().manual_seed(seed)
    paths = {name: fp.PathHead(name) for name in ('dual', 'flux')}
    opt = torch.optim.Adam([p for head in paths.values() for p in head.parameters() if p.requires_grad], lr=.03)
    for _ in range(epochs):
        order = [torch.randperm(len(x), generator=gen) for x, y in samples]
        for offset in range(0, len(samples[0][0]), 16384):
            opt.zero_grad(set_to_none=True)
            loss = 0.
            for k, (x, y) in enumerate(samples):
                pick = order[k][offset:offset+16384]
                a, b = x[pick], y[pick]
                loss = loss + sum(fp.tr.objective(head(a, k), b) for head in paths.values())
            loss.backward()
            if not torch.isfinite(loss):
                raise FloatingPointError('Invalid route objective')
            opt.step()
    record = dict(occupancy=paths['dual'].record(), semantic=paths['flux'].record())
    head = paths['flux'].eval()
    head.occupancy = paths['dual'].eval()
    return head, record


def protocol_for(d, fold, seed):
    verify_variant()
    train, anchors = training_ids(d, fold)
    files = (probe.CACHE, TEACHER, Path(__file__), Path(m.__file__), Path(probe.__file__),
             Path(m.tp.__file__), Path(bench.__file__), Path(fp.__file__), Path(fp.tr.__file__),
             Path(bench.foreground_transfer.__file__), Path(bench.city_supervision.__file__),
             Path(bench.surface.__file__), Path(bench.pv6.__file__), Path(bench.pv7.__file__))
    hashes = {str(path):probe.digest(path) for path in files}
    return dict(fold=fold, train=train, test_scenes=list(m.FOLDS[fold]),
                train_scenes=sorted(set(m.SCENES)-set(m.FOLDS[fold])), train_anchors=anchors,
                seed=seed, student=probe.MODEL, epochs=EPOCHS, steps=[1], modes=list(m.MODES),
                route_epochs=ROUTE_EPOCHS, route_samples=2048, motion_epochs=probe.EPOCHS,
                pretraining=verify_pretraining(d.pack), hashes=hashes,
                roles='Only four scenes supervise the spatial, route and velocity fits.',
                device='cpu', threads=1, torch=str(torch.__version__))


def run(fold, seed, out, timing=False, resume=None):
    if out.exists():
        raise FileExistsError(out)
    start = time.monotonic()
    m.initialize(seed)
    d = m.load_data()
    protocol = protocol_for(d, fold, seed)
    if timing:
        if resume or fold != 'A' or seed != 0:
            raise ValueError('Timing is only defined on the A training set, seed 0')
        return fit_student(d, protocol, out, timing=True)
    out.mkdir(parents=True, exist_ok=False)
    probe.write_json(out/'protocol.json', dict(protocol, argv=sys.argv))
    if resume:
        model = bench.RealV7BenchModel(probe.MODEL, d.pack['depth_w'], d.pack['depth_b'])
        model = restore_student(model, protocol, resume)
    else:
        model = fit_student(d, protocol, out)
        save_student(model, protocol, out)
    fit_start = time.monotonic()
    heads, samples, v = m.motion_fit(d, model, [fold], seed, out, route_training=set(protocol['train_scenes']))
    if len(samples) != 5 or len(samples[0][0]) != len(protocol['train_anchors'])*2048:
        raise ValueError('Mismatched route sample count')
    fixed, params = fit_paths(samples, seed)
    probe.write_json(out/'routes.json', params)
    del samples
    fit_seconds = time.monotonic()-fit_start
    print('velocity and paths', fold, round(fit_seconds, 2), flush=True)
    stats = m.evaluate(d, model, fixed, heads, v, out)
    stats.update(fit_motion_route_seconds=fit_seconds, total_seconds=time.monotonic()-start)
    probe.write_json(out/'checks.json', stats)
    print(fold, stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=(0, 1), required=True)
    parser.add_argument('--fold', choices=tuple(m.FOLDS), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--resume', type=Path, help='Use the checked completed spatial fit from another directory')
    args = parser.parse_args()
    run(args.fold, args.seed, args.out, args.timing, args.resume)
