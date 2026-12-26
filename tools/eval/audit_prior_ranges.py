"""Same-checkpoint 3D + 4D tests by ego range and 2D prior failure mode.

Use the target voxel's XY distance from its frame origin. Range strata are
computed only when evaluating labels. No future poses are supplied to the model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.eval import forecast_paths as fp

PROBES = ('clean', 'sem_off', 'local_vru_miss', 'global_sem_wrong')


def camera_intervention(bench, model, probe):
    """Intervene only on the predicted prior, leaving RGB/depth/history intact."""
    if model.variant not in bench.CAMERA_STUDENTS or model.requires_prior:
        raise ValueError('Expected a self-predicted camera map')
    if probe not in PROBES + ('view_shift',):
        raise ValueError('Unknown camera intervention')
    if probe == 'view_shift':
        def swap(q):
            if q.size(0)!=6:
                raise ValueError('Camera shift is defined for one six-view frame')
            return q.roll(1,0)
        model.camera_transform = swap
    elif probe == 'clean':
        model.camera_transform = None
    else:
        model.camera_transform = lambda q: bench._corrupt_val_seg(q,probe)


def range_id(nx=200, ny=200, nz=16):
    x, y = np.ogrid[:nx, :ny]
    r = .4 * np.hypot(x + .5 - nx/2, y + .5 - ny/2)
    return np.broadcast_to(np.searchsorted([20., 40.], r, side='right')[:, :, None],
                           (nx, ny, nz)).reshape(-1)


def ranges(pred, gt, visible, distance):
    gt, pred = gt.reshape(-1), pred.reshape(-1)
    keep = visible.reshape(-1) & (gt < 18) & (gt >= 0)
    code = (distance[keep]*18 + gt[keep])*18 + pred[keep]
    return np.bincount(code, minlength=3*18*18).reshape(3, 18, 18)


@torch.inference_mode()
def run(args):
    from tools.eval.path_kernel import prepare, predict
    bench = fp.tr.bench
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pack, train, ids, labels, masks = bench.load_mini(args.cache, 5)
    scenes, anchors = fp.tr.fc.chronology(pack, ids)
    if len(ids) != 162 or len(anchors) != 138 or set(scenes) & {pack['scenes'][i] for i in train}:
        raise ValueError('Expected disjoint mini split 5')
    distance, rows = range_id(), []
    if args.out.exists():
        raise FileExistsError(args.out)
    for path in args.checkpoints:
        bench.verify_fold(path, 5)
        name, seed = path.stem.rsplit('_', 1)
        data = json.loads((args.paths/(path.stem+'.json')).read_text())
        fp.check_inputs(data, pack)
        if (data['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest()
                or name != data['model'] or int(seed) != data['seed'] or data['fold'] != 5
                or set(data['train_scenes']) & set(scenes) or data['ego'] != 'acceleration'):
            raise ValueError('Expected matched spatial model and temporal routes')
        model = bench.RealV7BenchModel(name, pack['depth_w'], pack['depth_b'])
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        model.eval().cuda()
        head = prepare(fp.PathHead.restore('fixed_flux', data['routes']['fixed_flux']).eval().cuda())
        with (args.paths/'metrics.csv').open() as f:
            ref = {int(float(r['seconds'])*2): float(r['miou17']) for r in csv.DictReader(f)
                   if r['seed'] == seed and r['method'] == 'fixed_flux' and
                   (r['scene'] == 'full_3d' or (r['scene'] == 'all' and float(r['seconds']) > 0))}
        probes = PROBES if name in bench.PRIOR_INPUTS else ('clean',)
        if name in bench.CAMERA_STUDENTS:
            if 'segs' in pack or 'layout' in pack:
                raise ValueError('Evaluate self-predicted priors on an RGB-only cache')
            probes = PROBES + ('view_shift',)
        if name in bench.LAYOUT_STUDENTS:
            probes += ('reverse_xy','zero_xy')
        if name in bench.SCALE_STUDENTS:
            if 'subcell_labels' in pack or 'segs' in pack:
                raise ValueError('Use RGB-only features, no teacher for evaluation')
            probes = ('clean','sem_off','view_shift','global_sem_wrong')
            if name!='Real_v101_pooled':
                probes += ('zero_match','reverse_match','mean_match','centered_match')
        landing = getattr(args,'landing',False)
        if landing:
            if name not in bench.SCALE_STUDENTS:
                raise ValueError('Landing needs predicted quadrant ownership')
            probes = ('clean','landing','reverse_landing','mean_landing','winner_landing')
        for probe in probes:
            model.prior_probe = probe
            if name in bench.CAMERA_STUDENTS:
                camera_intervention(bench, model, probe)
            if name in bench.SCALE_STUDENTS:
                model.subcell_probe = 'clean' if landing else probe
                model.landing_probe = probe if landing else 'clean'
            cms = np.zeros((5, 3, 18, 18), dtype=np.int64)
            for j, obs, delta in fp.observations(model, pack, ids, data['ego']):
                pred = predict(obs, delta, head, not j or scenes[j]!=scenes[j-1]).cpu().numpy()
                for k in range(5 if j in anchors else 1):
                    i = ids[j+k]
                    cms[k] += ranges(pred[k], labels[i].numpy(), masks[i].numpy(), distance)
            for k, parts in enumerate(cms):
                for region, counts in zip(('all', '0-20', '20-40', '40+'), (parts.sum(0), *parts)):
                    scores = fp.tr.fc.metrics(counts)
                    if region == 'all' and probe == 'clean' and abs(scores['miou17']-ref[k]) > .001:
                        raise ValueError('Clean replay differs from archived readout')
                    iou = np.diag(counts)*100 / np.maximum(1, counts.sum(0)+counts.sum(1)-np.diag(counts))
                    detail = {f'iou_{i}': x for i, x in enumerate(iou[:17])}
                    support = {f'gt_{i}': x for i, x in enumerate(counts.sum(1))}
                    rows.append(dict(variant=name, seed=seed, probe=probe, region=region, step=k,
                                     anchors=len(ids) if k==0 else len(anchors), sha256=data['sha256'],
                                     **scores, **detail, **support))
            print(name, seed, probe, 'done', flush=True)
    with args.out.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoints', type=Path, nargs='+')
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--paths', type=Path, required=True)
    ap.add_argument('--landing', action='store_true', help='Frozen subcell landing controls only')
    ap.add_argument('--out', type=Path, required=True)
    run(ap.parse_args())
