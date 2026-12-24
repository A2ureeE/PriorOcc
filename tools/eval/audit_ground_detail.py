"""Trace sidewalk/road evidence on real, sparse camera-to-voxel correspondences.

This diagnostic uses train split metadata and training-only labels. It does not
train or alter the 3D network. Without a checkpoint only the PNG tests run.
"""
import argparse
import csv
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[2]
ROWS = 4


def choose(infos, fit, test, seed):
    """One anchor per scene. No window from a fitting scene can enter the test."""
    scenes = {}
    for i, rec in enumerate(infos):
        scenes.setdefault(rec['scene_token'], []).append(i)
    rng = random.Random(seed)
    if fit < 0 or test < 1 or len(scenes) < fit+test:
        raise ValueError('Need enough distinct scenes for fitting and evaluation')
    indices = [rng.choice(scenes[key]) for key in rng.sample(sorted(scenes), fit+test)]
    return indices[:fit], indices[fit:]


def teacher_rows(png, stride=16):
    n, h, w = png.shape
    if stride % ROWS or h % stride or w % stride:
        raise ValueError('Expected four integral subrows per cell')
    signed = (png == 13).float()-(png == 11).float()
    valid = (png >= 0) & (png < 17) & (png != 8) & (png != 9)

    def group(z):
        return z.reshape(n, h//stride, ROWS, stride//ROWS, w//stride, stride).sum((3, 5)).transpose(2, 3)

    total, counts = group(signed), group(valid.float())
    base = total.sum(-1, True)/counts.sum(-1, True).clamp_min(1.)
    return base, torch.where(counts > 0, total/counts.clamp_min(1.), base), counts


def features(early, late):
    """Compare one shared early projection to four late projections, 256 weights each."""
    n, c, h, w = late.shape
    if c % ROWS or early.shape != (n, c, h*ROWS, w*ROWS):
        raise ValueError('Expected stride-4 and stride-16 features of the same width')
    rows = F.avg_pool2d(early.float(), (1, ROWS)).reshape(n, c, h, ROWS, w)
    # late splits its channels into four groups, one per row. Place them on
    # disjoint columns so a shared dot product implements four separate reads.
    packed = late.float().permute(0, 2, 3, 1).reshape(n, h, w, ROWS, c//ROWS)
    eye = torch.eye(ROWS, device=late.device)
    grouped = (packed.unsqueeze(-2)*eye[..., None]).flatten(-2)
    return dict(early=rows.permute(0, 2, 4, 3, 1), late=grouped)


def center(z):
    return z-z.mean(-2, keepdim=True)


def statistics(feat, target, count):
    """Ridge regression on within-cell differences, using only teacher pixels."""
    if feat.shape[:-1] != count.shape or count.shape != target.shape:
        raise ValueError('Features and labels must belong to the same camera grid')
    valid = (count > 0).all(-1) & (target.abs().sum(-1) > 0)
    x = center(feat[valid]).reshape(-1, feat.size(-1))
    y = center(target[valid].unsqueeze(-1)).reshape(-1, 1)
    xy = torch.cat((x, y), 1)
    return (xy.T @ xy).double().cpu()


def solve(stats):
    gram = stats[:-1, :-1]
    if not torch.isfinite(stats).all() or gram.trace() <= 0 or stats[-1, -1] <= 0:
        raise ValueError('No usable variation in labeled ground cells')
    penalty = .1*gram.diagonal().mean()
    return torch.linalg.solve(gram+penalty*torch.eye(len(gram), dtype=gram.dtype),
                              stats[:-1, -1]).float()


def early_score(x, weight):
    """Project all C channels once and pool the resulting single channel."""
    v = F.conv2d(x, weight.reshape(1, -1, 1, 1))
    v = F.avg_pool2d(v, (1, 4))
    n, _, h, w = v.shape
    r = v.reshape(n, h//4, 4, w).transpose(2, 3)
    return r-r.mean(-1, True)


def predict(prob, early, late, weights):
    """Uses only model features and fixed coefficients. Never takes test PNGs."""
    base = (prob[:, 13]-prob[:, 11]).unsqueeze(-1)
    n, c, h, w = late.shape
    late_score = (late.float()*weights['late'].to(late.device)[None, :, None, None])
    late_score = late_score.reshape(n, ROWS, c//ROWS, h, w).sum(2).permute(0, 2, 3, 1)
    signal = early_score(early.float(), weights['early'].to(early.device))
    out = dict(head=base.expand(*base.shape[:-1], ROWS))
    for name, residual in [('early', signal), ('late', late_score-late_score.mean(-1, True))]:
        out[name] = base+residual
        out[name+'_reverse'] = base+residual.flip(-1)
    return out


def trained_scores(prob, detail, stride=16):
    """Read actual row offsets at pixel centers without fitting or using PNG labels.

    Check one view at a time, before multi-view depth weighting. Pixel links
    supply the evaluation locations, not an inference-time depth oracle.
    """
    base = (prob[:, 13]-prob[:, 11]).unsqueeze(-1)
    n, h, w = base.shape[:3]
    if detail.shape != (n, ROWS, h, w):
        raise ValueError('Expected four spatial rows aligned with each patch')
    pooled = detail + F.avg_pool2d(detail, 3, 1, 1, count_include_pad=False)
    values = pooled.permute(0, 2, 3, 1).reshape(-1, 1, ROWS)
    signal = F.interpolate(values, size=stride, mode='linear', align_corners=False)
    signal = signal.reshape(n, h, w, stride)
    return dict(head=base.expand(n, h, w, ROWS), trained_rows=base+signal,
                trained_flip=base+signal.flip(-1))


def clipped_scores(prob, detail, partition_ground, stride=16):
    """Compare signed evidence at the same image pixel before temporal weighting.

    Bilinear interpolation at pixel centers matches the production lookup.
    Border padding can change magnitude at image edges but not class sign.
    """
    n, _, h, w = prob.shape
    pair = prob[:, 11:14:2]
    scores = dict(head=(pair[:, 1]-pair[:, 0])[..., None].expand(n, h, w, ROWS))
    for name, rows in (('clipped', detail), ('clipped_flat', detail*0),
                       ('clipped_flip', detail.flip(1))):
        pixels = partition_ground(pair, rows, conserve=False)
        margin = pixels[:, 1:]-pixels[:, :1]
        scores[name] = F.interpolate(margin, (h*stride, w*stride), mode='bilinear',
                                     align_corners=False)[:, 0]
    return scores


def measure(links, volume, visible, bins, png, scores=None, prob=None, stride=16):
    """One count per z-buffered pixel, not one count per unique voxel."""
    if links.shape != png.shape or visible.shape != volume.shape:
        raise ValueError('Incompatible camera or volume grids')
    base, rows, _ = teacher_rows(png, stride)
    n, h, w, _ = rows.shape
    cam, y, x = torch.where(links >= 0)
    key = links[cam, y, x].long()
    xyz = key//bins
    gt = volume.flatten()[xyz].long()
    valid = visible.flatten()[xyz].bool() & ((gt == 11) | (gt == 13))
    cam, y, x, gt, depth = [z[valid] for z in (cam, y, x, gt, key % bins)]
    patch = (cam*h+y//stride)*w+x//stride
    size = n*h*w
    mixed = (torch.bincount(patch[gt == 11], minlength=size) > 0) & (
        torch.bincount(patch[gt == 13], minlength=size) > 0)
    occupied = torch.unique(patch*bins+depth)//bins
    mixed &= torch.bincount(occupied, minlength=size) > 1
    subrow = y.remainder(stride)//(stride//ROWS)
    modes = dict(pixel=png[cam, y, x].long())
    if prob is not None:
        modes['top1'] = prob.argmax(1)[cam, y//stride, x//stride]
    for name, z in dict(cell=base.expand_as(rows), rows=rows, **(scores or {})).items():
        if z.shape == png.shape:
            diff = z[cam, y, x]
        elif z.shape == rows.shape:
            diff = z[cam, y//stride, x//stride, subrow]
        elif z.shape == (n, h, w, stride) and name in ('trained_rows', 'trained_flip'):
            diff = z[cam, y//stride, x//stride, y.remainder(stride)]
        else:
            raise ValueError('Misaligned semantic predictions')
        modes[name] = torch.where(diff > 0, 13, torch.where(diff < 0, 11, 255))
    teacher = modes['pixel']
    covered = (teacher == 11) | (teacher == 13)
    ignored = (teacher < 0) | (teacher >= 17)
    for subset, mask in [('all', torch.ones_like(gt, dtype=torch.bool)), ('mixed', mixed[patch])]:
        for cls in (11, 13):
            selected = mask & (gt == cls)
            for name, pred in modes.items():
                r, s = [(selected & (pred == v)).sum().item() for v in (11, 13)]
                lost = selected & (teacher == cls) & (pred != cls)
                gained = selected & (pred == cls) & (teacher != cls)
                head_lost = head_gained = None
                if 'head' in modes:
                    head = modes['head']
                    head_lost = int((selected & (head == cls) & (pred != cls)).sum())
                    head_gained = int((selected & (head != cls) & (pred == cls)).sum())
                yield (subset, cls, name, r, s, int(selected.sum())-r-s,
                       int(lost.sum()), int((gained & covered).sum()), int((gained & ~covered).sum()),
                       int((selected & ignored).sum()), head_lost, head_gained)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output', type=Path)
    ap.add_argument('--config', default='projects/configs/priorocc/priorocc-4d-next-links.py')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--fit', type=int, default=24)
    ap.add_argument('--test', type=int, default=64)
    ap.add_argument('--seed', type=int, default=48731)
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmdet3d.datasets import build_dataset
    import projects.mmdet3d_plugin  # noqa: F401

    cfg = Config.fromfile(args.config)
    clipped = cfg.model.get('ground_lift') == 'clipped'
    trained = clipped or cfg.model.get('ground_lift') == 'rows'
    if clipped:
        from projects.mmdet3d_plugin.models.model_utils.ground_lift import partition_ground
    if trained:
        if not args.checkpoint:
            ap.error('The subrow audit requires its trained checkpoint')
        cfg.data.train.pixel_links = True
    if not cfg.data.train.get('pixel_links', False):
        ap.error('Need a training dataset with pixel links')
    dataset = build_dataset(cfg.data.train)
    if not trained and args.fit <= 0:
        ap.error('Expected a positive number of fitting scenes')
    train, test = choose(dataset.data_infos, 0 if trained else args.fit, args.test, args.seed)
    lo, hi, step = cfg.grid_config['depth']
    bins = round((hi-lo)/step)
    model = None
    if args.checkpoint:
        from mmdet3d.models import build_model
        from tools.check_4d_next import load_weights
        if not trained:
            cfg.model.img_backbone.out_indices = (0, 2, 3)
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
        load_weights(model, args.checkpoint, False)
        model.eval().cuda()

    def fetch(idx):
        seed = args.seed+idx
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        sample = dataset[idx]

        def tensor(key):
            v = sample[key]
            return torch.as_tensor(v.data if isinstance(v, DataContainer) else v)

        png = tensor('gt_semantic_2d_history')[0].long()
        if model is None:
            return tensor, png, None, None
        # PrepareImageInputs packs images camera-major, then time.
        images = sample['img_inputs'][0]
        if len(images) != 3*len(png):
            raise ValueError('Expected three frames per camera')
        image = images[::3].unsqueeze(0).contiguous().cuda()
        if trained:
            late, _ = model.image_encoder(image)
            _, seg, _, detail = model.semantic_injector(late.flatten(0, 1), return_raw=True, return_rows=True)
            return tensor, png, seg.float().softmax(1), detail
        late, early = model.image_encoder(image, stereo=True)
        late = late.flatten(0, 1)
        prob = model.semantic_injector.seg_head(late).float().softmax(1)
        return tensor, png, prob, (early, late)

    stats = {}
    if model is not None:
        for idx in train:
            _, png, _, grids = fetch(idx)
            _, target, counts = teacher_rows(png.cuda())
            for name, z in features(*grids).items():
                stats[name] = stats.get(name, 0)+statistics(z, target, counts)
    weights = {name: solve(mat) for name, mat in stats.items()}
    with args.output.open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['index', 'subset', 'target', 'mode', 'road', 'sidewalk', 'other_or_tie',
                    'correct_pixel_lost', 'opposite_pixel_fixed', 'other_pixel_fixed',
                    'ignored_teacher', 'correct_head_lost', 'head_fixed'])
        for idx in test:
            fetch_tensor, png, prob, grids = fetch(idx)
            scores = None
            if model is not None:
                if clipped:
                    values = clipped_scores(prob, grids, partition_ground)
                else:
                    values = trained_scores(prob, grids) if trained else predict(prob, *grids, weights)
                scores = {k: v.cpu() for k, v in values.items()}
                prob = prob.cpu()
            result = measure(fetch_tensor('gt_pixel_links'), fetch_tensor('voxel_semantics'),
                             fetch_tensor('mask_camera'), bins, png, scores, prob)
            w.writerows((idx, *row) for row in result)


if __name__ == '__main__':
    main()
