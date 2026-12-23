"""Count supervision sources in real Next training samples without a model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def audit(near, pairs, pseudo, cls, depth=(1., 45., .5)):
    """One training frame. Report CE target coefficients, not predictions."""
    n, h, w = near.shape
    ih, iw = pseudo.shape[-2:]
    if (pairs.shape != (*near.shape, 4) or pseudo.shape != (n, ih, iw)
            or ih % h or iw % w):
        raise ValueError('Expected aligned key-frame cameras, patches and pixels')
    pixels = pseudo.reshape(n, h, ih//h, w, iw//w).permute(0, 1, 3, 2, 4).flatten(3)
    valid = (pixels >= 0) & (pixels < 17) & (pixels != 8) & (pixels != 9)
    usable = valid.any(-1)
    fraction = ((pixels == cls) & valid).float().mean(-1)
    anchored = near != 255
    nd, fd, far, _ = pairs.unbind(-1)
    paired = anchored & (far >= 0) & (far < 17)
    primary, secondary = near == cls, paired & (far == cls)
    measured = primary | secondary
    distance_bin = torch.where(primary, nd, fd)
    # Same denominator and half votes as surface_ce with samples_per_gpu=1.
    total = (anchored | usable).sum().clamp_min(1).item()
    measured_mass = (primary.float() * (1. - .5 * paired.float()) + .5 * secondary.float()).sum()
    result = Counter(
        measured_ce_mass=measured_mass.item()/total,
        pseudo_ce_mass=.25*fraction[~anchored].sum().item()/total,
        pseudo_only_patches=int(((fraction > 0) & ~anchored).sum()),
        measured_primary=int(primary.sum()), measured_secondary=int(secondary.sum()))
    for name, use in [('all', measured),
                      ('depth_ge_30m', measured & (distance_bin >= 0) &
                       (depth[0] + depth[2] * distance_bin >= 30.))]:
        result[name + '_measured'] = int(use.sum())
        result[name + '_no_valid_png'] = int((use & ~usable).sum())
        result[name + '_valid_but_absent'] = int((use & usable & (fraction == 0)).sum())
        result[name + '_any_overlap'] = int((use & (fraction > 0)).sum())
    return result


def depth_support(depth, pairs, near, cls, bounds, ray):
    """Count patches where changing the target would actually change a gradient."""
    stride = depth.size(-1) // near.size(-1)
    if stride * near.size(-2) != depth.size(-2) or stride * near.size(-1) != depth.size(-1):
        raise ValueError('Depth and projected surfaces must share a grid')
    bins = round((bounds[1] - bounds[0]) / bounds[2])
    counts = ray.patch_depth_counts(depth[None], stride, bounds, bins)
    regions = ray.surface_depth_targets(counts, pairs)
    original = ray.surface_depth_targets(counts, pairs, 'pairs')
    plain = ray.surface_depth_targets(counts, pairs, 'returns')
    different = (regions - plain).abs().sum(1) > 1e-5
    selected = ((near == cls) | (pairs[..., 2] == cls)).flatten()
    return Counter(depth_observed=int(counts.sum(1).gt(0).sum()),
                   depth_changed_from_pairs=int((regions-original).abs().sum(1).gt(1e-5).sum()),
                   depth_changed_from_returns=int(different.sum()),
                   class_depth_changed_from_returns=int((different & selected).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/priorocc/priorocc-4d-next.py')
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--class-id', type=int, choices=range(17), default=7)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('Expected at least one frame')
    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmdet3d.datasets import build_dataset
    import projects.mmdet3d_plugin  # noqa: F401
    from projects.mmdet3d_plugin.models.model_utils import ray_coupling

    def tensor(value):
        return torch.as_tensor(value.data if isinstance(value, DataContainer) else value)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    cfg = Config.fromfile(args.config)
    if cfg.data.train.get('pixel_links', False):
        raise ValueError('This audit assumes endpoint CE. Pixel link weights also depend on predictions.')
    dataset = build_dataset(cfg.data.train)
    if not len(dataset):
        raise ValueError('Empty training index')
    indices = random.Random(args.seed).sample(range(len(dataset)), min(len(dataset), args.samples))
    totals = Counter()
    empty = 0
    for i in indices:
        sample = dataset[i]
        png = tensor(sample['gt_semantic_2d_history'])[0]
        empty += int((png == 255).flatten(1).all(1).sum())
        near, pairs = tensor(sample['gt_surface']), tensor(sample['gt_surface_pairs'])
        bounds = cfg.grid_config['depth']
        totals.update(audit(near, pairs, png, args.class_id, bounds))
        totals.update(depth_support(tensor(sample['gt_depth']), pairs, near,
                                    args.class_id, bounds, ray_coupling))
    weight = totals['measured_ce_mass'] + totals['pseudo_ce_mass']
    print(json.dumps(dict(frames=len(indices), class_id=args.class_id, ignored_views=empty,
                          measured_positive_share=totals['measured_ce_mass']/weight if weight else None,
                          **totals), indent=2))


if __name__ == '__main__':
    main()
