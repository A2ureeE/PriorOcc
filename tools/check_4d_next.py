"""One real Next train batch, no optimizer step, no checkpoint writes."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_weights(model, path, resume):
    checkpoint = torch.load(path, map_location='cpu')
    weights = checkpoint.get('state_dict', checkpoint)
    weights = {k[7:] if k.startswith('module.') else k: v for k, v in weights.items()}
    missing, extra = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if not k.endswith('num_batches_tracked')]
    bad = [k for k in missing if resume or not (k.startswith((
        'forecaster.', 'transport.', 'ray_order.', 'semantic_bev.',
        'ovvr_net.', 'vertical_bev.', 'ground_res_head.', 'priorocc_3b_head.',
        'priorocc_v4_head.', 'img_view_transformer.depth_net.sem_depth_cond.',
    )) or k == 'xyz_gain')]
    if bad or (resume and (extra or 'optimizer' not in checkpoint)):
        raise ValueError(f'Incompatible checkpoint, missing {bad[:10]}, extra {extra[:10]}')
    print(f'Loaded {len(weights) - len(extra)} tensors, '
          f'{len(missing)} new head tensors, {len(extra)} unused tensors')


def check_batch(model, batch):
    model.train()
    if hasattr(model.module, 'gradient_audit'):
        model.module.gradient_audit = {}
    output = model.train_step(batch, None)
    stats = output['log_vars']
    for t in (0.5, 1, 1.5, 2):
        for stem in ('loss_occ_future_', 'loss_prior_'):
            if f'{stem}{t:g}s' not in stats:
                raise RuntimeError(f'Missing {stem}{t:g}s')
    if not stats.get('surface_coverage', 0) > 0:
        raise RuntimeError('No measured semantic surface targets in the first batch')
    loss = output['loss']
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite training loss')
    loss.backward()
    grad = model.module.forecaster.trunk[-1].weight.grad
    if grad is None or not (grad.reshape(4, -1).abs().sum(1) > 0).all():
        raise RuntimeError('Disconnected forecast head')
    # A single frame may contain no usable motion or height votes. A
    # zero gradient is legal in that case. No graph connection is not.
    for name, parameter in model.module.named_parameters():
        if (name.startswith((
            'transport.', 'ray_order.', 'semantic_bev.',
            'ovvr_net.', 'vertical_bev.', 'ground_res_head.', 'priorocc_3b_head.',
            'priorocc_v4_head.', 'img_view_transformer.depth_net.sem_depth_cond.',
        )) or name == 'xyz_gain') and parameter.requires_grad:
            if parameter.grad is None:
                raise RuntimeError(f'Disconnected semantic parameter {name}')
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    if not torch.isfinite(norm):
        raise FloatingPointError('Non-finite training gradients')
    audit = getattr(model.module, 'gradient_audit', None)
    if audit is not None:
        if 'conflicts' not in audit or 'loss_boundary' not in stats:
            raise RuntimeError('Missing Next surface loss or future-gradient hook')
        print(f"3D surface pairs={stats['surface_pairs']:.0f} free pairs={stats['free_pairs']:.0f} "
              f"protected={audit['protected']} conflicts={int(audit['conflicts'])}")
    print(f'loss={loss.item():.4f} grad_norm={norm.item():.4f} '
          f'surface_coverage={stats["surface_coverage"]:.4f} '
          f'match_mass={stats["match_mass"]:.3f} forecast_metres={stats["forecast_metres"]:.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    from mmcv import Config
    from mmcv.parallel import collate, MMDataParallel
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from mmdet.apis import set_random_seed
    import projects.mmdet3d_plugin  # noqa: F401

    if not torch.cuda.is_available():
        raise RuntimeError('Next requires a CUDA-enabled PyTorch installation')
    set_random_seed(0)
    cfg = Config.fromfile(args.config)
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    load_weights(model, args.checkpoint, args.resume)
    dataset = build_dataset(cfg.data.train)
    if not len(dataset) or len(dataset) != dataset.metadata.get('forecast_valid_total'):
        raise ValueError('Empty or truncated train index. Rebuild without --max-samples.')
    batch = collate([dataset[0]], samples_per_gpu=1)
    print(f'Train anchors={len(dataset)}, GPU={torch.cuda.get_device_name(0)}')
    torch.cuda.reset_peak_memory_stats()
    check_batch(MMDataParallel(model.cuda(), device_ids=[0]), batch)
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f'OK. Single-batch peak {peak:.2f} GiB excluding optimizer and EMA.')


if __name__ == '__main__':
    main()
