# Main single-GPU recipe. Full Next features, one training run.
_base_ = ['./priorocc-4d-r50-height.py']

model = dict(
    type='PriorOcc4DNext', forecast_hidden=48,
    img_backbone=dict(pretrained=None),
    img_view_transformer=dict(all_height_classes=True),
    use_height_contrast=True, overlap_weight=.075,
    # One distribution per observed class. Balance by training support
    # and macro overlap, without manual per-category motion/loss multipliers.
    occ_head=dict(dynamic_class_boost=1.), change_extra=0.,
    track_gain=1., damped=False)

# Warm-start shared layers from ep10. The new residual head starts at zero.
data = dict(samples_per_gpu=1, workers_per_gpu=2, train=dict(paired_surfaces=True))
runner = dict(max_epochs=3)
lr_config = dict(step=[2], warmup_iters=200)
checkpoint_config = dict(interval=1, max_keep_ckpts=2)
custom_hooks = [dict(type='MEGVIIEMAHook', init_updates=0, priority='NORMAL')]
