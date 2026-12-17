# Same learnable architecture as ep10. This is a fine-tune, not a resume.
_base_ = ['./priorocc-4d-r50-final-p1-depth.py']
model = dict(
    change_extra=1.0,
    # The old loss resizes a BEV mask into each camera without projection.
    enable_semantic_consistency=False)
data = dict(samples_per_gpu=1,
            train=dict(use_forecast_history=True),
            val=dict(use_forecast_history=True),
            test=dict(use_forecast_history=True))
load_from = 'released_ckpts/final-p1-depth_phase2_ep10_ema.pth'
optimizer = dict(lr=1e-5)
runner = dict(type='EpochBasedRunner', max_epochs=3)
lr_config = dict(step=[2], warmup_iters=100)
