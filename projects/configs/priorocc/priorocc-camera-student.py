"""Integration recipe. Use a modern PyTorch CUDA environment with Triton."""
plugin = True
plugin_dir = 'projects/mmdet3d_plugin/'
data_root = 'data/nuscenes/'
model = dict(type='PriorOccCameraStudent', variant='Real_v101_assign',
             backbone='work_dirs/student_backbone.npz', samples=4096, checkpointing=True)
common = dict(type='PriorOccStudentDataset', data_root=data_root, pipeline=[], mmcv_collate=True)
val_info = data_root + 'bevdetv2-nuscenes_infos_val_forecast_2s.pkl'
data = dict(samples_per_gpu=1, workers_per_gpu=2,
            train=dict(**common, test_mode=False, prior_usage='subcell',
                       ann_file=data_root + 'bevdetv2-nuscenes_infos_train_forecast_2s.pkl'),
            val=dict(**common, test_mode=True, ann_file=val_info),
            test=dict(**common, test_mode=True, ann_file=val_info))
optimizer = dict(type='AdamW', lr=1e-5, weight_decay=1e-4)
optimizer_config = dict(grad_clip=dict(max_norm=5., norm_type=2))
lr_config = dict(policy='CosineAnnealing', min_lr=0.)
runner = dict(type='EpochBasedRunner', max_epochs=1)
workflow = [('train', 1)]
checkpoint_config = dict(interval=1, max_keep_ckpts=2)
evaluation = dict(interval=1, metric='joint_fixed17')
log_config = dict(interval=10, hooks=[dict(type='TextLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
