# Three camera frames, one shared occupancy decode, one residual predictor.
_base_ = ['./priorocc-r50.py']

model = dict(
    type='PriorOcc4DLite',
    num_adj=2, with_prev=True, align_after_view_transfromation=True,
    use_ego=True, direct_prior=True, change_extra=1.0,
    img_bev_encoder_backbone=dict(numC_input=192),
    img_view_transformer=dict(
        loss_depth_weight=3.0,
        depthnet_cfg=dict(use_semantic_depth_prior=True)),
    occ_head=dict(dynamic_class_boost=3.0),
    # Preserve the overall future loss weight (2.2) and the Lite parameter budget.
    horizons_sec=(0.5, 1., 1.5, 2.), future_loss_weights=(0.7, 0.6, 0.5, 0.4),
    forecast_hidden=58)

# Preserve ep10 image and voxel geometry. LiDAR supplies training targets only.
class_names = ['car', 'truck', 'construction_vehicle', 'bus', 'trailer',
               'barrier', 'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone']
data_config = dict(
    cams=['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT',
          'CAM_BACK', 'CAM_BACK_RIGHT'],
    Ncams=6, input_size=(256, 704), src_size=(900, 1600),
    resize=(-0.06, 0.11), rot=(-5.4, 5.4), flip=True,
    crop_h=(0., 0.), resize_test=0.)
grid_config = dict(x=[-40, 40, 0.4], y=[-40, 40, 0.4],
                   z=[-1, 5.4, 6.4], depth=[1., 45., 0.5])
bda_aug_conf = dict(rot_lim=(0., 0.), scale_lim=(1., 1.),
                    flip_dx_ratio=0.5, flip_dy_ratio=0.5)
data_root = 'data/nuscenes/'
train_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, is_train=True, sequential=True),
    dict(type='LoadAnnotationsBEVDepth', bda_aug_conf=bda_aug_conf,
         classes=class_names, is_train=True),
    dict(type='LoadOccGTFromFile'),
    dict(type='LoadFutureOccGTFromFile'),
    dict(type='LoadPointsFromFile', coord_type='LIDAR', load_dim=5, use_dim=5,
         file_client_args=dict(backend='disk')),
    dict(type='PointToMultiViewDepth', downsample=1, grid_config=grid_config,
         surface_stride=16),
    dict(type='LoadTemporalSemanticSeg2D', legacy_cityscapes=True, key_only=True,
         seg_prefix=data_root + 'seg_2d_labels', target_size=data_config['input_size']),
    dict(type='DefaultFormatBundle3D', class_names=class_names),
    dict(type='Collect3D', keys=['img_inputs', 'gt_depth', 'gt_surface', 'gt_surface_index', 'gt_free_index',
         'voxel_semantics',
         'mask_camera', 'gt_semantic_2d_history', 'future_voxel_semantics',
         'future_mask_camera'])]
test_pipeline = [
    dict(type='PrepareImageInputs', data_config=data_config, sequential=True),
    dict(type='LoadAnnotationsBEVDepth', bda_aug_conf=bda_aug_conf,
         classes=class_names, is_train=False),
    dict(type='MultiScaleFlipAug3D', img_scale=(1333, 800), pts_scale_ratio=1,
         flip=False, transforms=[
             dict(type='DefaultFormatBundle3D', class_names=class_names, with_label=False),
             dict(type='Collect3D', keys=['img_inputs'])])]
dataset_type = 'NuScenes4DOccForecastDataset'
common = dict(type=dataset_type, img_info_prototype='bevdet4d',
              multi_adj_frame_id_cfg=(1, 3, 1), use_forecast_history=True,
              expected_horizons=model['horizons_sec'])
val_info = data_root + 'bevdetv2-nuscenes_infos_val_forecast_2s.pkl'
data = dict(
    samples_per_gpu=1, workers_per_gpu=4,
    train=dict(**common, pipeline=train_pipeline,
               ann_file=data_root + 'bevdetv2-nuscenes_infos_train_forecast_2s.pkl'),
    val=dict(**common, pipeline=test_pipeline, ann_file=val_info),
    test=dict(**common, pipeline=test_pipeline, ann_file=val_info))
evaluation = dict(interval=2, start=2, pipeline=test_pipeline)

# Initialize the shared encoder and classifier from ep10, never resume its optimizer.
load_from = 'released_ckpts/final-p1-depth_phase2_ep10_ema.pth'
optimizer = dict(lr=1e-4, paramwise_cfg=dict(custom_keys={
    'img_': dict(lr_mult=0.1), 'semantic_injector': dict(lr_mult=0.1),
    'occ_head': dict(lr_mult=0.1)}))
runner = dict(type='EpochBasedRunner', max_epochs=6)
lr_config = dict(step=[4], warmup_iters=200)
