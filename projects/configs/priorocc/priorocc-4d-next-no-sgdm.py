# Keep the 2D injector, semantic depth prior and all downstream consumers.
_base_ = ['./priorocc-4d-next.py']

model = dict(img_view_transformer=dict(depthnet_cfg=dict(
    use_semantic_gating=False, use_bidirectional_sgdm=False)))
